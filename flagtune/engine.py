"""llama-bench adapter: one process per candidate, JSON in, numbers out.

A process per candidate keeps failures attributable (an OOM is one invalid
candidate, not a dead sweep) and costs only ~0.2 s; the model load is the same
either way and hits the page cache after the first run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from .planner import Candidate


class EngineError(Exception):
    pass


class BenchError(EngineError):
    def __init__(self, message: str, oom: bool = False):
        super().__init__(message)
        self.oom = oom


@dataclass
class BenchResult:
    tg: float
    pp: float
    tg_std: float
    pp_std: float
    wall_s: float


def find_binary(bin_dir: Optional[str], name: str) -> str:
    """Locate a llama.cpp binary without assuming any install layout."""
    exe = name + (".exe" if os.name == "nt" else "")
    candidates = []
    if bin_dir:
        candidates.append(os.path.join(bin_dir, exe))
        candidates.append(bin_dir)  # allow passing the binary itself
    env = os.environ.get("LLAMA_BIN")
    if env:
        candidates.append(os.path.join(env, exe))
    found = shutil.which(name)
    if found:
        candidates.append(found)
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
        if c and c == bin_dir and os.path.basename(c).startswith(name):
            return c
    raise EngineError(
        "could not find %s; pass --llama-bin <dir> or set LLAMA_BIN" % name
    )


def _num(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


class BenchEngine:
    def __init__(
        self,
        bin_dir: Optional[str] = None,
        timeout: int = 900,
        no_op_offload: bool = False,
        override_tensor: Optional[List[str]] = None,
    ):
        self.bin_dir = bin_dir
        self.bench = find_binary(bin_dir, "llama-bench")
        self.timeout = timeout
        self.no_op_offload = no_op_offload
        self.override_tensor = list(override_tensor or [])
        self._caps: Optional[Dict[str, bool]] = None

    # -- capability probe (no model load) ---------------------------------
    def capabilities(self) -> Dict[str, bool]:
        if self._caps is not None:
            return self._caps
        try:
            cp = subprocess.run(
                [self.bench, "--help"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise EngineError("failed to run %s --help: %s" % (self.bench, e))
        text = (cp.stdout or "") + (cp.stderr or "")
        self._caps = {
            "kv": "-ctk" in text and "-ctv" in text,
            "ncmoe": "-ncmoe" in text,
            "no_warmup": "--no-warmup" in text,
            "json": "json" in text and "-o," in text,
            "fa": "-fa" in text,
            "fit": "-fit" in text,
            "nopo": "-nopo" in text,
            "ot": "-ot" in text,
            "server": os.path.isfile(
                os.path.join(os.path.dirname(self.bench), "llama-server" + (".exe" if os.name == "nt" else ""))
            ),
        }
        return self._caps

    # -- command building --------------------------------------------------
    def command(
        self,
        model: str,
        cand: Candidate,
        n_prompt: int,
        n_gen: int,
        reps: int,
        warmup: bool,
    ) -> List[str]:
        caps = self.capabilities()
        cmd = [
            self.bench,
            "-m",
            model,
            "-p",
            str(n_prompt),
            "-n",
            str(n_gen),
            "-r",
            str(reps),
            "-o",
            "json",
            "-ngl",
            str(cand.ngl),
            "-t",
            str(cand.threads),
            "-b",
            str(cand.batch),
            "-ub",
            str(cand.ubatch),
        ]
        if caps["kv"]:
            cmd += ["-ctk", cand.ctk, "-ctv", cand.ctv]
        if caps["ncmoe"] and cand.ncmoe:
            cmd += ["-ncmoe", str(cand.ncmoe)]
        if self.no_op_offload:
            if not caps["nopo"]:
                raise EngineError("this llama-bench build has no --no-op-offload")
            cmd += ["-nopo", "1"]
        if self.override_tensor:
            if not caps["ot"]:
                raise EngineError("this llama-bench build has no --override-tensor")
            cmd += ["-ot", ";".join(self.override_tensor)]
        if caps["fa"]:
            cmd += ["-fa", cand.fa]
        if caps["no_warmup"] and not warmup:
            cmd.append("--no-warmup")
        return cmd

    # -- run ---------------------------------------------------------------
    def run(
        self,
        model: str,
        cand: Candidate,
        n_prompt: int,
        n_gen: int,
        reps: int = 1,
        warmup: bool = False,
        timeout: Optional[int] = None,
    ) -> BenchResult:
        cmd = self.command(model, cand, n_prompt, n_gen, reps, warmup)
        t0 = time.monotonic()
        try:
            cp = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout or self.timeout,
            )
        except subprocess.TimeoutExpired:
            raise BenchError("timed out after %ss" % (timeout or self.timeout))
        except OSError as e:
            raise EngineError("failed to execute llama-bench: %s" % e)
        wall = time.monotonic() - t0
        if cp.returncode != 0:
            blob = ((cp.stderr or "") + (cp.stdout or "")).strip()
            tail = blob[-600:]
            oom = any(
                s in blob.lower()
                for s in ("failed to allocate", "out of memory", "cuda error: out of memory", "oom")
            )
            raise BenchError(
                "llama-bench exited %d%s\n%s"
                % (cp.returncode, " (out of memory)" if oom else "", tail),
                oom=oom,
            )
        rows = self._parse(cp.stdout)
        tg = pp = 0.0
        tg_std = pp_std = 0.0
        for row in rows:
            np = int(_num(row.get("n_prompt"), -1))
            ng = int(_num(row.get("n_gen"), -1))
            avg = _num(row.get("avg_ts"))
            std = _num(row.get("stddev_ts"))
            if np > 0 and ng == 0:
                pp, pp_std = avg, std
            elif ng > 0 and np == 0:
                tg, tg_std = avg, std
        if tg <= 0 and pp <= 0:
            raise BenchError("llama-bench produced no usable rows: %s" % cp.stdout[-400:])
        return BenchResult(tg=tg, pp=pp, tg_std=tg_std, pp_std=pp_std, wall_s=wall)

    @staticmethod
    def _parse(stdout: str) -> List[dict]:
        text = stdout.strip()
        if not text:
            raise BenchError("llama-bench printed nothing")
        start = text.find("[")
        end = text.rfind("]")
        if start < 0 or end <= start:
            # Some builds emit one object per line.
            rows = []
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
            if rows:
                return rows
            raise BenchError("could not find JSON in llama-bench output: %s" % text[:300])
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            raise BenchError("invalid JSON from llama-bench: %s" % e)
        if isinstance(data, dict):
            return [data]
        return data


class FakeEngine:
    """Deterministic engine used by tests: no model, no GPU, same interface."""

    def __init__(self, tg_fn=None, pp_fn=None, fail=()):
        self.tg_fn = tg_fn or (lambda c, p, n: 50.0)
        self.pp_fn = pp_fn or (lambda c, p, n: 500.0)
        self.fail = set(fail)
        self.calls = []

    def capabilities(self):
        return {"kv": True, "ncmoe": True, "no_warmup": True, "json": True, "fa": True, "fit": True, "server": False}

    def command(self, model, cand, n_prompt, n_gen, reps, warmup):
        return ["fake-bench", cand.label()]

    def run(self, model, cand, n_prompt, n_gen, reps=1, warmup=False, timeout=None):
        self.calls.append(cand)
        if cand.label() in self.fail:
            raise BenchError("simulated OOM", oom=True)
        return BenchResult(
            tg=self.tg_fn(cand, n_prompt, n_gen),
            pp=self.pp_fn(cand, n_prompt, n_gen),
            tg_std=0.5,
            pp_std=5.0,
            wall_s=0.01,
        )
