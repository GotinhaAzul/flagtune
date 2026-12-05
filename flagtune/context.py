"""Load-only context validation through llama-server's /health endpoint.

llama-bench cannot size a context, so the only honest check is "does the engine
load at this ctx with this ubatch". One to three short-lived servers settle it,
and the free VRAM measured while loaded is the real headroom number.
"""

from __future__ import annotations

import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

from . import hardware
from .engine import find_binary
from .planner import Candidate


@dataclass
class ProbeResult:
    ok: bool
    context: int
    ubatch: int
    vram_free_mib: int = 0
    load_s: float = 0.0
    error: str = ""
    log_tail: str = ""


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def probe(
    model_path: str,
    cand: Candidate,
    context: int,
    timeout: int = 300,
    bin_dir: Optional[str] = None,
    server_args: Optional[List[str]] = None,
) -> ProbeResult:
    try:
        server = find_binary(bin_dir, "llama-server")
    except Exception:
        return ProbeResult(False, context, cand.ubatch, error="llama-server not found")

    port = _free_port()
    cmd = [
        server,
        "-m",
        model_path,
        "-c",
        str(context),
        "-ngl",
        str(cand.ngl),
        "-t",
        str(cand.threads),
        "-b",
        str(cand.batch),
        "-ub",
        str(cand.ubatch),
        "-ctk",
        cand.ctk,
        "-ctv",
        cand.ctv,
        "-fa",
        cand.fa,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if cand.ncmoe:
        cmd += ["-ncmoe", str(cand.ncmoe)]
    cmd += list(server_args or [])

    log = tempfile.NamedTemporaryFile(
        mode="w+", prefix="flagtune-server-", suffix=".log", delete=False
    )
    t0 = time.monotonic()
    proc = None
    try:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        health = "http://127.0.0.1:%d/health" % port
        deadline = t0 + timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(health, timeout=1.0) as resp:
                    if resp.status == 200:
                        load_s = time.monotonic() - t0
                        free = hardware.vram_free_mib()
                        return ProbeResult(
                            True, context, cand.ubatch, vram_free_mib=free, load_s=load_s
                        )
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.25)
        load_s = time.monotonic() - t0
        log.flush()
        try:
            with open(log.name, "r", encoding="utf-8", errors="replace") as f:
                tail = f.read()[-1200:]
        except OSError:
            tail = ""
        err = "server exited" if proc.poll() is not None else "timed out loading"
        return ProbeResult(False, context, cand.ubatch, load_s=load_s, error=err, log_tail=tail)
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=15)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        log.close()
        try:
            os.unlink(log.name)
        except OSError:
            pass


def validate(
    model_path: str,
    cand: Candidate,
    context: int,
    headroom_mib: int,
    timeout: int = 300,
    bin_dir: Optional[str] = None,
    server_args: Optional[List[str]] = None,
) -> tuple:
    """Load the winning config, stepping down ubatch then context on failure.

    A smaller ubatch shrinks the attention-mask compute buffer, which is what
    usually overflows at long context; context only gives back 20% at a time.
    """
    attempts = []
    ub = cand.ubatch
    while ub > 64:
        if ub not in attempts:
            attempts.append(ub)
        ub //= 2
    for ub in (256, 128, 64):
        if ub not in attempts:
            attempts.append(ub)

    for ub in attempts:
        c = Candidate(
            ngl=cand.ngl,
            ncmoe=cand.ncmoe,
            threads=cand.threads,
            batch=ub,
            ubatch=ub,
            ctk=cand.ctk,
            ctv=cand.ctv,
            fa=cand.fa,
        )
        res = probe(model_path, c, context, timeout=timeout, bin_dir=bin_dir, server_args=server_args)
        if res.ok:
            return res, c, context

    ctx = context
    ladder = []
    for frac in (1.0, 0.75, 0.5, 0.25):
        c = max(2048, int(context * frac) // 256 * 256)
        if c not in ladder:
            ladder.append(c)
    if 2048 not in ladder:
        ladder.append(2048)
    for ctx in ladder:
        res = probe(model_path, cand, ctx, timeout=timeout, bin_dir=bin_dir, server_args=server_args)
        if res.ok:
            return res, cand, ctx

    return ProbeResult(False, ctx, cand.ubatch, error="could not load at any tried context"), cand, ctx
