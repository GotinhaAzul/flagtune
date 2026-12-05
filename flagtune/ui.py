"""`flagtune ui`: one local web app from hardware detection to a working chat.

detect hardware -> recommend one model (tier ladder) -> install it (one GGUF,
resumable, with progress) -> tune it (the normal `flagtune tune` subprocess)
-> start llama-server with the tuned profile -> chat.

Architecture: a single stdlib ThreadingHTTPServer serves the page, a small
JSON/SSE API and the OpenAI-compatible /v1 surface. /v1 is proxied to the one
running llama-server by reusing serve.GatewayHandler, so the chat lives inside
the same page instead of an iframe of a second app. Long work (downloads,
tuning, model loads) runs in background threads; HTTP requests never block on
it. Nothing here downloads a model unless the user asks for an install.
"""

from __future__ import annotations

import collections
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
import urllib.error
from dataclasses import dataclass, field, replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

from . import catalog as catalog_mod
from . import install as install_mod
from . import presets as presets_mod
from . import serve as serve_mod
from .engine import EngineError, find_binary
from .hardware import detect

UI_FILE = Path(__file__).resolve().parent / "web" / "ui.html"
LIVELY_DIR = Path(__file__).resolve().parent / "web" / "lively"
STATIC_TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                ".woff2": "font/woff2"}
DEFAULT_PORT = 8090
# Far from 8080-8099 (localai gateway on 8099) and 8787 (tier-picker).
DEFAULT_BACKEND_PORT = 18091
PACKAGE_ROOT = str(Path(__file__).resolve().parent.parent)
TERMINAL = ("done", "error", "cancelled")
MAX_BODY = 64 * 1024

OOM_RE = re.compile(
    r"out of memory|cudaMalloc failed|failed to allocate|unable to allocate|"
    r"ErrorOutOfDeviceMemory|insufficient memory|std::bad_alloc",
    re.I,
)

FIT_LABELS = {
    "full": ("full GPU", "Cabe inteiro na GPU"),
    "partial": ("offload", "GPU + RAM: parte dos especialistas fica na memória do sistema"),
    "cpu": ("CPU", "Roda só no processador (mais lento)"),
    "no": ("tight", "Muito justo: pode usar swap"),
}


@dataclass
class Config:
    llama_bin: Optional[str] = None
    vram_mib: int = 0
    ram_mib: int = 0
    models_dir: Path = field(default_factory=lambda: install_mod.DEFAULT_DIR)
    backend_port: int = DEFAULT_BACKEND_PORT
    preset: str = "balanced"
    max_seconds: int = 300
    startup_timeout: int = 300
    catalog: Optional[str] = None


# --------------------------------------------------------------------------
# errors -> actionable pt-BR text


def explain(error: str) -> str:
    """Turn a raw error into one sentence a beginner can act on."""
    e = error or ""
    low = e.lower()
    if "llama-bench" in low or "llama-server" in low and "could not find" in low:
        return ("O llama.cpp não foi encontrado. Instale o llama.cpp e reinicie com "
                "`flagtune ui --llama-bin /pasta/do/llama.cpp/bin` (ou defina LLAMA_BIN).")
    if "http error 404" in low:
        return ("O Hugging Face respondeu 404: o repositório ou arquivo não existe mais. "
                "Atualize o catálogo do flagtune ou escolha outro modelo.")
    if "http error 401" in low or "http error 403" in low:
        return ("O repositório é restrito (401/403). Aceite a licença no Hugging Face "
                "ou escolha outro modelo.")
    if "http error 416" in low:
        return "O arquivo parcial está maior que o remoto. Tente de novo; ele será baixado do zero."
    if "sha256 mismatch" in low or "expected" in low and "bytes" in low:
        return ("O arquivo baixado não confere com o Hugging Face (tamanho/SHA). "
                "Tente de novo; o download recomeça daquele arquivo.")
    if "no space" in low or "espaço insuficiente" in low or "errno 28" in low:
        return "Disco cheio. Libere espaço e clique em Tentar de novo: o download continua de onde parou."
    if OOM_RE.search(e) or "memória insuficiente" in low:
        return ("A GPU ficou sem memória. Feche outros programas que usam a GPU "
                "(por exemplo outro servidor de modelos) e tente de novo.")
    if "urlopen error" in low or "cannot list" in low or "timed out" in low:
        return "Sem conexão com o Hugging Face. Verifique a internet e tente de novo; o download continua."
    return "Veja o log abaixo. Tentar de novo retoma de onde parou."


# --------------------------------------------------------------------------
# installed models


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def installed_models(models_dir: Path) -> List[dict]:
    """Every folder under models_dir with a model.json and/or profile.json."""
    out = []
    root = Path(models_dir)
    if not root.is_dir():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        manifest = _read_json(d / "model.json")
        profile_path = d / "profile.json"
        profile = _read_json(profile_path) if profile_path.is_file() else None
        if manifest is None and profile is None:
            continue
        files = (manifest or {}).get("files") or []
        have = 0
        total = 0
        complete = bool(files)
        for f in files:
            p = d / f.get("path", "")
            size = int(f.get("size") or 0)
            got = p.stat().st_size if p.is_file() else 0
            total += size
            have += min(got, size) if size else got
            if not p.is_file() or (size and got != size):
                complete = False
        model_path = None
        mains = [f["path"] for f in files if "mmproj" not in f.get("path", "").lower()]
        if mains:
            model_path = str(d / sorted(mains)[0])
        elif profile:
            model_path = serve_mod._profile_model(profile)
            complete = bool(model_path and Path(model_path).is_file())
        result = (profile or {}).get("result") or {}
        out.append({
            "id": d.name,
            "dir": str(d),
            "catalog_id": (manifest or {}).get("model") or d.name,
            "name": (manifest or {}).get("name") or (Path(model_path).stem if model_path else d.name),
            "quant": (manifest or {}).get("quant") or "",
            "context": serve_mod._profile_context(profile or {}) or (manifest or {}).get("context"),
            "model_path": model_path,
            "complete": complete,
            "bytes_done": have,
            "bytes_total": total,
            "tuned": profile is not None,
            "profile_path": str(profile_path) if profile else None,
            "decode_tok_s": result.get("decode_tok_s"),
            "prefill_tok_s": result.get("prefill_tok_s"),
            "command": result.get("command"),
            "flags": result.get("flags"),
            "validated": result.get("validated"),
            "tune_elapsed_s": result.get("elapsed_s"),
            "stopped": result.get("stopped"),
        })
    return out


# --------------------------------------------------------------------------
# the one running llama-server


class Runner:
    """Owns at most one llama-server, started from a tuned profile."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lock = threading.RLock()
        self.proc: Optional[subprocess.Popen] = None
        self.log_file = None
        self.state = "idle"  # idle, starting, running, error
        self.model: Optional[dict] = None
        self.command: List[str] = []
        self.port = 0
        self.error = ""
        self.hint = ""
        self.log_path = ""
        self.started = 0.0
        self.generation = 0

    def status(self) -> dict:
        with self.lock:
            if self.state == "running" and self.proc is not None and self.proc.poll() is not None:
                self.state = "error"
                self.error = "llama-server saiu (código %s)" % self.proc.returncode
                self.hint = explain(self._tail())
            m = self.model or {}
            return {
                "state": self.state,
                "model_id": m.get("id"),
                "name": m.get("name"),
                "served_name": self.served_name,
                "quant": m.get("quant"),
                "context": m.get("context"),
                "tuned": bool(m.get("tuned")),
                "profile_path": m.get("profile_path"),
                "command": self.command,
                "port": self.port,
                "error": self.error,
                "hint": self.hint,
                "log_path": self.log_path,
                "log_tail": self._tail(15) if self.state in ("starting", "error") else "",
                "uptime_s": int(time.time() - self.started) if self.state == "running" else 0,
            }

    @property
    def served_name(self) -> str:
        m = self.model or {}
        return Path(m["model_path"]).stem if m.get("model_path") else "local-model"

    def _tail(self, n: int = 12) -> str:
        if not self.log_path:
            return ""
        try:
            lines = Path(self.log_path).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(lines[-n:])

    def start(self, model: dict) -> bool:
        """Blocking: stop whatever runs, launch this model, wait for /health."""
        with self.lock:
            self._stop_locked()
            self.generation += 1
            gen = self.generation
            self.model = model
            self.state = "starting"
            self.error = self.hint = ""
            self.command = []
            if not model.get("complete") or not model.get("model_path"):
                return self._fail("o download deste modelo está incompleto",
                                  "Clique em Retomar para terminar o download.")
            profile = _read_json(Path(model["profile_path"])) if model.get("profile_path") else None
            try:
                port = serve_mod._free_port("127.0.0.1", self.cfg.backend_port)
                command, _server = serve_mod.build_command(
                    profile, Path(model["model_path"]), self.cfg.llama_bin, port,
                    model.get("context") if not profile else None,
                )
            except (EngineError, serve_mod.ServeError) as e:
                return self._fail(str(e), explain(str(e)))
            self.port = port
            self.command = command
            serve_mod.LOG_DIR.mkdir(parents=True, exist_ok=True)
            self.log_path = str(serve_mod.LOG_DIR / ("ui-%s-%s.log" % (
                model["id"], time.strftime("%Y%m%d-%H%M%S"))))
            self.log_file = open(self.log_path, "w", encoding="utf-8")
            try:
                self.proc = subprocess.Popen(
                    command, stdout=self.log_file, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except OSError as e:
                return self._fail("não consegui iniciar o llama-server: %s" % e, explain(str(e)))
            proc = self.proc
        ok = serve_mod.wait_health(port, self.cfg.startup_timeout, proc)
        with self.lock:
            if gen != self.generation:
                return False  # stopped or replaced while loading
            if not ok:
                code = proc.poll()
                tail = self._tail()
                self._stop_locked()
                self.state = "error"
                self.error = "llama-server não ficou pronto (código %s)" % code
                self.hint = explain(tail)
                return False
            self.state = "running"
            self.started = time.time()
            return True

    def _fail(self, error: str, hint: str) -> bool:
        self.state = "error"
        self.error = error
        self.hint = hint
        return False

    def _stop_locked(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is not None and proc.poll() is None:
            _terminate(proc)
        if self.log_file is not None:
            try:
                self.log_file.close()
            except OSError:
                pass
            self.log_file = None

    def stop(self) -> None:
        with self.lock:
            self.generation += 1
            self._stop_locked()
            self.state = "idle"
            self.error = self.hint = ""
            self.model = None
            self.command = []
            self.port = 0

    @property
    def running(self) -> bool:
        return self.status()["state"] == "running"


def _terminate(proc: subprocess.Popen, grace: float = 8.0) -> None:
    """SIGTERM the process group (tune spawns llama-bench/llama-server), then SIGKILL."""
    try:
        pgid = os.getpgid(proc.pid)
    except (OSError, AttributeError):
        pgid = None
    try:
        if pgid is not None and pgid != os.getpgid(0):
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            if pgid is not None and pgid != os.getpgid(0):
                os.killpg(pgid, signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


# --------------------------------------------------------------------------
# install jobs


class TuneTracker:
    """Turn `flagtune tune` stdout into structured progress for the UI.

    It reads the lines the pipeline already prints (placement.py, search.py,
    cli.py and the final report), so the UI shows real stages: placement probe,
    screen, confirm, context validation, plus the best flags and tok/s so far.
    """

    PROBE = re.compile(r"^probe\s+ncmoe=(\d+)\s+ub=(\d+)")
    FITS = re.compile(r"^\s+-> fits, (\d+) MiB free \(([\d.]+)s\)")
    ARROW = re.compile(r"^\s+-> (.*)")
    PRELOAD = re.compile(r"^preload\s+(.+)")
    SCREEN = re.compile(r"^screen (\d+)/(\d+)\s+(.+)")
    CONFIRM = re.compile(r"^confirm\s+(.+)")
    MEASURE = re.compile(r"^\s+-> tg ([\d.]+)(?: ± ([\d.]+))?\s+pp ([\d.]+)")
    REJECT = re.compile(r"^\s+rejected: (.*)")
    VALIDATE = re.compile(r"^validate context (\d+)")
    REPORT = re.compile(r"^flagtune \d+\.\d+")
    BEST = re.compile(r"^best\s+(\S.*)")
    DECODE = re.compile(r"^\s+decode\s+([\d.]+)(?: ± ([\d.]+))? tok/s\s+prefill\s+([\d.]+)")
    STOPPED = re.compile(r"^\s+stopped: (.*)")
    CTX_OK = re.compile(r"^context\s+(\d+) validated in ([\d.]+)s, (\d+) MiB")
    CTX_BAD = re.compile(r"^context\s+NOT validated \((.*)\)")

    def __init__(self) -> None:
        self.data = {
            "phase": "starting",  # starting, placement, screen, confirm, validate, report
            "seen": [],
            "step": 0,
            "total": 0,
            "current": "",
            "best": None,  # {"flags": label, "tg": , "tg_std": , "pp": , "stage": }
            "rows": [],    # [{"stage", "label", "tg", "pp", "tg_std", "ok", "error"}]
            "probes": [],  # [{"ncmoe", "ubatch", "ok", "free_mib", "error"}]
            "context": None,
            "validated": None,
            "stopped": "",
        }
        self.in_report = False

    def _phase(self, phase: str) -> None:
        self.data["phase"] = phase
        if phase not in self.data["seen"]:
            self.data["seen"].append(phase)

    @staticmethod
    def _flags(label: str) -> dict:
        out = {}
        for part in label.split():
            if "=" in part:
                k, v = part.split("=", 1)
                out[k] = v
        return out

    def _rebest(self) -> None:
        rows = [r for r in self.data["rows"] if r.get("ok") and r.get("tg") is not None]
        confirmed = [r for r in rows if r["stage"] == "confirm"]
        pool = confirmed or rows
        if pool:
            top = max(pool, key=lambda r: r["tg"])
            self.data["best"] = {"flags": top["label"], "flag_map": self._flags(top["label"]),
                                 "tg": top["tg"], "tg_std": top.get("tg_std"), "pp": top["pp"],
                                 "stage": top["stage"], "final": False}

    def feed(self, line: str) -> bool:
        line = line.rstrip("\n")
        d = self.data
        if self.in_report:
            m = self.BEST.match(line)
            if m:
                label = m.group(1).strip()
                d["best"] = dict(d["best"] or {}, flags=label, flag_map=self._flags(label), final=True)
                return True
            m = self.DECODE.match(line)
            if m and d["best"] is not None:
                d["best"].update(tg=float(m.group(1)), tg_std=float(m.group(2)) if m.group(2) else None,
                                 pp=float(m.group(3)))
                return True
            m = self.STOPPED.match(line)
            if m:
                d["stopped"] = m.group(1).strip()
                return True
            m = self.CTX_OK.match(line)
            if m:
                d["context"], d["validated"] = int(m.group(1)), True
                d["validated_free_mib"] = int(m.group(3))
                return True
            m = self.CTX_BAD.match(line)
            if m:
                d["validated"] = False
                d["validation_error"] = m.group(1)
                return True
            return False
        if self.REPORT.match(line):
            self.in_report = True
            self._phase("report")
            d["current"] = ""
            return True
        m = self.PROBE.match(line)
        if m:
            self._phase("placement")
            d["current"] = "ncmoe=%s ub=%s" % (m.group(1), m.group(2))
            d["probes"].append({"ncmoe": int(m.group(1)), "ubatch": int(m.group(2)), "ok": None})
            return True
        if d["phase"] == "placement" and d["probes"] and d["probes"][-1]["ok"] is None:
            m = self.FITS.match(line)
            if m:
                d["probes"][-1].update(ok=True, free_mib=int(m.group(1)), load_s=float(m.group(2)))
                return True
            m = self.ARROW.match(line)
            if m:
                d["probes"][-1].update(ok=False, error=m.group(1).strip())
                return True
        m = self.PRELOAD.match(line)
        if m:
            self._phase("screen")
            d["current"] = m.group(1).strip()
            return True
        m = self.SCREEN.match(line)
        if m:
            self._phase("screen")
            d["step"], d["total"] = int(m.group(1)), int(m.group(2))
            d["current"] = m.group(3).strip()
            d["rows"].append({"stage": "screen", "label": d["current"], "ok": None})
            return True
        m = self.CONFIRM.match(line)
        if m:
            if d["phase"] != "confirm":
                d["step"] = 0
            self._phase("confirm")
            d["step"] += 1
            d["total"] = max(d["total"] if d["phase"] == "confirm" else 0, 2, d["step"])
            d["current"] = m.group(1).strip()
            d["rows"].append({"stage": "confirm", "label": d["current"], "ok": None})
            return True
        m = self.MEASURE.match(line)
        if m and d["rows"] and d["rows"][-1]["ok"] is None:
            d["rows"][-1].update(ok=True, tg=float(m.group(1)),
                                 tg_std=float(m.group(2)) if m.group(2) else None, pp=float(m.group(3)))
            self._rebest()
            return True
        m = self.REJECT.match(line)
        if m and d["rows"] and d["rows"][-1]["ok"] is None:
            d["rows"][-1].update(ok=False, error=m.group(1).strip())
            return True
        m = self.VALIDATE.match(line)
        if m:
            self._phase("validate")
            d["context"] = int(m.group(1))
            d["current"] = "contexto %s" % m.group(1)
            return True
        if line.startswith("context validated by placement probe"):
            self._phase("validate")
            d["validated"] = True
            return True
        if "context not validated" in line:
            d["validated"] = False
            return True
        return False

    def snapshot(self) -> dict:
        snap = dict(self.data)
        snap["rows"] = [dict(r) for r in self.data["rows"]][-24:]
        snap["probes"] = [dict(p) for p in self.data["probes"]]
        snap["seen"] = list(self.data["seen"])
        if self.data["best"] is not None:
            snap["best"] = dict(self.data["best"])
        return snap


class Job:
    _ids = itertools.count(1)

    def __init__(self, kind: str, options: dict):
        self.id = "%d-%s" % (next(self._ids), os.urandom(3).hex())
        self.kind = kind
        self.options = options
        self.cond = threading.Condition()
        self.version = 0
        self.cancel = threading.Event()
        self.proc: Optional[subprocess.Popen] = None
        self.log = collections.deque(maxlen=400)
        self.data = {
            "id": self.id,
            "kind": kind,
            "stage": "queued",
            "message": "",
            "error": "",
            "hint": "",
            "dry_run": bool(options.get("dry_run")),
            "start": bool(options.get("start")),
            "model": None,
            "files": [],
            "file": "",
            "file_index": 0,
            "file_count": 0,
            "bytes_done": 0,
            "bytes_total": 0,
            "percent": 0.0,
            "dest": "",
            "tune_command": [],
            "tune": None,
            "created": time.time(),
            "finished": None,
        }

    def update(self, **kw) -> None:
        with self.cond:
            self.data.update(kw)
            total = self.data.get("bytes_total") or 0
            if total:
                self.data["percent"] = round(min(100.0, self.data["bytes_done"] * 100.0 / total), 1)
            if kw.get("stage") in TERMINAL:
                self.data["finished"] = time.time()
            self.version += 1
            self.cond.notify_all()

    def add_log(self, line: str) -> None:
        line = line.rstrip()
        if not line:
            return
        with self.cond:
            self.log.append(line)
            self.version += 1
            self.cond.notify_all()

    @property
    def terminal(self) -> bool:
        return self.data["stage"] in TERMINAL

    def snapshot(self, tail: int = 40) -> dict:
        with self.cond:
            snap = dict(self.data)
            snap["files"] = [dict(f) for f in self.data["files"]]
            if self.data.get("tune") is not None:
                snap["tune"] = dict(self.data["tune"])
            snap["log_tail"] = list(self.log)[-tail:]
            snap["version"] = self.version
            return snap

    def wait(self, after: int, timeout: float) -> int:
        with self.cond:
            if self.version == after and not self.terminal:
                self.cond.wait(timeout)
            return self.version


class Busy(Exception):
    pass


def tune_command(model, first: Path, context: int, cfg: Config, profile: Path) -> List[str]:
    """The exact `flagtune tune` subprocess `flagtune install` would run."""
    from .cli import _tune_command

    args = types.SimpleNamespace(preset=cfg.preset, max_seconds=cfg.max_seconds,
                                 llama_bin=cfg.llama_bin)
    return _tune_command(model, first, context, args, profile)


class App:
    """State shared by the HTTP handlers."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.runner = Runner(cfg)
        self.jobs: Dict[str, Job] = {}
        self.jobs_lock = threading.Lock()
        self._hw = None
        self._hw_at = 0.0
        self.hw_lock = threading.Lock()

    # --- hardware and recommendation

    def hardware(self, refresh: bool = False):
        with self.hw_lock:
            if refresh or self._hw is None or time.monotonic() - self._hw_at > 20:
                self._hw = detect(self.cfg.vram_mib)
                self._hw_at = time.monotonic()
            return self._hw

    def budget(self):
        hw = self.hardware()
        return (self.cfg.vram_mib or hw.vram_total_mib, self.cfg.ram_mib or hw.ram_total_mib,
                hw.unified_memory)

    def models(self):
        return catalog_mod.load(self.cfg.catalog)

    def plan(self, model_id: Optional[str] = None, quant: Optional[str] = None,
             context: int = 0) -> install_mod.Plan:
        vram, ram, unified = self.budget()
        return install_mod.plan_install(self.models(), vram, ram, unified,
                                        model_id=model_id, quant=quant, context=context)

    def llama(self) -> dict:
        out = {}
        for name in ("llama-bench", "llama-server"):
            try:
                out[name] = find_binary(self.cfg.llama_bin, name)
            except EngineError:
                out[name] = None
        ok = all(out.values())
        return {
            "bench": out["llama-bench"],
            "server": out["llama-server"],
            "ok": ok,
            "hint": "" if ok else explain("could not find llama-bench"),
        }

    def recommendation(self) -> dict:
        try:
            plan = self.plan()
        except (install_mod.InstallError, OSError, ValueError) as e:
            return {"error": str(e)}
        model, fit = plan.model, plan.fit
        label, explain_fit = FIT_LABELS.get(fit.status, ("tight", ""))
        dest = Path(self.cfg.models_dir) / model.id
        installed = next((m for m in installed_models(self.cfg.models_dir) if m["id"] == model.id), None)
        budget = None
        if plan.rung:
            r = plan.rung
            budget = {"kind": plan.kind, "vram_gb": r.get("vram_gb"), "ram_gb": r.get("ram_gb")}
        return {
            "id": model.id,
            "name": model.name,
            "repo": plan.repo,
            "quant": plan.quant,
            "download_gb": model.quants.get(plan.quant),
            "context": plan.context,
            "native_ctx": model.native_ctx,
            "practical_ctx": model.practical_ctx,
            "max_ctx": fit.max_ctx,
            "license": model.license,
            "modalities": model.modalities,
            "moe": model.moe,
            "looped": model.looped,
            "params_total_b": model.params_total_b,
            "params_active_b": model.params_active_b,
            "fit": fit.status,
            "fit_label": label,
            "fit_text": explain_fit,
            "host_gib": round(fit.host_mib / 1024.0, 1),
            "total_gib": round(fit.total_mib / 1024.0, 1),
            "reason": fit.reason,
            "evidence": model.evidence,
            "notes": model.notes,
            "tier": catalog_mod.TIER_NAMES.get(model.tiers.get("chat", 0), "-"),
            "budget": budget,
            "dest": str(dest),
            "installed": installed,
        }

    def grade_for(self, model_id: str, quant: str, context: int) -> Optional[dict]:
        """fit_model + fit_grade for one catalog model/quant/context on this machine."""
        model = next((m for m in self.models() if m.id == model_id), None)
        if model is None or quant not in model.quants:
            return None
        vram, ram, unified = self.budget()
        fit = catalog_mod.fit_model(model, quant, vram, ram, context or catalog_mod.DEFAULT_BROWSE_CONTEXT,
                                    unified)
        return {"grade": catalog_mod.fit_grade(fit, vram, ram, unified), "status": fit.status,
                "reason": fit.reason}

    def browse(self) -> dict:
        vram, ram, unified = self.budget()
        models = self.models()
        data = catalog_mod.browse(models, vram, ram, unified)
        installed = {m["catalog_id"]: m for m in installed_models(self.cfg.models_dir)}
        out = []
        for e in data["entries"]:
            model = e["model"]
            quants = []
            for q, (fit, grade) in e["fits"].items():
                quants.append({
                    "quant": q,
                    "download_gb": model.quants[q],
                    "context": fit.context,
                    "status": fit.status,
                    "fit_label": FIT_LABELS.get(fit.status, ("tight", ""))[0],
                    "fit_text": FIT_LABELS.get(fit.status, ("", ""))[1],
                    "grade": grade,
                    "total_gib": round(fit.total_mib / 1024.0, 1),
                    "host_gib": round(fit.host_mib / 1024.0, 1),
                    "headroom_gib": round(fit.headroom_mib / 1024.0, 1),
                    "reason": fit.reason,
                })
            badges = []
            if e["recommended"]:
                badges.append("recommended")
            if e["grade"] == "tight":
                badges.append("tight")
            elif e["grade"] == "no":
                badges.append("nofit")
            badges.append("moe" if model.moe else "dense")
            if model.looped:
                badges.append("looped")
            manual = e["manual"]
            out.append({
                "id": model.id,
                "name": model.name,
                "repo": model.repo,
                "badges": badges,
                "recommended": e["recommended"],
                "grade": e["grade"],
                "quant": e["quant"],
                "context": e["context"],
                "quants": quants,
                "moe": model.moe,
                "looped": model.looped,
                "loop": model.loop,
                "params_total_b": model.params_total_b,
                "params_active_b": model.params_active_b,
                "native_ctx": model.native_ctx,
                "practical_ctx": model.practical_ctx,
                "license": model.license,
                "modalities": model.modalities,
                "tier": catalog_mod.TIER_NAMES.get(model.tiers.get("chat", 0), "-"),
                "notes": model.notes,
                "evidence": model.evidence,
                "manual_rank": manual["rank"] if manual else None,
                "manual_noted": bool(manual and manual.get("noted")),
                "manual_note": (manual or {}).get("note_pt") or (manual or {}).get("note", ""),
                "installed": installed.get(model.id),
            })
        manual = data["manual"]
        return {
            "models": out,
            "manual": {"vram_gb": manual.get("vram_gb"), "ram_gb": manual.get("ram_gb"),
                       "note": manual.get("note", "")} if manual else None,
            "budget": {"vram_mib": vram, "ram_mib": ram, "unified": unified},
            "thresholds": {
                "tight_vram_headroom_mib": catalog_mod.TIGHT_VRAM_HEADROOM_MIB,
                "tight_host_share": catalog_mod.TIGHT_HOST_SHARE,
                "tight_cpu_share": catalog_mod.TIGHT_CPU_SHARE,
            },
        }

    def state(self) -> dict:
        from .cli import _hw_dict

        hw = self.hardware()
        vram, ram, unified = self.budget()
        with self.jobs_lock:
            active = [j.snapshot(10) for j in self.jobs.values() if not j.terminal]
        return {
            "hardware": dict(_hw_dict(hw), backend=hw.backend, summary=hw.summary(),
                             vram_budget_mib=vram, ram_budget_mib=ram, unified=unified,
                             has_gpu=hw.has_gpu),
            "recommendation": self.recommendation(),
            "installed": [self._graded(m) for m in installed_models(self.cfg.models_dir)],
            "running": self.runner.status(),
            "jobs": active,
            "llama": self.llama(),
            "models_dir": str(self.cfg.models_dir),
        }

    def _graded(self, entry: dict) -> dict:
        try:
            g = self.grade_for(entry["catalog_id"], entry.get("quant") or "", int(entry.get("context") or 0))
        except (OSError, ValueError):
            g = None
        return dict(entry, grade=(g or {}).get("grade"), fit_status=(g or {}).get("status"))

    def find_installed(self, model_id: str) -> Optional[dict]:
        return next((m for m in installed_models(self.cfg.models_dir) if m["id"] == model_id), None)

    def uninstall_model(self, model_id: str) -> dict:
        """Delete one downloaded model directory, stopping it first if needed."""
        entry = self.find_installed(model_id)
        if entry is None:
            raise LookupError("modelo não instalado")
        with self.jobs_lock:
            busy = next((j for j in self.jobs.values()
                         if not j.terminal and j.options.get("model") == entry.get("catalog_id")), None)
        if busy is not None:
            raise RuntimeError("há uma instalação deste modelo em andamento")
        if not Path(entry["id"]).name == entry["id"]:
            raise RuntimeError("nome de modelo inválido")
        root = Path(self.cfg.models_dir).expanduser().resolve()
        dest = (root / entry["id"]).resolve()
        if dest.parent != root or dest.is_symlink() or not dest.is_dir():
            raise RuntimeError("caminho de modelo inválido")
        if self.runner.status().get("model_id") == entry["id"]:
            self.runner.stop()
        freed = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
        shutil.rmtree(dest)
        return {"ok": True, "id": entry["id"], "freed_bytes": freed}

    # --- jobs

    def start_install(self, options: dict) -> Job:
        with self.jobs_lock:
            for j in self.jobs.values():
                if j.kind == "install" and not j.terminal:
                    raise Busy(j.id)
            job = Job("install", options)
            self.jobs[job.id] = job
        threading.Thread(target=self._install_worker, args=(job,), daemon=True,
                         name="flagtune-install-%s" % job.id).start()
        return job

    def get_job(self, job_id: str) -> Optional[Job]:
        with self.jobs_lock:
            return self.jobs.get(job_id)

    def cancel_job(self, job: Job) -> None:
        job.cancel.set()
        proc = job.proc
        if proc is not None and proc.poll() is None:
            threading.Thread(target=_terminate, args=(proc,), daemon=True).start()
        if job.data["stage"] == "starting":
            self.runner.stop()

    def _install_worker(self, job: Job) -> None:
        try:
            self._install(job)
        except install_mod.InstallCancelled:
            job.update(stage="cancelled", message="Cancelado. O que já foi baixado ficou guardado; "
                                                  "Retomar continua de onde parou.")
        except Exception as e:  # report every failure; never leave a spinner
            msg = str(e) or e.__class__.__name__
            job.add_log("erro: %s" % msg)
            job.update(stage="error", error=msg, hint=explain(msg))

    def _check_cancel(self, job: Job) -> None:
        if job.cancel.is_set():
            raise install_mod.InstallCancelled("cancelled")

    def _install(self, job: Job) -> None:
        opts = job.options
        preset_name = opts.get("preset") or self.cfg.preset
        if preset_name not in presets_mod.PRESETS:
            raise install_mod.InstallError("unknown preset %s" % preset_name)
        cfg = replace(self.cfg, preset=preset_name)
        job.update(stage="resolving", message="Escolhendo modelo e listando arquivos no Hugging Face…")
        plan = self.plan(opts.get("model") or None, opts.get("quant") or None,
                         int(opts.get("context") or 0))
        model = plan.model
        job.update(model={"id": model.id, "name": model.name, "quant": plan.quant,
                          "context": plan.context, "repo": plan.repo, "fit": plan.fit.status})
        job.add_log("modelo: %s · %s · contexto %d · %s" % (model.name, plan.quant, plan.context, plan.repo))
        tree = install_mod.fetch_tree(plan.repo)
        self._check_cancel(job)
        files = install_mod.pick_files(tree, quant=plan.quant, vision=bool(opts.get("vision")))
        dest = Path(cfg.models_dir) / model.id
        profile = dest / "profile.json"
        first = dest / files[0].path
        do_tune = not opts.get("no_tune")
        tcmd = tune_command(model, first, plan.context, cfg, profile) if do_tune else []
        total = sum(f.size for f in files)
        rows = []
        for f in files:
            p = dest / f.path
            have = p.stat().st_size if p.is_file() else 0
            rows.append({"path": f.path, "size": f.size, "have": min(have, f.size) if f.size else have,
                         "sha256": bool(f.sha256), "state": "pronto" if f.size and have == f.size else
                         ("parcial" if have else "pendente")})
        left = install_mod.missing_bytes(files, dest)
        job.update(files=rows, file_count=len(files), bytes_total=total,
                   bytes_done=total - left, dest=str(dest), tune_command=tcmd)
        for f in files:
            job.add_log("arquivo: %s  %s" % (f.path, install_mod.human(f.size)))
        if left < total:
            job.add_log("já no disco: %s (será verificado e reaproveitado)" % install_mod.human(total - left))

        if opts.get("dry_run"):
            job.add_log("simulação: nada foi baixado")
            job.update(stage="done", message="Simulação: %d arquivo(s), %s. Nada foi baixado." % (
                len(files), install_mod.human(total)))
            return

        # Fail before a 32 GB download if the next steps cannot run.
        if do_tune:
            find_binary(cfg.llama_bin, "llama-bench")
        if opts.get("start"):
            find_binary(cfg.llama_bin, "llama-server")
        probe = dest
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free = shutil.disk_usage(str(probe)).free
        if left + (512 << 20) > free:
            raise install_mod.InstallError(
                "espaço insuficiente: faltam %s, livres %s em %s" % (
                    install_mod.human(left), install_mod.human(free), probe))

        install_mod.write_manifest(dest, plan, files)
        done_before = [0]
        speed = {"t": time.monotonic(), "b": total - left, "bps": 0.0}

        def progress(remote, have, _total):
            idx = next(i for i, f in enumerate(files) if f.path == remote.path)
            rows[idx]["have"] = have
            rows[idx]["state"] = "pronto" if remote.size and have >= remote.size else "baixando"
            done = done_before[0] + have
            now = time.monotonic()
            dt = now - speed["t"]
            if dt >= 2.0:
                inst = (done - speed["b"]) / dt
                speed["bps"] = inst if not speed["bps"] else 0.6 * speed["bps"] + 0.4 * inst
                speed["t"], speed["b"] = now, done
            job.update(bytes_done=done, files=rows, bps=round(max(0.0, speed["bps"])))

        for i, remote in enumerate(files):
            self._check_cancel(job)
            path = dest / remote.path
            have = path.stat().st_size if path.is_file() else 0
            if remote.size and have == remote.size:
                rows[i]["state"] = "verificando"
                job.update(stage="verifying", file=remote.path, file_index=i + 1, files=rows,
                           message="Verificando arquivo já baixado (%s)…" % (
                               "SHA-256" if remote.sha256 else "tamanho"))
            else:
                job.update(stage="downloading", file=remote.path, file_index=i + 1,
                           message="Baixando %d de %d" % (i + 1, len(files)))
                if have:
                    job.add_log("retomando %s a partir de %s" % (remote.path, install_mod.human(have)))
            try:
                install_mod.download_file(plan.repo, remote, path, progress, job.cancel)
            except OSError as e:
                raise install_mod.InstallError("%s: %s" % (remote.path, e))
            rows[i]["have"] = remote.size
            rows[i]["state"] = "pronto"
            done_before[0] += remote.size
            job.update(bytes_done=done_before[0], files=rows)
            job.add_log("ok: %s" % remote.path)

        job.add_log("download completo em %s" % dest)
        if do_tune:
            self._tune(job, tcmd, profile)
        if opts.get("start"):
            self._check_cancel(job)
            entry = self.find_installed(model.id)
            job.update(stage="starting", message="Carregando o modelo na GPU com os flags ajustados…")
            if entry is None or not self.runner.start(entry):
                self._check_cancel(job)
                st = self.runner.status()
                raise install_mod.InstallError(st["error"] or "llama-server não iniciou")
            job.add_log("rodando: " + " ".join(self.runner.command))
            job.update(stage="done", message="Pronto! O modelo está rodando.")
            return
        job.update(stage="done", message="Instalado%s." % (" e ajustado" if do_tune else ""))

    def _tune(self, job: Job, cmd: List[str], profile: Path) -> None:
        self._check_cancel(job)
        job.update(stage="tuning", message="Medindo os melhores flags para a sua máquina (alguns minutos)…")
        job.add_log("$ " + " ".join(cmd))
        env = dict(os.environ)
        env["PYTHONPATH"] = PACKAGE_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONUNBUFFERED"] = "1"
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace", env=env, start_new_session=True)
        except OSError as e:
            raise install_mod.InstallError("não consegui iniciar o tune: %s" % e)
        job.proc = proc
        tail = collections.deque(maxlen=60)
        tracker = TuneTracker()
        job.update(tune=tracker.snapshot())
        assert proc.stdout is not None
        for line in proc.stdout:
            tail.append(line.rstrip())
            job.add_log(line)
            changed = tracker.feed(line)
            if line.strip() and not tracker.in_report:
                job.update(message=line.strip()[:160], tune=tracker.snapshot())
            elif changed:
                job.update(tune=tracker.snapshot())
        code = proc.wait()
        job.proc = None
        self._check_cancel(job)
        if code != 0 or not profile.is_file():
            text = "\n".join(tail)
            raise install_mod.InstallError(
                "tune saiu com código %d (o download foi mantido)%s" % (
                    code, ": memória insuficiente" if OOM_RE.search(text) else ""))
        job.add_log("perfil: %s" % profile)


# --------------------------------------------------------------------------
# HTTP


class UIHandler(serve_mod.GatewayHandler):
    server_version = "flagtune-ui/0.1"
    app: App = None  # set by make_server

    # GatewayHandler._proxy reads these; route them to the live runner.
    @property
    def backend_port(self) -> int:  # type: ignore[override]
        return self.app.runner.port

    @property
    def model_id(self) -> str:  # type: ignore[override]
        return self.app.runner.served_name

    def log_message(self, fmt, *args) -> None:
        if os.environ.get("FLAGTUNE_UI_QUIET"):
            return
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    def _send_bytes(self, body: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length > MAX_BODY:
            raise ValueError("corpo grande demais")
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("esperado um objeto JSON")
        return data

    def _same_origin(self) -> bool:
        """Block cross-site POSTs: a web page cannot drive installs or starts."""
        origin = self.headers.get("Origin")
        if not origin:
            return True
        return urlparse(origin).netloc == (self.headers.get("Host") or "")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        query = urlparse(self.path).query
        if path in ("/", "/index.html"):
            try:
                self._send_bytes(UI_FILE.read_bytes(), "text/html; charset=utf-8")
            except OSError as e:
                self._json({"error": "ui.html ausente: %s" % e}, 500)
            return
        if path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            return
        if path.startswith("/lively/"):
            self._static(path[len("/lively/"):])
            return
        if path == "/api/state":
            if "refresh=1" in query:
                self.app.hardware(refresh=True)
            self._json(self.app.state())
            return
        if path == "/api/models":
            try:
                self._json(self.app.browse())
            except (OSError, ValueError) as e:
                self._json({"error": str(e)}, 500)
            return
        if path == "/api/tiers":
            try:
                text = catalog_mod.tiers_text(catalog_mod.load_tiers(), self.app.models())
            except (OSError, ValueError) as e:
                self._json({"error": str(e)}, 500)
                return
            self._json({"text": text})
            return
        if path == "/api/status":  # what the chat polls
            st = self.app.runner.status()
            self._json({"ok": st["state"] == "running" and self._backend_ok(),
                        "state": st["state"], "model": st["served_name"],
                        "context": st["context"], "uptime_s": st["uptime_s"]})
            return
        m = re.fullmatch(r"/api/jobs/([\w-]+)(/events)?", path)
        if m:
            job = self.app.get_job(m.group(1))
            if job is None:
                self._json({"error": "job não encontrado"}, 404)
            elif m.group(2):
                self._events(job)
            else:
                self._json(job.snapshot(200))
            return
        if path == "/health":
            self._json({"ok": True, "backend": self.app.runner.status()["state"]})
            return
        if path.startswith("/v1/"):
            if not self.app.runner.running:
                self._json({"error": {"message": "nenhum modelo rodando; inicie um em http://%s/" %
                                      (self.headers.get("Host") or "localhost"),
                                      "type": "unavailable"}}, 503)
                return
            super().do_GET()
            return
        self._json({"error": "não encontrado"}, 404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path.startswith("/v1/"):
            if not self.app.runner.running:
                self._json({"error": {"message": "nenhum modelo rodando", "type": "unavailable"}}, 503)
                return
            self._proxy("POST", path)
            return
        if not self._same_origin():
            self._json({"error": "origem não permitida"}, 403)
            return
        try:
            body = self._body()
        except ValueError as e:
            self._json({"error": "JSON inválido: %s" % e}, 400)
            return
        if path == "/api/install":
            opts = {k: body.get(k) for k in ("model", "quant", "context", "dry_run", "no_tune",
                                             "start", "vision", "preset")}
            if opts.get("preset") and opts["preset"] not in presets_mod.PRESETS:
                self._json({"error": "preset desconhecido: %s" % opts["preset"]}, 400)
                return
            if opts.get("model") and opts.get("quant"):
                try:
                    g = self.app.grade_for(opts["model"], opts["quant"], int(opts.get("context") or 0))
                except (OSError, ValueError):
                    g = None
                if g is None:
                    self._json({"error": "modelo/quant desconhecido no catálogo"}, 400)
                    return
                if g["grade"] == "no" and not opts.get("dry_run"):
                    if not body.get("force"):
                        self._json({"error": "este modelo não cabe nesta máquina (%s); envie force para "
                                             "baixar mesmo assim" % g["reason"], "grade": "no"}, 409)
                        return
                    opts["start"] = False  # never auto-start a model that does not fit
            try:
                job = self.app.start_install(opts)
            except Busy as e:
                self._json({"error": "já existe uma instalação em andamento", "job_id": str(e)}, 409)
                return
            self._json({"job_id": job.id, "events": "/api/jobs/%s/events" % job.id}, 202)
            return
        m = re.fullmatch(r"/api/jobs/([\w-]+)/cancel", path)
        if m:
            job = self.app.get_job(m.group(1))
            if job is None:
                self._json({"error": "job não encontrado"}, 404)
                return
            self.app.cancel_job(job)
            self._json({"ok": True, "job_id": job.id})
            return
        m = re.fullmatch(r"/api/models/([\w.\-]+)/uninstall", path)
        if m:
            try:
                result = self.app.uninstall_model(m.group(1))
            except LookupError as e:
                self._json({"error": str(e)}, 404)
            except RuntimeError as e:
                self._json({"error": str(e)}, 409)
            except OSError as e:
                self._json({"error": "não consegui apagar: %s" % e}, 500)
            else:
                self._json(result)
            return
        m = re.fullmatch(r"/api/models/([\w.\-]+)/start", path)
        if m:
            entry = self.app.find_installed(m.group(1))
            if entry is None:
                self._json({"error": "modelo não instalado"}, 404)
                return
            graded = self.app._graded(entry)
            if graded.get("grade") == "no" and not body.get("force"):
                self._json({"error": "este modelo não cabe nesta máquina; envie force para tentar",
                            "grade": "no"}, 409)
                return
            threading.Thread(target=self.app.runner.start, args=(entry,), daemon=True).start()
            for _ in range(20):  # let the state flip before answering
                if self.app.runner.status()["model_id"] == entry["id"]:
                    break
                time.sleep(0.01)
            self._json({"ok": True, "running": self.app.runner.status()}, 202)
            return
        if path == "/api/stop":
            self.app.runner.stop()
            self._json({"ok": True, "running": self.app.runner.status()})
            return
        self._json({"error": "não encontrado"}, 404)

    def _static(self, rel: str) -> None:
        """Serve the bundled Lively UI kit (css/js/fonts) and nothing else."""
        target = (LIVELY_DIR / rel).resolve()
        ctype = STATIC_TYPES.get(target.suffix)
        if ctype is None or LIVELY_DIR.resolve() not in target.parents or not target.is_file():
            self._json({"error": "não encontrado"}, 404)
            return
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=3600")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _events(self, job: Job) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        last = -1
        try:
            while True:
                version = job.wait(last, timeout=15.0)
                if version == last:
                    self.wfile.write(b": ping\n\n")
                else:
                    snap = job.snapshot(40)
                    last = snap["version"]
                    data = json.dumps(snap, ensure_ascii=False)
                    self.wfile.write(("event: progress\ndata: %s\n\n" % data).encode("utf-8"))
                    if snap["stage"] in TERMINAL:
                        self.wfile.write(b"event: end\ndata: {}\n\n")
                        self.wfile.flush()
                        return
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return


class UIServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(cfg: Config, host: str = "127.0.0.1", port: int = DEFAULT_PORT):
    app = App(cfg)
    handler = type("BoundUIHandler", (UIHandler,), {"app": app})
    httpd = UIServer((host, port), handler)
    return httpd, app


def run(cfg: Config, host: str, port: int) -> int:
    bind = host
    if host == "tailscale":
        try:
            bind = subprocess.check_output(["tailscale", "ip", "-4"], text=True).strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError) as e:
            raise serve_mod.ServeError("cannot read the Tailscale IP: %s" % e)
    try:
        httpd, app = make_server(cfg, bind, port)
    except OSError as e:
        raise serve_mod.ServeError("cannot bind %s:%d: %s" % (bind, port, e))
    print("flagtune ui: http://%s:%d/" % (bind, port), flush=True)
    print("models:      %s" % cfg.models_dir, flush=True)
    llama = app.llama()
    print("llama.cpp:   %s" % (llama["server"] or "not found (pass --llama-bin or set LLAMA_BIN)"),
          flush=True)
    print("api:         http://%s:%d/v1 (when a model is running)" % (bind, port), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        app.runner.stop()
        for job in list(app.jobs.values()):
            if not job.terminal:
                app.cancel_job(job)
    return 0
