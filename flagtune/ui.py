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
import hmac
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
from urllib.parse import parse_qs, urlparse

from . import catalog as catalog_mod
from . import install as install_mod
from . import library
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
    # The gateway: /v1 is what a harness talks to.
    api_key: str = ""          # when set, /v1 needs "Authorization: Bearer <key>"
    api_only: bool = False     # headless: only /v1 and /health, no web UI or /api
    autoload: bool = True      # a /v1 request naming an installed model loads it
    scan_dirs: List[str] = field(default_factory=list)  # extra folders to look for GGUFs


# --------------------------------------------------------------------------
# errors -> actionable pt-BR text


def explain(error: str) -> str:
    """Turn a raw error into one sentence a beginner can act on."""
    e = error or ""
    low = e.lower()
    if "llama-bench" in low or "llama-server" in low and "could not find" in low:
        return ("O llama.cpp não foi encontrado. Instale o llama.cpp e reinicie com "
                "`flagtune ui --llama-bin /pasta/do/llama.cpp/bin` (ou defina LLAMA_BIN).")
    if "nothing in the catalog fits" in low:
        return ("Nenhum modelo do catálogo cabe nesta máquina deixando espaço para o "
                "sistema (o flagtune reserva 3 a 4 GB de RAM para o SO). Use um GGUF "
                "seu em Modelos → Trazer o seu, ou rode `flagtune local`.")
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
# installed models (the library module owns the on-disk layout)


def _read_json(path: Path) -> Optional[dict]:
    return library.read_json(path)


installed_models = library.installed_models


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
        self.last_model_id: Optional[str] = None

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
        """The model id clients use: the library folder name (stable, short)."""
        m = self.model or {}
        return m.get("id") or "local-model"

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
            if model.get("mmproj") and "--mmproj" not in command:
                command += ["--mmproj", model["mmproj"]]
            if "--alias" not in command and "-a" not in command:
                command += ["--alias", model["id"]]
            self.port = port
            self.command = command
            self.last_model_id = model["id"]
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
                d["step"], d["total"] = 0, 2  # the screen's total does not carry over
            self._phase("confirm")
            d["step"] += 1
            d["total"] = max(d["total"], d["step"])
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
        self.load_lock = threading.Lock()  # one model load at a time (UI or gateway)
        self._scan = (0.0, None)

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
            "installed": self.library(),
            "running": self.runner.status(),
            "jobs": active,
            "llama": self.llama(),
            "models_dir": str(self.cfg.models_dir),
            "api": {"key_required": bool(self.cfg.api_key), "autoload": self.cfg.autoload},
        }

    def library(self) -> List[dict]:
        return [self._graded(m) for m in installed_models(self.cfg.models_dir)]

    def _graded(self, entry: dict) -> dict:
        g = None
        if not entry.get("custom"):
            try:
                g = self.grade_for(entry["catalog_id"], entry.get("quant") or "", int(entry.get("context") or 0))
            except (OSError, ValueError):
                g = None
        if g is None and entry.get("complete") and entry.get("model_path"):
            vram, ram, unified = self.budget()
            g = library.custom_fit(entry["model_path"], vram, ram, unified, int(entry.get("context") or 0))
        return dict(entry, grade=(g or {}).get("grade"), fit_status=(g or {}).get("status"))

    def find_installed(self, model_id: str) -> Optional[dict]:
        return next((m for m in installed_models(self.cfg.models_dir) if m["id"] == model_id), None)

    def _job_on(self, entry: dict) -> Optional["Job"]:
        with self.jobs_lock:
            return next((j for j in self.jobs.values() if not j.terminal and (
                j.data.get("target") == entry["id"] or j.options.get("model") == entry.get("catalog_id"))), None)

    def uninstall_model(self, model_id: str) -> dict:
        """Delete one library folder, stopping it first if needed. Linked weights stay put."""
        entry = self.find_installed(model_id)
        if entry is None:
            raise LookupError("modelo não instalado")
        if self._job_on(entry) is not None:
            raise RuntimeError("há uma tarefa deste modelo em andamento")
        if self.runner.status().get("model_id") == entry["id"]:
            self.runner.stop()
        try:
            return library.remove(self.cfg.models_dir, entry["id"])
        except library.LibraryError:
            raise RuntimeError("caminho de modelo inválido")

    # --- the gateway: which model answers a /v1 request

    def resolve(self, name: Optional[str]) -> Optional[dict]:
        """An installed, complete model by id, file stem, catalog id or display name."""
        if not name:
            return None
        n = str(name).strip()
        for prefix in ("flagtune/", "openai/", "local/"):
            if n.lower().startswith(prefix):
                n = n[len(prefix):]
        low = n.lower()
        entries = [m for m in installed_models(self.cfg.models_dir) if m["complete"]]
        for test in (lambda m: m["id"] == n,
                     lambda m: m["id"].lower() == low,
                     lambda m: m["model_path"] and Path(m["model_path"]).stem.lower() == low,
                     lambda m: str(m.get("catalog_id") or "").lower() == low,
                     lambda m: str(m.get("name") or "").lower() == low):
            hit = [m for m in entries if test(m)]
            if hit:
                return hit[0]
        return None

    def default_entry(self) -> Optional[dict]:
        """Last model started, else the newest tuned one, else the newest complete one."""
        entries = [m for m in installed_models(self.cfg.models_dir) if m["complete"]]
        if not entries:
            return None
        last = next((m for m in entries if m["id"] == self.runner.last_model_id), None)
        if last:
            return last
        entries.sort(key=lambda m: (bool(m["tuned"]), m.get("mtime") or 0), reverse=True)
        return entries[0]

    def gpu_job(self) -> Optional["Job"]:
        """A job that is measuring on (or loading into) the GPU right now."""
        with self.jobs_lock:
            return next((j for j in self.jobs.values()
                         if not j.terminal and j.data["stage"] in ("tuning", "starting")), None)

    def ensure_running(self, entry: dict) -> bool:
        """Load this model unless it is already the one running; blocks until /health."""
        with self.load_lock:
            st = self.runner.status()
            if st["model_id"] == entry["id"] and st["state"] == "running":
                return True
            if st["model_id"] == entry["id"] and st["state"] == "starting":
                deadline = time.monotonic() + self.cfg.startup_timeout + 5
                while time.monotonic() < deadline and self.runner.status()["state"] == "starting":
                    time.sleep(0.2)
                return self.runner.status()["state"] == "running"
            return self.runner.start(entry)

    def route_model(self, name: Optional[str]):
        """(entry, None) for the model that should answer, or (None, (status, message))."""
        st = self.runner.status()
        running = st["state"] == "running"
        entry = self.resolve(name)
        if entry is None:
            if running:  # an unknown name ("gpt-4o", a harness default) goes to what is loaded
                return self.find_installed(st["model_id"]) or {"id": st["model_id"]}, None
            if not self.cfg.autoload:
                return None, (503, "no model is running; start one in the flagtune UI or with `flagtune serve`")
            entry = self.default_entry()
            if entry is None:
                return None, (503, "no model installed; open the flagtune UI or run `flagtune import`")
        if running and st["model_id"] == entry["id"]:
            return entry, None
        if not self.cfg.autoload:
            return None, (409, "model %s is not loaded (%s is); autoload is off" % (
                entry["id"], st["model_id"] or "nothing"))
        busy = self.gpu_job()
        if busy is not None and busy.data["stage"] == "tuning":
            return None, (503, "flagtune is measuring flags on the GPU; try again in a few minutes")
        if self._graded(entry).get("grade") == "no":
            return None, (409, "model %s does not fit this machine; start it from the UI to force it" % entry["id"])
        if not self.ensure_running(entry):
            st = self.runner.status()
            return None, (502, "model %s failed to load: %s" % (entry["id"], st.get("error") or "unknown error"))
        return entry, None

    # --- bring your own / take it out

    def scan(self, refresh: bool = False) -> List[dict]:
        at, data = self._scan
        if refresh or data is None or time.monotonic() - at > 20:
            roots = library.default_scan_roots(self.cfg.scan_dirs)
            data = {"found": library.scan(roots, self.cfg.models_dir),
                    "roots": [str(r) for r in roots if r.is_dir()]}
            self._scan = (time.monotonic(), data)
        return data

    def hf_choices(self, repo: str) -> dict:
        tree = install_mod.fetch_tree(repo)
        data = library.hf_groups(tree)
        vram, ram, unified = self.budget()
        for g in data["groups"]:
            g["fit"] = library.rough_fit(g["size"], vram, ram, unified)
            g["fit_label"] = FIT_LABELS.get(g["fit"], ("tight", ""))[0] if g["fit"] != "no" else "não cabe"
            prev = library.hf_entry_for(self.cfg.models_dir, repo, g["files"])
            g["installed"] = prev["id"] if prev else None
        data["repo"] = repo
        return data

    # --- jobs

    def _start_job(self, kind: str, options: dict, target: Optional[str] = None) -> "Job":
        with self.jobs_lock:
            for j in self.jobs.values():
                if not j.terminal:
                    raise Busy(j.id)
            job = Job(kind, options)
            job.data["target"] = target
            self.jobs[job.id] = job
        threading.Thread(target=self._job_worker, args=(job,), daemon=True,
                         name="flagtune-%s-%s" % (kind, job.id)).start()
        return job

    def start_install(self, options: dict) -> "Job":
        return self._start_job("hf" if options.get("repo") else "install", options)

    def start_tune(self, entry: dict, options: dict) -> "Job":
        return self._start_job("tune", dict(options, model_id=entry["id"]), entry["id"])

    def start_copy_import(self, options: dict) -> "Job":
        return self._start_job("import", options)

    def start_export(self, entry: dict, options: dict) -> "Job":
        return self._start_job("export", dict(options, model_id=entry["id"]), entry["id"])

    def get_job(self, job_id: str) -> Optional["Job"]:
        with self.jobs_lock:
            return self.jobs.get(job_id)

    def cancel_job(self, job: "Job") -> None:
        job.cancel.set()
        proc = job.proc
        if proc is not None and proc.poll() is None:
            threading.Thread(target=_terminate, args=(proc,), daemon=True).start()
        if job.data["stage"] == "starting":
            self.runner.stop()

    CANCELLED = {
        "install": "Cancelado. O que já foi baixado ficou guardado; Retomar continua de onde parou.",
        "hf": "Cancelado. O que já foi baixado ficou guardado; Retomar continua de onde parou.",
        "tune": "Medição cancelada. O perfil anterior continua valendo.",
        "import": "Cancelado. O arquivo original não foi tocado.",
        "export": "Cancelado. Nada saiu da biblioteca.",
    }

    def _job_worker(self, job: "Job") -> None:
        work = {"install": self._install, "hf": self._install, "tune": self._retune,
                "import": self._copy_import, "export": self._export}[job.kind]
        try:
            work(job)
        except (install_mod.InstallCancelled, library.LibraryCancelled):
            job.update(stage="cancelled", message=self.CANCELLED.get(job.kind, "Cancelado."))
        except Exception as e:  # report every failure; never leave a spinner
            msg = str(e) or e.__class__.__name__
            job.add_log("erro: %s" % msg)
            job.update(stage="error", error=msg, hint=explain(msg))

    _install_worker = _job_worker  # older name

    def _check_cancel(self, job: "Job") -> None:
        if job.cancel.is_set():
            raise install_mod.InstallCancelled("cancelled")

    @staticmethod
    def _meter(job: "Job", base: int = 0):
        """A progress callback that tracks bytes and a smoothed speed."""
        speed = {"t": time.monotonic(), "b": base, "bps": 0.0}

        def update(done: int, **kw) -> None:
            now = time.monotonic()
            dt = now - speed["t"]
            if dt >= 2.0:
                inst = (done - speed["b"]) / dt
                speed["bps"] = inst if not speed["bps"] else 0.6 * speed["bps"] + 0.4 * inst
                speed["t"], speed["b"] = now, done
            job.update(bytes_done=done, bps=round(max(0.0, speed["bps"])), **kw)
        return update

    def _cfg_for(self, opts: dict) -> Config:
        preset_name = opts.get("preset") or self.cfg.preset
        if preset_name not in presets_mod.PRESETS:
            raise install_mod.InstallError("unknown preset %s" % preset_name)
        return replace(self.cfg, preset=preset_name)

    def _spec_catalog(self, job: "Job", cfg: Config) -> dict:
        opts = job.options
        job.update(stage="resolving", message="Escolhendo modelo e listando arquivos no Hugging Face…")
        plan = self.plan(opts.get("model") or None, opts.get("quant") or None,
                         int(opts.get("context") or 0))
        model = plan.model
        job.update(model={"id": model.id, "name": model.name, "quant": plan.quant,
                          "context": plan.context, "repo": plan.repo, "fit": plan.fit.status},
                   target=model.id)
        job.add_log("modelo: %s · %s · contexto %d · %s" % (model.name, plan.quant, plan.context, plan.repo))
        tree = install_mod.fetch_tree(plan.repo)
        self._check_cancel(job)
        files = install_mod.pick_files(tree, quant=plan.quant, vision=bool(opts.get("vision")))
        dest = Path(cfg.models_dir) / model.id
        profile = dest / "profile.json"
        first = dest / _main_file(files).path
        tcmd = tune_command(model, first, plan.context, cfg, profile) if not opts.get("no_tune") else []
        return {"repo": plan.repo, "files": files, "dest": dest, "profile": profile, "tcmd": tcmd,
                "ident": model.id, "manifest": lambda: install_mod.write_manifest(dest, plan, files)}

    def _spec_hf(self, job: "Job", cfg: Config) -> dict:
        """Bring your own from Hugging Face: any GGUF repo, not only the catalog."""
        opts = job.options
        repo = normalize_repo(opts.get("repo") or "")
        job.update(stage="resolving", message="Listando arquivos em %s…" % repo)
        tree = install_mod.fetch_tree(repo)
        self._check_cancel(job)
        wanted = [str(f) for f in (opts.get("files") or []) if f]
        files = install_mod.pick_files(tree, quant=opts.get("quant") or None, files=wanted or None,
                                       vision=bool(opts.get("vision")))
        main = _main_file(files)
        if "mmproj" in main.path.lower():
            raise install_mod.InstallError("escolha um arquivo de modelo, não só o mmproj")
        prev = library.hf_entry_for(cfg.models_dir, repo, [f.path for f in files])
        quant = library.guess_quant(main.path)
        base = re.sub(r"(?i)[-_]gguf$", "", repo.split("/")[-1]) + ("-" + quant if quant else "")
        ident = prev["id"] if prev else library.unique_id(cfg.models_dir, base)
        dest = Path(cfg.models_dir) / ident
        name = str(opts.get("name") or "").strip()
        display = name or "%s %s" % (re.sub(r"(?i)[-_]gguf$", "", repo.split("/")[-1]), quant)
        job.update(model={"id": ident, "name": display.strip(), "quant": quant, "context": None,
                          "repo": repo, "fit": None, "custom": True}, target=ident)
        job.add_log("modelo: %s · %s" % (repo, ", ".join(f.path for f in files)))
        profile = dest / "profile.json"
        do_tune = not opts.get("no_tune")
        tcmd = tune_command(types.SimpleNamespace(tune_args=[]), dest / main.path, 0, cfg, profile) if do_tune else []
        return {"repo": repo, "files": files, "dest": dest, "profile": profile, "tcmd": tcmd, "ident": ident,
                "manifest": lambda: library.write_hf_manifest(dest, ident, repo, files, name)}

    def _install(self, job: "Job") -> None:
        opts = job.options
        cfg = self._cfg_for(opts)
        spec = self._spec_hf(job, cfg) if job.kind == "hf" else self._spec_catalog(job, cfg)
        files, dest, profile, tcmd = spec["files"], spec["dest"], spec["profile"], spec["tcmd"]
        do_tune = bool(tcmd)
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

        spec["manifest"]()
        done_before = [0]
        meter = self._meter(job, total - left)

        def progress(remote, have, _total):
            idx = next(i for i, f in enumerate(files) if f.path == remote.path)
            rows[idx]["have"] = have
            rows[idx]["state"] = "pronto" if remote.size and have >= remote.size else "baixando"
            meter(done_before[0] + have, files=rows)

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
                install_mod.download_file(spec["repo"], remote, path, progress, job.cancel)
            except OSError as e:
                raise install_mod.InstallError("%s: %s" % (remote.path, e))
            rows[i]["have"] = remote.size
            rows[i]["state"] = "pronto"
            done_before[0] += remote.size
            job.update(bytes_done=done_before[0], files=rows)
            job.add_log("ok: %s" % remote.path)

        spec["manifest"]()  # again: a BYO manifest learns the native context from the file
        job.add_log("download completo em %s" % dest)
        if do_tune:
            self._tune(job, tcmd, profile)
        if opts.get("start"):
            self._start_after(job, spec["ident"])
            return
        job.update(stage="done", message="Instalado%s." % (" e ajustado" if do_tune else ""))

    def _start_after(self, job: "Job", ident: str) -> None:
        self._check_cancel(job)
        entry = self.find_installed(ident)
        job.update(stage="starting", message="Carregando o modelo na GPU com os flags ajustados…")
        if entry is None or not self.ensure_running(entry):
            self._check_cancel(job)
            st = self.runner.status()
            raise install_mod.InstallError(st["error"] or "llama-server não iniciou")
        job.add_log("rodando: " + " ".join(self.runner.command))
        job.update(stage="done", message="Pronto. O modelo está rodando.")

    def _tune_entry(self, job: "Job", entry: dict, cfg: Config) -> None:
        """Measure flags for an installed model (catalog or your own) into its profile."""
        if not entry.get("complete") or not entry.get("model_path"):
            raise install_mod.InstallError("o download deste modelo está incompleto")
        cat = None if entry.get("custom") else next(
            (m for m in self.models() if m.id == entry.get("catalog_id")), None)
        context = 0
        if cat is not None:
            preset = presets_mod.get(cfg.preset)
            context = min(preset.context, cat.native_ctx) if preset.context else (cat.practical_ctx or cat.native_ctx)
        model_obj = cat if cat is not None else types.SimpleNamespace(tune_args=[])
        dest = Path(entry["dir"])
        tmp = dest / "profile.new.json"
        tcmd = tune_command(model_obj, Path(entry["model_path"]), context, cfg, tmp)
        job.update(tune_command=tcmd)
        try:
            self._tune(job, tcmd, tmp)
            os.replace(tmp, dest / "profile.json")
        finally:
            if tmp.exists():
                tmp.unlink()
        job.add_log("perfil: %s" % (dest / "profile.json"))

    def _retune(self, job: "Job") -> None:
        opts = job.options
        cfg = self._cfg_for(opts)
        entry = self.find_installed(opts.get("model_id") or "")
        if entry is None:
            raise install_mod.InstallError("modelo não instalado")
        job.update(model={"id": entry["id"], "name": entry["name"], "quant": entry["quant"],
                          "context": entry.get("context"), "custom": entry.get("custom")},
                   target=entry["id"], dest=entry["dir"])
        self._tune_entry(job, entry, cfg)
        if opts.get("start"):
            self._start_after(job, entry["id"])
            return
        job.update(stage="done", message="Flags medidos. O perfil novo vale a partir da próxima carga.")

    def _copy_import(self, job: "Job") -> None:
        opts = job.options
        cfg = self._cfg_for(opts)
        first, files = library.resolve_source(str(opts.get("path") or ""))
        taken = library.owner_of(cfg.models_dir, first)
        if taken is not None:
            raise install_mod.InstallError("já está no flagtune como %s" % taken["id"])
        total = sum(p.stat().st_size for p in files)
        rows = [{"path": p.name, "size": p.stat().st_size, "have": 0, "state": "pendente"} for p in files]
        job.update(stage="copying", message="Copiando para a biblioteca (a origem fica como está)…",
                   model={"name": opts.get("name") or library.pretty_name(library.model_stem(first.name)),
                          "quant": library.guess_quant(first.name), "custom": True},
                   files=rows, file_count=len(files), bytes_total=total, dest=str(cfg.models_dir))
        meter = self._meter(job)

        def progress(done, _total, name):
            acc = 0
            for r in rows:
                r["have"] = max(0, min(r["size"], done - acc))
                r["state"] = "pronto" if r["have"] >= r["size"] else ("copiando" if r["have"] else "pendente")
                acc += r["size"]
            meter(done, file=name, files=rows)

        entry = library.copy_in(cfg.models_dir, str(first), str(opts.get("name") or ""), progress, job.cancel)
        job.update(target=entry["id"], dest=entry.get("dir", ""),
                   model={"id": entry["id"], "name": entry.get("name"), "quant": entry.get("quant"),
                          "custom": True})
        job.add_log("copiado para %s" % entry.get("dir"))
        if opts.get("tune"):
            self._tune_entry(job, self.find_installed(entry["id"]), cfg)
        if opts.get("start"):
            self._start_after(job, entry["id"])
            return
        job.update(stage="done", message="Na biblioteca%s." % (" e medido" if opts.get("tune") else ""))

    def _export(self, job: "Job") -> None:
        opts = job.options
        entry = self.find_installed(opts.get("model_id") or "")
        if entry is None:
            raise install_mod.InstallError("modelo não instalado")
        move = bool(opts.get("move")) and not entry.get("linked")
        if move and self.runner.status().get("model_id") == entry["id"]:
            self.runner.stop()
            job.add_log("modelo desligado para poder mover os arquivos")
        dest = Path(str(opts.get("dest") or "")).expanduser()
        job.update(stage="moving" if move else "copying",
                   message="%s para %s…" % ("Movendo" if move else "Copiando", dest / entry["id"]),
                   model={"id": entry["id"], "name": entry["name"], "quant": entry["quant"]},
                   bytes_total=entry.get("bytes_total") or 0, file_count=len(entry["paths"]),
                   dest=str(dest / entry["id"]))
        meter = self._meter(job)
        out = library.export_bundle(entry, dest, move=move, models_dir=self.cfg.models_dir,
                                    progress=lambda done, _t, name: meter(done, file=name),
                                    cancel=job.cancel)
        job.add_log("pronto: %s" % out)
        job.update(stage="done", dest=str(out), message=(
            "Movido para %s. Saiu da biblioteca; `flagtune import` traz de volta." if move
            else "Copiado para %s. Rode ./run.sh lá dentro.") % out)

    def _tune(self, job: "Job", cmd: List[str], profile: Path) -> None:
        self._check_cancel(job)
        st = self.runner.status()
        if st["state"] in ("running", "starting"):
            self.runner.stop()  # measuring next to a loaded model gives wrong numbers (or an OOM)
            job.add_log("desliguei %s para medir com a GPU livre" % (st.get("model_id") or "o modelo"))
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


def _main_file(files):
    """The model file to tune (never the vision projector, even if it sorts first)."""
    return next((f for f in files if "mmproj" not in f.path.lower()), files[0])


REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


def normalize_repo(text: str) -> str:
    """'org/name', a huggingface.co URL or 'hf:org/name' -> 'org/name'."""
    t = str(text or "").strip()
    t = re.sub(r"^(hf:|hf://|https?://(www\.)?huggingface\.co/)", "", t)
    t = t.split("?")[0].strip("/")
    parts = t.split("/")
    if len(parts) >= 2:
        t = "/".join(parts[:2])
    if not REPO_RE.match(t):
        raise install_mod.InstallError("repositório inválido: use dono/nome, por exemplo unsloth/Qwen3-8B-GGUF")
    return t


# --------------------------------------------------------------------------
# HTTP


EXPORT_FILES = {"run.sh": "text/x-shellscript", "Modelfile": "text/plain", "profile.json": "application/json",
                "llama-swap.yaml": "text/yaml"}


class UIHandler(serve_mod.GatewayHandler):
    server_version = "flagtune/0.2"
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

    def _send_bytes(self, body: bytes, ctype: str, status: int = 200, extra: Optional[dict] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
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

    def _authorized(self) -> bool:
        key = self.app.cfg.api_key
        if not key:
            return True
        auth = self.headers.get("Authorization") or ""
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else (self.headers.get("X-Api-Key") or "")
        return hmac.compare_digest(token.encode("utf-8"), key.encode("utf-8"))

    def _v1_error(self, status: int, message: str, kind: str = "unavailable") -> None:
        self._json({"error": {"message": message, "type": kind, "code": status}}, status)

    def _base_url(self) -> str:
        return "http://%s" % (self.headers.get("Host") or "127.0.0.1:%d" % self.server.server_address[1])

    def _hidden(self, path: str) -> bool:
        """--api-only serves the gateway and nothing else."""
        return self.app.cfg.api_only and not (path.startswith("/v1/") or path in ("/v1", "/health"))

    # --- GET

    def do_GET(self) -> None:
        url = urlparse(self.path)
        path, query = url.path, parse_qs(url.query)
        if self._hidden(path):
            self._json({"error": "not found"}, 404)
            return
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
        if path == "/health":
            st = self.app.runner.status()
            self._json({"ok": True, "backend": st["state"], "model": st["model_id"]})
            return
        if path.startswith("/v1/") or path == "/v1":
            self._gateway_get(path)
            return
        if path == "/api/state":
            if query.get("refresh") == ["1"]:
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
        if path == "/api/scan":
            self._json(self.app.scan(refresh=query.get("refresh") == ["1"]))
            return
        if path == "/api/hf":
            try:
                repo = normalize_repo((query.get("repo") or [""])[0])
                self._json(self.app.hf_choices(repo))
            except install_mod.InstallError as e:
                self._json({"error": str(e), "hint": explain(str(e))}, 400)
            return
        if path == "/api/connect":
            models = [{"id": m["id"], "name": m["name"]} for m in self.app.library() if m["complete"]]
            run = self.app.runner.status()
            models.sort(key=lambda m: m["id"] != run.get("model_id"))
            base = self._base_url()
            self._json({"base_url": base + "/v1", "models": models,
                        "key_required": bool(self.app.cfg.api_key), "autoload": self.app.cfg.autoload,
                        "snippets": library.connect_snippets(base, models, bool(self.app.cfg.api_key))})
            return
        m = re.fullmatch(r"/api/models/([\w.\-]+)/export(?:/(.+))?", path)
        if m:
            self._export_get(m.group(1), m.group(2))
            return
        m = re.fullmatch(r"/api/models/([\w.\-]+)\.tar", path)
        if m:
            self._export_tar(m.group(1))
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
        self._json({"error": "não encontrado"}, 404)

    def _gateway_get(self, path: str) -> None:
        if not self._authorized():
            self._v1_error(401, "missing or wrong API key (Authorization: Bearer <key>)", "invalid_request_error")
            return
        if path in ("/v1/models", "/v1/models/"):
            self._json({"object": "list", "data": self._model_cards()})
            return
        m = re.fullmatch(r"/v1/models/(.+)", path)
        if m:
            card = next((c for c in self._model_cards() if c["id"] == m.group(1)), None)
            if card is None:
                self._v1_error(404, "model %s is not installed" % m.group(1), "invalid_request_error")
            else:
                self._json(card)
            return
        if not self.app.runner.running:
            self._v1_error(503, "no model is running; start one in the flagtune UI or send a request "
                                "naming an installed model")
            return
        self._proxy("GET", path)

    def _model_cards(self) -> List[dict]:
        st = self.app.runner.status()
        cards = []
        for m in installed_models(self.app.cfg.models_dir):
            if not m["complete"]:
                continue
            loaded = st["state"] == "running" and st["model_id"] == m["id"]
            cards.append({
                "id": m["id"], "object": "model", "created": int(m.get("mtime") or 0), "owned_by": "flagtune",
                "name": m["name"], "quant": m["quant"], "context": m["context"], "tuned": m["tuned"],
                "decode_tok_s": m["decode_tok_s"], "loaded": loaded,
                "status": "loaded" if loaded else ("loading" if st["model_id"] == m["id"] and
                                                   st["state"] == "starting" else "available"),
            })
        cards.sort(key=lambda c: (not c["loaded"], c["id"]))
        return cards

    def _export_get(self, ident: str, name: Optional[str]) -> None:
        entry = self.app.find_installed(ident)
        if entry is None or not entry.get("model_path"):
            self._json({"error": "modelo não instalado"}, 404)
            return
        server = self.app.llama().get("server") or "llama-server"
        if not name:
            self._json(library.export_info(entry, server))
            return
        if name not in EXPORT_FILES:
            self._json({"error": "não encontrado"}, 404)
            return
        if name == "run.sh":
            text = library.run_script(entry)
        elif name == "Modelfile":
            text = library.modelfile(entry)
        elif name == "llama-swap.yaml":
            text = library.llama_swap(entry, server)
        else:
            if not entry.get("profile_path"):
                self._json({"error": "este modelo ainda não foi medido"}, 404)
                return
            text = Path(entry["profile_path"]).read_text(encoding="utf-8")
        filename = "%s-%s" % (entry["id"], name) if name != "Modelfile" else "Modelfile"
        self._send_bytes(text.encode("utf-8"), EXPORT_FILES[name] + "; charset=utf-8",
                         extra={"Content-Disposition": 'attachment; filename="%s"' % filename})

    def _export_tar(self, ident: str) -> None:
        entry = self.app.find_installed(ident)
        if entry is None or not entry.get("complete"):
            self._json({"error": "modelo não instalado ou incompleto"}, 404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-tar")
        self.send_header("Content-Disposition", 'attachment; filename="%s.tar"' % entry["id"])
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            library.stream_tar(entry, self.wfile)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # --- POST

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if self._hidden(path):
            self._json({"error": "not found"}, 404)
            return
        if path.startswith("/v1/"):
            if not self._authorized():
                self._v1_error(401, "missing or wrong API key (Authorization: Bearer <key>)",
                               "invalid_request_error")
                return
            self._gateway_post(path)
            return
        if not self._same_origin():
            self._json({"error": "origem não permitida"}, 403)
            return
        if path == "/api/chat/completions":  # the page's own chat: same origin, no API key needed
            self._gateway_post("/v1/chat/completions")
            return
        try:
            body = self._body()
        except ValueError as e:
            self._json({"error": "JSON inválido: %s" % e}, 400)
            return
        if path == "/api/install":
            self._post_install(body)
            return
        if path == "/api/import/hf":
            opts = {k: body.get(k) for k in ("repo", "files", "quant", "name", "vision", "no_tune",
                                             "start", "preset", "dry_run")}
            try:
                opts["repo"] = normalize_repo(opts.get("repo") or "")
            except install_mod.InstallError as e:
                self._json({"error": str(e)}, 400)
                return
            if opts.get("preset") and opts["preset"] not in presets_mod.PRESETS:
                self._json({"error": "preset desconhecido: %s" % opts["preset"]}, 400)
                return
            self._job_reply(lambda: self.app.start_install(opts))
            return
        if path == "/api/import/local":
            self._post_import_local(body)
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
        m = re.fullmatch(r"/api/models/([\w.\-]+)/(uninstall|start|tune|export)", path)
        if m:
            ident, action = m.group(1), m.group(2)
            if action == "uninstall":
                try:
                    result = self.app.uninstall_model(ident)
                except LookupError as e:
                    self._json({"error": str(e)}, 404)
                except RuntimeError as e:
                    self._json({"error": str(e)}, 409)
                except OSError as e:
                    self._json({"error": "não consegui apagar: %s" % e}, 500)
                else:
                    self._json(result)
                return
            entry = self.app.find_installed(ident)
            if entry is None:
                self._json({"error": "modelo não instalado"}, 404)
                return
            if action == "start":
                self._post_start(entry, body)
            elif action == "tune":
                preset = body.get("preset") or self.app.cfg.preset
                if preset not in presets_mod.PRESETS:
                    self._json({"error": "preset desconhecido: %s" % preset}, 400)
                    return
                if not entry.get("complete"):
                    self._json({"error": "o download deste modelo está incompleto"}, 409)
                    return
                self._job_reply(lambda: self.app.start_tune(entry, {"preset": preset,
                                                                    "start": bool(body.get("start"))}))
            else:
                dest = str(body.get("dest") or "").strip()
                if not dest or not Path(dest).expanduser().is_absolute():
                    self._json({"error": "informe uma pasta de destino absoluta, por exemplo ~/modelos"}, 400)
                    return
                if not entry.get("complete"):
                    self._json({"error": "o download deste modelo está incompleto"}, 409)
                    return
                self._job_reply(lambda: self.app.start_export(entry, {"dest": dest, "move": bool(body.get("move"))}))
            return
        if path == "/api/stop":
            self.app.runner.stop()
            self._json({"ok": True, "running": self.app.runner.status()})
            return
        self._json({"error": "não encontrado"}, 404)

    def _job_reply(self, start) -> None:
        try:
            job = start()
        except Busy as e:
            self._json({"error": "já existe uma tarefa em andamento", "job_id": str(e)}, 409)
            return
        self._json({"job_id": job.id, "events": "/api/jobs/%s/events" % job.id}, 202)

    def _post_install(self, body: dict) -> None:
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
        self._job_reply(lambda: self.app.start_install(opts))

    def _post_import_local(self, body: dict) -> None:
        path = str(body.get("path") or "").strip()
        if not path:
            self._json({"error": "informe o caminho de um .gguf ou de uma pasta"}, 400)
            return
        mode = body.get("mode") or "link"
        name = str(body.get("name") or "")
        if mode == "copy":
            opts = {"path": path, "name": name, "tune": bool(body.get("tune")), "start": bool(body.get("start")),
                    "preset": body.get("preset") or None}
            self._job_reply(lambda: self.app.start_copy_import(opts))
            return
        if mode != "link":
            self._json({"error": "modo desconhecido: %s" % mode}, 400)
            return
        try:
            entry = library.register_local(self.app.cfg.models_dir, path, name)
        except library.LibraryError as e:
            self._json({"error": str(e)}, 409 if "already" in str(e) else 400)
            return
        self.app._scan = (0.0, None)
        self._json({"ok": True, "model": self.app._graded(entry)}, 201)

    def _post_start(self, entry: dict, body: dict) -> None:
        graded = self.app._graded(entry)
        if graded.get("grade") == "no" and not body.get("force"):
            self._json({"error": "este modelo não cabe nesta máquina; envie force para tentar",
                        "grade": "no"}, 409)
            return
        busy = self.app.gpu_job()
        if busy is not None and busy.data["stage"] == "tuning":
            self._json({"error": "há uma medição de flags usando a GPU; espere terminar", "job_id": busy.id}, 409)
            return
        threading.Thread(target=self.app.ensure_running, args=(entry,), daemon=True).start()
        for _ in range(40):  # let the state flip before answering
            if self.app.runner.status()["model_id"] == entry["id"]:
                break
            time.sleep(0.01)
        self._json({"ok": True, "running": self.app.runner.status()}, 202)

    def _gateway_post(self, path: str) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length else b""
        payload = None
        if raw:
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = None
        name = payload.get("model") if isinstance(payload, dict) else None
        entry, err = self.app.route_model(name)
        if err:
            self._v1_error(*err)
            return
        if isinstance(payload, dict) and not name:
            payload["model"] = entry["id"]
            raw = json.dumps(payload).encode("utf-8")
        self._proxy("POST", path, raw)

    def _static(self, rel: str) -> None:
        """Serve the bundled UI kit (css/js/fonts) and nothing else."""
        target = (LIVELY_DIR / rel).resolve()
        ctype = STATIC_TYPES.get(target.suffix)
        if ctype is None or LIVELY_DIR.resolve() not in target.parents or not target.is_file():
            self._json({"error": "não encontrado"}, 404)
            return
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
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


def bind_address(host: str) -> str:
    if host != "tailscale":
        return host
    try:
        return subprocess.check_output(["tailscale", "ip", "-4"], text=True).strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError) as e:
        raise serve_mod.ServeError("cannot read the Tailscale IP: %s" % e)


def harness_hint(base: str, models: List[str], key_required: bool) -> str:
    model = models[0] if models else "MODEL_ID"
    lines = [
        "harness:  export OPENAI_BASE_URL=%s/v1" % base,
        "          export OPENAI_API_KEY=%s" % ("$FLAGTUNE_API_KEY" if key_required else "flagtune"),
        "          export OPENAI_MODEL=%s" % model,
        "          (more: flagtune connect --format opencode|python|curl|aider)",
    ]
    return "\n".join(lines)


def run(cfg: Config, host: str, port: int, preload: Optional[dict] = None) -> int:
    bind = bind_address(host)
    try:
        httpd, app = make_server(cfg, bind, port)
    except OSError as e:
        raise serve_mod.ServeError("cannot bind %s:%d: %s (is another flagtune running? pass --port)" % (
            bind, port, e))
    base = "http://%s:%d" % (bind, httpd.server_address[1])
    if not cfg.api_only:
        print("web:      %s/" % base, flush=True)
    print("api:      %s/v1  (OpenAI-compatible%s)" % (
        base, "; models load on demand" if cfg.autoload else ""), flush=True)
    print("key:      %s" % ("required (Authorization: Bearer ...)" if cfg.api_key else "none; any string works"),
          flush=True)
    print("models:   %s" % cfg.models_dir, flush=True)
    llama = app.llama()
    print("llama.cpp: %s" % (llama["server"] or "not found (pass --llama-bin or set LLAMA_BIN)"), flush=True)
    ids = [m["id"] for m in installed_models(cfg.models_dir) if m["complete"]]
    if preload:
        ids = [preload["id"]] + [i for i in ids if i != preload["id"]]
    print(harness_hint(base, ids, bool(cfg.api_key)), flush=True)
    if preload:
        def load() -> None:
            print("loading:  %s …" % preload["id"], flush=True)
            if app.ensure_running(preload):
                print("ready:    %s on %s/v1" % (preload["id"], base), flush=True)
            else:
                st = app.runner.status()
                print("failed:   %s\n%s\n%s" % (st["error"], st["hint"], st["log_tail"]), flush=True)
        threading.Thread(target=load, daemon=True).start()

    # A supervisor stops this process with SIGTERM, not Ctrl-C; without this
    # handler the finally block never runs and llama-server keeps the VRAM.
    def _sigterm(signum, frame):
        raise KeyboardInterrupt

    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGTERM, _sigterm)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
        httpd.server_close()
        app.runner.stop()
        for job in list(app.jobs.values()):
            if not job.terminal:
                app.cancel_job(job)
    return 0
