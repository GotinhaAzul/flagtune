"""Serve one tuned model: llama-server on the backend, chat + gateway in front.

`flagtune serve` reads the profile written by `tune`/`install`, starts
llama-server with those exact flags, waits for /health, then exposes a chat UI
and an OpenAI-compatible /v1 surface on the gateway port.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

from .engine import EngineError, find_binary
from .local import DEFAULT_WEIGHTS, WeightsError, resolve_model_path

STATE_DIR = Path(os.environ.get("FLAGTUNE_STATE", "~/.local/share/flagtune")).expanduser()
MODELS_DIR = STATE_DIR / "models"
LOG_DIR = STATE_DIR / "logs"
CHAT_FILE = Path(__file__).resolve().parent / "web" / "chat.html"
DEFAULT_PORT = 8090
DEFAULT_BACKEND_PORT = 18091


class ServeError(Exception):
    pass


def _profile_model(profile: dict) -> Optional[str]:
    model = profile.get("model")
    if isinstance(model, dict) and model.get("path"):
        return str(model["path"])
    command = profile.get("result", {}).get("command") or []
    try:
        return command[command.index("-m") + 1]
    except (ValueError, IndexError):
        return None


def _profile_context(profile: dict) -> Optional[int]:
    try:
        return int(profile["result"]["context"])
    except (KeyError, TypeError, ValueError):
        return None


def load_profile(path: Optional[str], model: Optional[Path]) -> Tuple[Optional[dict], Optional[Path]]:
    candidates = []
    if path:
        candidates.append(Path(path).expanduser())
    if model:
        candidates.append(model.parent / "profile.json")
    if candidates:
        for candidate in candidates:
            if candidate.is_file():
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                except (OSError, ValueError) as e:
                    raise ServeError("cannot read profile %s: %s" % (candidate, e))
                return data, candidate
    return None, None


def discover_model() -> Tuple[Path, Optional[dict], Optional[Path]]:
    """Newest installed profile, else one model in the weights inbox."""
    profiles = sorted(MODELS_DIR.glob("*/profile.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for profile_path in profiles:
        try:
            data = json.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        model = _profile_model(data)
        if model and Path(model).is_file():
            return Path(model), data, profile_path
    for root in (MODELS_DIR, DEFAULT_WEIGHTS):
        try:
            model = resolve_model_path(root)
            return Path(model), None, None
        except WeightsError:
            continue
    raise ServeError("no model found; run `flagtune install` or put one in %s" % DEFAULT_WEIGHTS)


def _strip_server_flags(command: List[str]) -> List[str]:
    out = []
    skip = False
    for arg in command:
        if skip:
            skip = False
            continue
        if arg in ("--host", "--port"):
            skip = True
            continue
        if arg in ("-h", "-p"):
            skip = True
            continue
        out.append(arg)
    return out


def build_command(
    profile: Optional[dict],
    model: Path,
    bin_dir: Optional[str],
    backend_port: int,
    context: Optional[int] = None,
) -> Tuple[List[str], str]:
    server = find_binary(bin_dir, "llama-server")
    command = []
    if profile:
        command = list(profile.get("result", {}).get("command") or [])
    if not command:
        ctx = context or _profile_context(profile or {}) or 32768
        command = [
            "llama-server", "-m", str(model), "-c", str(ctx),
            "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        ]
    command = [server] + _strip_server_flags(
        command[1:] if command and command[0].endswith("llama-server") else command
    )
    # If a different model was requested, replace the profile's -m argument.
    try:
        idx = command.index("-m")
        command[idx + 1] = str(model)
    except ValueError:
        command += ["-m", str(model)]
    command += ["--host", "127.0.0.1", "--port", str(backend_port)]
    return command, server


def _free_port(host: str, start: int) -> int:
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise ServeError("no free port near %d" % start)


def wait_health(port: int, timeout: int, process: subprocess.Popen) -> bool:
    deadline = time.monotonic() + timeout
    url = "http://127.0.0.1:%d/health" % port
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status < 500:
                    return True
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(1)
    return False


class GatewayHandler(BaseHTTPRequestHandler):
    server_version = "flagtune-gateway/0.2"
    backend_port = DEFAULT_BACKEND_PORT
    model_id = "local-model"
    model_path = ""
    started = time.time()
    profile: Optional[dict] = None

    def log_message(self, fmt, *args) -> None:
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    def _json(self, data: dict, status: int = 200) -> None:
        body = (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _backend_ok(self) -> bool:
        try:
            with urllib.request.urlopen(
                "http://127.0.0.1:%d/health" % self.backend_port, timeout=2
            ) as r:
                return r.status < 500
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            return False

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/chat"):
            self.path = "/chat.html"
            self._serve_chat()
            return
        if path == "/api/status":
            self._json({
                "ok": self._backend_ok(),
                "model": self.model_id,
                "model_path": self.model_path,
                "backend_port": self.backend_port,
                "uptime_s": int(time.time() - self.started),
                "context": _profile_context(self.profile or {}),
            })
            return
        if path == "/health":
            ok = self._backend_ok()
            self._json({"ok": ok, "backend": "llama-server"}, 200 if ok else 503)
            return
        if path == "/v1/models":
            self._json({
                "object": "list",
                "data": [{"id": self.model_id, "object": "model", "owned_by": "flagtune"}],
            })
            return
        if path.startswith("/v1/"):
            self._proxy("GET", path)
            return
        self._json({"error": "not found"}, 404)

    def _serve_chat(self) -> None:
        try:
            body = CHAT_FILE.read_bytes()
        except OSError as e:
            self._json({"error": "chat.html missing: %s" % e}, 500)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path.startswith("/v1/"):
            self._proxy("POST", path)
            return
        self._json({"error": "not found"}, 404)

    def _proxy(self, method: str, path: str, body: Optional[bytes] = None) -> None:
        if body is None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            body = self.rfile.read(length) if length else b""
            if body and "json" in (self.headers.get("Content-Type") or "") and path.endswith("/chat/completions"):
                try:
                    payload = json.loads(body)
                    if isinstance(payload, dict) and "model" not in payload:
                        payload["model"] = self.model_id
                        body = json.dumps(payload).encode("utf-8")
                except ValueError:
                    pass
        headers = {}
        for key in ("Content-Type", "Accept", "Authorization"):
            if self.headers.get(key):
                headers[key] = self.headers[key]
        if body and "Content-Type" not in headers:
            headers["Content-Type"] = "application/json"
        stream = False
        if body:
            try:
                payload = json.loads(body)
                stream = isinstance(payload, dict) and bool(payload.get("stream"))
            except ValueError:
                pass
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.backend_port, timeout=600)
            conn.request(method, path, body=body or None, headers=headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as e:
            self._json({"error": {"message": "backend unavailable: %s" % e, "type": "unavailable"}}, 502)
            return

        try:
            if stream or "text/event-stream" in (resp.getheader("Content-Type") or ""):
                self.send_response(resp.status)
                for key, value in resp.getheaders():
                    if key.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    self.send_header(key, value)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            else:
                data = resp.read()
                self.send_response(resp.status)
                for key, value in resp.getheaders():
                    if key.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()


def dry_run_command(model: Optional[str], profile_path: Optional[str], bin_dir: Optional[str],
                    backend_port: int, context: Optional[int],
                    models_dir: Optional[Path] = None) -> Tuple[List[str], Path, Optional[Path]]:
    """The llama-server command `serve` would start, without registering or starting anything."""
    entry = None
    if models_dir is not None:
        from . import library
        if model:
            entry = library.find(models_dir, model)
        else:
            entries = [m for m in library.installed_models(models_dir) if m["complete"]]
            entries.sort(key=lambda m: (bool(m["tuned"]), m.get("mtime") or 0), reverse=True)
            entry = entries[0] if entries else None
    if entry is not None:
        model_path = Path(entry["model_path"])
        profile, used = load_profile(profile_path or entry.get("profile_path"), model_path)
        command, _server = build_command(profile, model_path, bin_dir, backend_port, context)
        if entry.get("mmproj"):
            command += ["--mmproj", entry["mmproj"]]
        command += ["--alias", entry["id"]]
        return command, model_path, used
    if model:
        try:
            model_path = Path(resolve_model_path(model))
        except WeightsError as e:
            raise ServeError(str(e))
        profile, used = load_profile(profile_path, model_path)
    else:
        model_path, profile, used = discover_model()
    command, _server = build_command(profile, model_path, bin_dir, backend_port, context)
    return command, model_path, used


def pick_entry(models_dir: Path, model: Optional[str], profile_path: Optional[str]) -> Optional[dict]:
    """The library entry `serve` preloads: an id, a path (linked in on first use) or the newest."""
    from . import library

    if model:
        by_id = library.find(models_dir, model)
        if by_id is not None:
            return by_id
        try:
            first = Path(resolve_model_path(model)).resolve()
        except WeightsError as e:
            raise ServeError(str(e))
        owner = library.owner_of(models_dir, first)
        if owner is not None:
            return owner
        profile = profile_path or (str(first.parent / "profile.json") if (first.parent / "profile.json").is_file() else None)
        try:
            entry = library.register_local(models_dir, str(first), profile=profile)
        except library.LibraryError as e:
            raise ServeError(str(e))
        print("linked:   %s -> %s (the file stays where it is)" % (entry["id"], first), flush=True)
        return entry
    entries = [m for m in library.installed_models(models_dir) if m["complete"]]
    if entries:
        entries.sort(key=lambda m: (bool(m["tuned"]), m.get("mtime") or 0), reverse=True)
        return entries[0]
    try:
        first = Path(resolve_model_path(DEFAULT_WEIGHTS))
    except WeightsError:
        return None
    try:
        return library.register_local(models_dir, str(first))
    except library.LibraryError:
        return None


def run(
    model: Optional[str],
    profile_path: Optional[str],
    bin_dir: Optional[str],
    host: str,
    port: int,
    backend_port: int,
    context: Optional[int],
    startup_timeout: int,
    dry_run: bool,
    api_key: str = "",
    api_only: bool = False,
    models_dir: Optional[Path] = None,
    autoload: bool = True,
) -> int:
    """One command for a harness: preload a model and serve /v1 (plus the web UI)."""
    from . import install as install_mod
    from . import ui as ui_mod

    root = Path(models_dir).expanduser() if models_dir else install_mod.DEFAULT_DIR
    if dry_run:
        command, model_path, used = dry_run_command(model, profile_path, bin_dir, backend_port, context, root)
        print("model:    %s" % model_path)
        print("profile:  %s" % (used or "none (conservative flags; `flagtune tune` makes one)"))
        print("backend:  %s" % " ".join(command))
        return 0

    entry = pick_entry(root, model, profile_path)
    if entry is not None and context and not entry.get("tuned"):
        entry = dict(entry, context=context)
    cfg = ui_mod.Config(llama_bin=bin_dir, models_dir=root, backend_port=backend_port,
                        startup_timeout=startup_timeout, api_key=api_key, api_only=api_only,
                        autoload=autoload)
    if entry is None:
        print("no model yet: open the web UI to install one, or `flagtune import FILE.gguf`", flush=True)
    else:
        print("model:    %s%s" % (entry["id"], "" if entry.get("tuned") else
                                  " (not tuned: conservative flags; `flagtune tune %s` measures it)" % entry["id"]),
              flush=True)
    return ui_mod.run(cfg, host, port, preload=entry)
