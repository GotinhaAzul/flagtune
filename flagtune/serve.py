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
DEFAULT_PORT = 8080
DEFAULT_BACKEND_PORT = 8081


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
    server_version = "flagtune-gateway/0.1"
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

    def _proxy(self, method: str, path: str) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        body = self.rfile.read(length) if length else b""
        headers = {}
        for key in ("Content-Type", "Accept", "Authorization"):
            if self.headers.get(key):
                headers[key] = self.headers[key]
        stream = False
        if body and "json" in (headers.get("Content-Type") or ""):
            try:
                payload = json.loads(body)
                if isinstance(payload, dict):
                    if path.endswith("/chat/completions"):
                        payload.setdefault("model", self.model_id)
                        stream = bool(payload.get("stream"))
                        body = json.dumps(payload).encode("utf-8")
            except ValueError:
                pass
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.backend_port, timeout=600)
            conn.request(method, path, body=body or None, headers=headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as e:
            self._json({"error": "backend unavailable: %s" % e}, 502)
            return

        try:
            if stream:
                self.send_response(resp.status)
                for key, value in resp.getheaders():
                    if key.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    self.send_header(key, value)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    chunk = resp.read(1024)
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
) -> int:
    if model:
        try:
            model_path = Path(resolve_model_path(model))
        except WeightsError as e:
            raise ServeError(str(e))
        profile, used_profile = load_profile(profile_path, model_path)
    else:
        model_path, profile, used_profile = discover_model()

    if not model_path.is_file():
        raise ServeError("model not found: %s" % model_path)

    bind_host = host
    if host == "tailscale":
        try:
            bind_host = subprocess.check_output(["tailscale", "ip", "-4"], text=True).strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError) as e:
            raise ServeError("cannot read the Tailscale IP: %s" % e)
    gateway_port = _free_port(bind_host, port)
    backend = _free_port("127.0.0.1", backend_port)
    command, server = build_command(profile, model_path, bin_dir, backend, context)
    model_id = model_path.stem
    if used_profile and profile:
        from_profile = _profile_model(profile)
        if from_profile:
            model_id = Path(from_profile).stem

    print("model:   %s" % model_path)
    print("backend: %s" % " ".join(command))
    print("chat:    http://%s:%d/" % (bind_host, gateway_port))
    if bind_host == "127.0.0.1":
        print("tailnet: add --host tailscale (or --host 0.0.0.0) to expose it")
    if used_profile:
        print("profile: %s" % used_profile)
    else:
        print("profile: none — using conservative flags; run `flagtune local` for a tuned profile")
    if dry_run:
        return 0

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / ("%s-%s.log" % (model_id, time.strftime("%Y%m%d-%H%M%S")))
    log = log_path.open("w", encoding="utf-8")
    print("log:     %s" % log_path)
    try:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    except OSError as e:
        raise ServeError("cannot start llama-server: %s" % e)

    if not wait_health(backend, startup_timeout, proc):
        code = proc.poll()
        log.flush()
        tail = ""
        try:
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:])
        except OSError:
            pass
        proc.terminate()
        raise ServeError(
            "llama-server did not become healthy (exit %s)\n%s" % (code, tail)
        )

    GatewayHandler.backend_port = backend
    GatewayHandler.model_id = model_id
    GatewayHandler.model_path = str(model_path)
    GatewayHandler.started = time.time()
    GatewayHandler.profile = profile
    httpd = ThreadingHTTPServer((bind_host, gateway_port), GatewayHandler)
    print("ready:   http://%s:%d/" % (bind_host, gateway_port), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
    return 0
