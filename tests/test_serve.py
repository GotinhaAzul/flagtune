from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from flagtune import serve


def test_build_command_replaces_binary_model_and_server_flags(tmp_path):
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\n")
    server.chmod(0o755)
    profile = {
        "result": {
            "command": ["llama-server", "-m", "/old.gguf", "-c", "4096", "-ngl", "42"],
        }
    }
    cmd, found = serve.build_command(profile, Path("/new.gguf"), str(tmp_path), 9999)
    assert found == str(server)
    assert cmd[0] == str(server)
    assert cmd[cmd.index("-m") + 1] == "/new.gguf"
    assert cmd[cmd.index("--port") + 1] == "9999"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd.count("-m") == 1


class FakeBackend(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
            return
        body = json.dumps({"data": [{"id": "fake-model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        payload = json.loads(raw or b"{}")
        if self.path.endswith("/chat/completions") and payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for token in ("olá", " mundo"):
                chunk = {"choices": [{"delta": {"content": token}}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            return
        body = json.dumps({
            "choices": [{"message": {"role": "assistant", "content": "ok:" + payload.get("model", "")}}],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server.server_address[1]


def test_gateway_serves_chat_models_and_streaming_proxy():
    backend = ThreadingHTTPServer(("127.0.0.1", 0), FakeBackend)
    backend_port = start(backend)

    serve.GatewayHandler.backend_port = backend_port
    serve.GatewayHandler.model_id = "fake-model"
    serve.GatewayHandler.model_path = "/fake.gguf"
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), serve.GatewayHandler)
    gateway_port = start(gateway)
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/" % gateway_port) as r:
            html = r.read().decode()
        assert "flagtune chat" in html

        with urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % gateway_port) as r:
            models = json.load(r)
        assert models["data"][0]["id"] == "fake-model"

        req = urllib.request.Request(
            "http://127.0.0.1:%d/v1/chat/completions" % gateway_port,
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            answer = json.load(r)
        assert answer["choices"][0]["message"]["content"] == "ok:fake-model"

        req = urllib.request.Request(
            "http://127.0.0.1:%d/v1/chat/completions" % gateway_port,
            data=json.dumps({"stream": True, "messages": []}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            sse = r.read().decode()
        assert '"content"' in sse and "mundo" in sse and "[DONE]" in sse
    finally:
        gateway.shutdown()
        backend.shutdown()


def test_serve_reaps_the_backend_on_sigterm(tmp_path):
    """A supervisor stops serve with SIGTERM; llama-server must not survive it."""
    import os
    import signal
    import subprocess
    import sys
    import time

    models = tmp_path / "models"
    model_dir = models / "m1"
    model_dir.mkdir(parents=True)
    weights = model_dir / "m1.gguf"
    weights.write_bytes(b"GGUF" + b"\0" * 256)
    (model_dir / "model.json").write_text(json.dumps({
        "model": "m1", "name": "M1", "quant": "Q4_K_M", "context": 2048,
        "files": [{"path": weights.name, "size": weights.stat().st_size}],
    }))
    (model_dir / "profile.json").write_text(json.dumps({
        "model": {"path": str(weights)},
        "result": {"context": 2048, "command": ["llama-server", "-m", str(weights), "-c", "2048"]},
    }))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pidfile = tmp_path / "child.pid"
    server = bin_dir / "llama-server"
    server.write_text("#!/bin/sh\necho $$ > '%s'\nexec sleep 60\n" % pidfile)
    server.chmod(0o755)

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root))
    proc = subprocess.Popen(
        [sys.executable, "-m", "flagtune", "serve", "m1", "--api-only", "--port", "0",
         "--dir", str(models), "--llama-bin", str(bin_dir)],
        cwd=str(root), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    child = None
    try:
        deadline = time.time() + 20
        while time.time() < deadline:
            if pidfile.is_file() and pidfile.read_text().strip():
                child = int(pidfile.read_text().strip())
                break
            time.sleep(0.05)
        assert child, "the fake backend never started"
        os.kill(child, 0)  # alive
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=20) == 0
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                os.kill(child, 0)
            except OSError:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("llama-server survived SIGTERM")
    finally:
        if proc.poll() is None:
            proc.kill()
        if child:
            try:
                os.kill(child, signal.SIGKILL)
            except OSError:
                pass
