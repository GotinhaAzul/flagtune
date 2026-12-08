#!/usr/bin/env python3
"""Run the shipped Flagtune HTTP/UI path with a native Totality and real GGUF.

Usage: python tests/totality_agent_smoke.py FLAGTUNE LLAMA_SERVER GGUF
Place the packaged flagtune-totality companion beside FLAGTUNE. Requires
no network after the binaries and model have been staged.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


HTTP = build_opener(ProxyHandler({}))


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(base, route, payload=None, status=200, headers=None):
    content = None if payload is None else json.dumps(payload).encode()
    req = Request(base + route, data=content, headers={
        "Content-Type": "application/json",
        "Origin": base,
        **(headers or {}),
    })
    try:
        response = HTTP.open(req, timeout=100)
    except HTTPError as exc:
        response = exc
    with response:
        raw = response.read()
        assert response.code == status, (route, response.code, raw[:500])
        return json.loads(raw)


def until(description, check, proc, seconds=90):
    deadline = time.monotonic() + seconds
    last = ""
    while time.monotonic() < deadline:
        assert proc.poll() is None, f"Flagtune exited while waiting for {description}"
        try:
            value = check()
            if value:
                return value
        except (URLError, OSError):
            pass
        except AssertionError as exc:
            last = str(exc)
        time.sleep(0.2)
    raise AssertionError(f"waited for {description}, timed out: {last}")


@contextlib.contextmanager
def start(binary, root, *args):
    logfile = root / "flagtune.log"
    with logfile.open("wb") as log:
        env = {
            key: value for key, value in os.environ.items()
            if not key.upper().startswith(("FLAGTUNE_", "TOT_", "LH_"))
            and not key.upper().endswith("_PROXY")
        }
        env.update(FLAGTUNE_STATE=str(root / "state"), FLAGTUNE_MODELS=str(root / "models"))
        app = subprocess.Popen([str(binary), *args], cwd=root, env=env, stdout=log, stderr=log)
        try:
            yield app
        except Exception:
            print(logfile.read_text(errors="replace")[-12000:])
            runner = root / "state" / "logs"
            if runner.exists():
                for item in sorted(runner.glob("*.log")):
                    print(item.name + ":", item.read_text(errors="replace")[-3000:])
            raise
        finally:
            if app.poll() is None:
                app.terminate()
                try:
                    app.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    app.kill()
                    app.wait(timeout=10)


def turn(base, sid, prompt):
    data = request(base, f"/api/agent/sessions/{sid}/turns", {"prompt": prompt}, status=202)
    path = f"/api/agent/sessions/{sid}/events?after={data['after']}"
    with HTTP.open(Request(base + path, headers={"Origin": base}), timeout=150) as raw:
        assert raw.headers.get_content_type() == "text/event-stream"
        text = []
        for raw_line in raw:
            if not raw_line.startswith(b"data: "):
                continue
            event = json.loads(raw_line[6:])
            if os.getenv("FLAGTUNE_SMOKE_TRACE"):
                print("SSE", event, flush=True)
            if event["type"] == "text":
                text.append(event["text"])
            elif event["type"] == "done":
                assert event["status"] == "Done", (event, "".join(text))
                return "".join(text)
            elif event["type"] == "error" and not event.get("recoverable", False):
                raise AssertionError(event)
    raise AssertionError("agent SSE closed without a done event")


def run(binary, llama, model):
    with tempfile.TemporaryDirectory(prefix="flagtune-agent-smoke-") as path:
        root = Path(path)
        local, backend = port(), port()
        while local == backend:
            backend = port()
        work = root / "workspace with spaces"
        base = f"http://127.0.0.1:{local}"
        key = "local-smoke-key"
        with start(binary, root, "serve", str(model), "--llama-bin", str(llama.parent),
                   "--port", str(local), "--backend-port", str(backend),
                   "--context", "8192", "--startup-timeout", "60", "--api-key", key) as app:
            try:
                health = until("local model readiness", lambda: (
                    d if (d := request(base, "/api/status"))["state"] == "running" else None
                ), app)
                actual = health["model"]
                st = request(base, "/api/agent")
                assert st["engine"] == "totality" and st["available"], st
                request(base, "/v1/models", status=401)
                request(base, "/v1/models", headers={"Authorization": f"Bearer {key}"})
                request(base, "/api/settings", {"agent_dir": str(work)})
                session = request(base, "/api/agent/sessions", {"model": actual}, status=201)
                sid = session["id"]
                answer = turn(base, sid, "In a short sentence, what is the capital of France? Do not use tools.")
                assert "paris" in answer.lower(), repr(answer)
                assert all(x not in session for x in ("token", "token_file", "listen")), session
                print(f"Totality via Flagtune {actual}: {answer.strip()}")
                request(base, f"/api/agent/sessions/{sid}/cancel", {})
            finally:
                # Let Flagtune own shutdown for the children even on Windows.
                with contextlib.suppress(OSError, URLError, AssertionError):
                    request(base, "/api/agent/stop", {})
                    request(base, "/api/stop", {})

        lan = port()
        base = f"http://127.0.0.1:{lan}"
        with start(binary, root, "ui", "--host", "0.0.0.0", "--port", str(lan)) as app:
            until("LAN-mode HTTP listener", lambda: request(base, "/api/status"), app)
            request(base, "/api/agent", status=404)
            request(base, "/api/agent/sessions", {}, status=404)
            assert not (root / "lan-folder").exists()
            request(base, "/api/settings", {"agent_dir": str(root / "lan-folder")}, status=403)
            assert not (root / "lan-folder").exists()
            print("LAN-facing mode refused agent creation and workspace changes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("flagtune", "llama_server", "model"):
        parser.add_argument(name, type=lambda p: Path(p).resolve(strict=True))
    options = parser.parse_args()
    run(options.flagtune, options.llama_server, options.model)
