"""`flagtune ui`: state, install jobs over SSE, cancel/resume, run + /v1 proxy.

Everything runs against fakes: a local fake Hugging Face hub, a fake
llama-bench/llama-server, and a fake tune command. No model is downloaded and
nothing touches the GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from flagtune import cli, install, serve, ui
from flagtune.hardware import Hardware

VRAM = 16311
RAM = 31000


# --------------------------------------------------------------------------
# fakes


class Hub:
    """A tiny fake of the HF tree + resolve endpoints, with Range support."""

    def __init__(self):
        self.files = {}  # path -> bytes
        self.tree_status = 200
        self.delay = 0.0
        self.block = 4096
        self.requests = []  # (path, range header)
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/api/models/"):
                    if hub.tree_status != 200:
                        self.send_error(hub.tree_status)
                        return
                    rows = [{"type": "file", "path": p, "size": len(b),
                             "lfs": {"oid": hashlib.sha256(b).hexdigest()}}
                            for p, b in hub.files.items()]
                    rows.append({"type": "file", "path": "README.md", "size": 3})
                    body = json.dumps(rows).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                path = self.path.split("/resolve/main/", 1)[-1]
                rng = self.headers.get("Range")
                hub.requests.append((path, rng))
                data = hub.files.get(path)
                if data is None:
                    self.send_error(404)
                    return
                start = 0
                if rng:
                    start = int(rng.split("=")[1].split("-")[0])
                    self.send_response(206)
                    self.send_header("Content-Range", "bytes %d-%d/%d" % (start, len(data) - 1, len(data)))
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(data) - start))
                self.end_headers()
                try:
                    for i in range(start, len(data), hub.block):
                        self.wfile.write(data[i:i + hub.block])
                        self.wfile.flush()
                        if hub.delay:
                            time.sleep(hub.delay)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = "http://127.0.0.1:%d" % self.httpd.server_address[1]

    def downloads(self):
        return [r for r in self.requests]


FAKE_SERVER = r'''#!%(py)s
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv
port = int(args[args.index("--port") + 1])
model = args[args.index("-m") + 1]

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok"})
        else:
            self._json({"data": [{"id": model}]})
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(n) or b"{}")
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ("olá", " do", " fake"):
                chunk = {"model": payload.get("model"), "choices": [{"delta": {"content": tok}}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self._json({"choices": [{"message": {"content": "ok:" + str(payload.get("model"))}}]})

print("fake llama-server on", port, flush=True)
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def _exe(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(0o755)
    return path


@pytest.fixture
def llama_bin(tmp_path):
    d = tmp_path / "llama-bin"
    d.mkdir()
    _exe(d / "llama-bench", "#!/bin/sh\necho fake bench\n")
    _exe(d / "llama-server", FAKE_SERVER % {"py": sys.executable})
    return d


@pytest.fixture
def hub(monkeypatch):
    h = Hub()
    monkeypatch.setattr(install, "API", h.base + "/api/models/%s/tree/main?recursive=true")
    monkeypatch.setattr(install, "RESOLVE", h.base + "/%s/resolve/main/%s")
    monkeypatch.setattr(install, "CHUNK", 4096)
    yield h
    h.httpd.shutdown()


@pytest.fixture(autouse=True)
def fake_hw(monkeypatch, tmp_path):
    hw = Hardware(gpu_name="Fake RTX", vram_total_mib=VRAM, vram_free_mib=VRAM - 500,
                  cpu_physical=6, cpu_logical=12, ram_total_mib=RAM, ram_available_mib=RAM - 4000,
                  backend="cuda", gpu_vendor="nvidia", gpu_count=1, backends=["cuda"])
    monkeypatch.setattr(ui, "detect", lambda *a, **k: hw)
    monkeypatch.delenv("LLAMA_BIN", raising=False)
    monkeypatch.setenv("FLAGTUNE_UI_QUIET", "1")
    monkeypatch.setattr(serve, "LOG_DIR", tmp_path / "logs")
    return hw


@pytest.fixture
def app_server(tmp_path, llama_bin):
    servers = []

    def make(**kw):
        cfg = ui.Config(llama_bin=str(kw.pop("llama_bin", llama_bin)), vram_mib=VRAM, ram_mib=RAM,
                        models_dir=tmp_path / "models", startup_timeout=20, **kw)
        httpd, app = ui.make_server(cfg, "127.0.0.1", 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append((httpd, app))
        return "http://127.0.0.1:%d" % httpd.server_address[1], app

    yield make
    for httpd, app in servers:
        app.runner.stop()
        for job in list(app.jobs.values()):
            app.cancel_job(job)
        httpd.shutdown()
        httpd.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, json.load(r)


def post(url, body=None, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def events(base, job_id, until=None, timeout=30):
    """Read SSE snapshots until the job ends (or `until(snap)` is true)."""
    out = []
    with urllib.request.urlopen("%s/api/jobs/%s/events" % (base, job_id), timeout=timeout) as r:
        assert r.headers["Content-Type"].startswith("text/event-stream")
        event = None
        for raw in r:
            line = raw.decode().rstrip("\n")
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event == "progress":
                snap = json.loads(line[5:])
                out.append(snap)
                if until and until(snap):
                    return out
            elif line.startswith("data:") and event == "end":
                return out
    return out


def wait_for(fn, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = fn()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("condition not met in %.0fs" % timeout)


def seed_hub(hub, app, size=64 * 1024):
    """Publish fake shards named after the quant the ladder picks."""
    plan = app.plan()
    q = plan.quant
    a = os.urandom(size)
    b = os.urandom(size // 2)
    hub.files = {
        "%s/m-%s-00001-of-00002.gguf" % (q, q): a,
        "%s/m-%s-00002-of-00002.gguf" % (q, q): b,
        "mmproj-F16.gguf": b"x" * 10,
    }
    return plan


def fake_tune(monkeypatch, script="ok"):
    def factory(model, first, context, cfg, profile):
        if script == "ok":
            code = (
                "import json,sys; print('screen 1/2  ngl=99 ub=512 kv=q8_0 fa=on', flush=True);"
                "print('  -> tg 50.0  pp 900  (1.0s)', flush=True);"
                "print('screen 2/2  ngl=99 ub=1024 kv=q8_0 fa=on', flush=True);"
                "print('  -> tg 52.1  pp 950  (1.0s)  decode 52.1', flush=True);"
                "json.dump({'model': {'path': sys.argv[1]}, 'result': {'context': %d, 'decode_tok_s': 52.1,"
                "'command': ['llama-server', '-m', sys.argv[1], '-c', '%d', '-ngl', '99']}}, open(sys.argv[2], 'w'))"
                % (context, context)
            )
        elif script == "sleep":
            code = "import time; print('tuning forever', flush=True); time.sleep(120)"
        else:
            code = "import sys; print('ggml_cuda: out of memory', flush=True); sys.exit(1)"
        return [sys.executable, "-c", code, str(first), str(profile)]

    monkeypatch.setattr(ui, "tune_command", factory)


# --------------------------------------------------------------------------
# tests


def test_state_has_hardware_and_one_recommendation(app_server, tmp_path):
    base, _app = app_server(llama_bin=tmp_path / "nowhere")
    status, state = get(base + "/api/state")
    assert status == 200
    hw = state["hardware"]
    assert hw["gpu_name"] == "Fake RTX"
    assert hw["vram_total_mib"] == VRAM and hw["ram_total_mib"] == RAM
    assert hw["backend"] == "cuda"
    rec = state["recommendation"]
    for key in ("id", "name", "quant", "download_gb", "context", "native_ctx", "practical_ctx",
                "license", "fit", "fit_label", "repo"):
        assert rec.get(key) not in (None, ""), key
    assert rec["fit_label"] in ("full GPU", "offload", "CPU", "tight")
    # Same answer as `flagtune pick` for this budget.
    from flagtune import catalog
    fit, _kind, _rung = catalog.pick_tier(catalog.load(), VRAM, RAM, False)
    assert (rec["id"], rec["quant"]) == (fit.model.id, fit.quant)
    assert state["installed"] == []
    assert state["running"]["state"] == "idle"
    assert state["jobs"] == []
    assert state["llama"]["ok"] is False and "llama.cpp" in state["llama"]["hint"]

    with urllib.request.urlopen(base + "/") as r:
        html = r.read().decode()
    assert r.status == 200 and "Instalar e conversar" in html and 'lang="pt-BR"' in html
    assert "Como medir" in html and 'data-preset' in html and "Desinstalar" in html
    for external in ("http://", "https://", "@import", "//cdn"):
        assert external not in html  # no CDN, no external fonts
    _s, tiers = get(base + "/api/tiers")
    assert rec["name"] in tiers["text"] or rec["id"] in tiers["text"]


def test_dry_run_install_streams_resolving_and_planned_files(app_server, hub):
    base, app = app_server()
    plan = seed_hub(hub, app)
    status, started = post(base + "/api/install", {"dry_run": True})
    assert status == 202 and started["job_id"]
    snaps = events(base, started["job_id"])
    stages = [s["stage"] for s in snaps]
    assert "resolving" in stages and stages[-1] == "done"
    last = snaps[-1]
    assert last["dry_run"] is True
    assert [f["path"] for f in last["files"]] == sorted(p for p in hub.files if "mmproj" not in p)
    assert last["bytes_total"] == sum(len(b) for p, b in hub.files.items() if "mmproj" not in p)
    assert last["model"]["id"] == plan.model.id
    assert last["tune_command"] and "tune" in last["tune_command"]
    assert hub.requests == []  # nothing downloaded
    assert not (app.cfg.models_dir / plan.model.id).exists()


def test_selected_preset_reaches_the_tune_command(app_server, hub):
    base, app = app_server()
    seed_hub(hub, app)
    status, started = post(base + "/api/install", {"dry_run": True, "preset": "quality"})
    assert status == 202
    last = events(base, started["job_id"])[-1]
    cmd = last["tune_command"]
    assert cmd[cmd.index("--preset") + 1] == "quality"
    status, _body = post(base + "/api/install", {"dry_run": True, "preset": "turbo"})
    assert status == 400


def test_install_job_downloads_tunes_and_reuses_existing_files(app_server, hub, monkeypatch):
    fake_tune(monkeypatch)
    base, app = app_server()
    plan = seed_hub(hub, app)
    _s, started = post(base + "/api/install", {})
    snaps = events(base, started["job_id"])
    stages = [s["stage"] for s in snaps]
    assert stages[-1] == "done", snaps[-1]
    for stage in ("resolving", "downloading", "tuning"):
        assert stage in stages
    assert snaps[-1]["percent"] == 100.0
    assert any("decode 52.1" in line for line in snaps[-1]["log_tail"])
    dest = app.cfg.models_dir / plan.model.id
    for path, data in hub.files.items():
        if "mmproj" in path:
            continue
        assert (dest / path).read_bytes() == data
    manifest = json.loads((dest / "model.json").read_text())
    assert manifest["quant"] == plan.quant and len(manifest["files"]) == 2
    assert (dest / "profile.json").is_file()

    _s, state = get(base + "/api/state")
    [entry] = state["installed"]
    assert entry["complete"] and entry["tuned"] and entry["decode_tok_s"] == 52.1
    assert state["recommendation"]["installed"]["id"] == entry["id"]

    # Second install: same files on disk -> verified, not re-downloaded.
    hub.requests.clear()
    _s, again = post(base + "/api/install", {"no_tune": True})
    snaps = events(base, again["job_id"])
    assert snaps[-1]["stage"] == "done"
    assert "verifying" in [s["stage"] for s in snaps]
    assert hub.requests == []


def test_cancel_stops_download_and_leaves_a_resumable_partial(app_server, hub):
    base, app = app_server()
    hub.delay = 0.01  # 4 KB every 10 ms
    plan = seed_hub(hub, app, size=2 * 1024 * 1024)
    first_path = sorted(p for p in hub.files if "mmproj" not in p)[0]
    _s, started = post(base + "/api/install", {"no_tune": True})
    job_id = started["job_id"]
    events(base, job_id, until=lambda s: s["stage"] == "downloading" and s["bytes_done"] > 64 * 1024)
    status, body = post(base + "/api/jobs/%s/cancel" % job_id)
    assert status == 200 and body["ok"]
    snaps = events(base, job_id)
    assert snaps[-1]["stage"] == "cancelled"
    partial = app.cfg.models_dir / plan.model.id / first_path
    size = partial.stat().st_size
    assert 0 < size < len(hub.files[first_path])
    time.sleep(0.3)
    assert partial.stat().st_size == size  # really stopped
    assert app.get_job(job_id).terminal

    # installed list shows it as incomplete
    _s, state = get(base + "/api/state")
    [entry] = state["installed"]
    assert entry["complete"] is False and entry["bytes_done"] >= size

    # Resume: a Range request from the partial size, then a correct file.
    hub.delay = 0.0
    hub.requests.clear()
    _s, again = post(base + "/api/install", {"no_tune": True})
    snaps = events(base, again["job_id"])
    assert snaps[-1]["stage"] == "done", snaps[-1]
    assert (first_path, "bytes=%d-" % size) in hub.requests
    assert partial.read_bytes() == hub.files[first_path]


def test_cancel_kills_the_tune_subprocess(app_server, hub, monkeypatch):
    fake_tune(monkeypatch, "sleep")
    base, app = app_server()
    seed_hub(hub, app)
    _s, started = post(base + "/api/install", {})
    job_id = started["job_id"]
    # message only comes from the subprocess's stdout (the "$ cmd" log line also has the text)
    events(base, job_id, until=lambda s: s["stage"] == "tuning" and s["message"] == "tuning forever")
    proc = app.get_job(job_id).proc
    assert proc is not None and proc.poll() is None, app.get_job(job_id).snapshot()
    t0 = time.monotonic()
    post(base + "/api/jobs/%s/cancel" % job_id)
    snaps = events(base, job_id)
    assert snaps[-1]["stage"] == "cancelled"
    assert time.monotonic() - t0 < 10
    assert proc.poll() is not None


def test_only_one_install_at_a_time(app_server, hub, monkeypatch):
    fake_tune(monkeypatch, "sleep")
    base, app = app_server()
    seed_hub(hub, app)
    _s, started = post(base + "/api/install", {})
    status, body = post(base + "/api/install", {})
    assert status == 409 and body["job_id"] == started["job_id"]
    post(base + "/api/jobs/%s/cancel" % started["job_id"])
    events(base, started["job_id"])


def test_errors_are_actionable(app_server, hub, tmp_path, monkeypatch):
    # HF 404
    base, app = app_server()
    seed_hub(hub, app)
    hub.tree_status = 404
    _s, started = post(base + "/api/install", {"dry_run": True})
    last = events(base, started["job_id"])[-1]
    assert last["stage"] == "error" and "404" in last["hint"]

    # No llama.cpp: fail before downloading anything.
    hub.tree_status = 200
    base2, _app2 = app_server(llama_bin=tmp_path / "empty")
    _s, started = post(base2 + "/api/install", {})
    last = events(base2, started["job_id"])[-1]
    assert last["stage"] == "error" and "llama.cpp" in last["hint"]
    assert not any(r for r in hub.requests if r[0].endswith(".gguf"))

    # Tune OOM after a good download: the download is kept and the hint says why.
    fake_tune(monkeypatch, "oom")
    hub.requests.clear()
    _s, started = post(base + "/api/install", {})
    last = events(base, started["job_id"])[-1]
    assert last["stage"] == "error"
    assert "mantido" in last["error"] and "memória" in last["hint"]


def test_cross_site_posts_are_refused(app_server):
    base, _app = app_server()
    status, body = post(base + "/api/install", {"dry_run": True}, {"Origin": "http://evil.example"})
    assert status == 403


def _installed_model(models_dir: Path, ident="tiny", context=4096, complete=True, tuned=True):
    d = models_dir / ident
    d.mkdir(parents=True)
    weights = d / "tiny-Q4_K_M.gguf"
    data = b"GGUF" + b"\0" * 2048
    weights.write_bytes(data if complete else data[:100])
    (d / "model.json").write_text(json.dumps({
        "model": ident, "name": "Tiny Test", "repo": "x/y", "quant": "Q4_K_M", "context": context,
        "files": [{"path": weights.name, "size": len(data), "sha256": ""}],
    }))
    if tuned:
        (d / "profile.json").write_text(json.dumps({
            "model": {"path": str(weights)},
            "result": {"context": context, "decode_tok_s": 99.5,
                       "command": ["llama-server", "-m", str(weights), "-c", str(context),
                                   "-ngl", "99", "--port", "1"]},
        }))
    return d


def test_installed_discovery_reports_incomplete_and_untuned(tmp_path):
    root = tmp_path / "models"
    _installed_model(root, "a-done")
    _installed_model(root, "b-partial", complete=False, tuned=False)
    (root / "c-empty").mkdir()
    found = {m["id"]: m for m in ui.installed_models(root)}
    assert set(found) == {"a-done", "b-partial"}
    assert found["a-done"]["complete"] and found["a-done"]["tuned"]
    assert found["a-done"]["context"] == 4096 and found["a-done"]["decode_tok_s"] == 99.5
    assert not found["b-partial"]["complete"] and not found["b-partial"]["tuned"]
    assert found["b-partial"]["bytes_done"] == 100


def test_uninstall_deletes_only_the_installed_model(app_server):
    base, app = app_server()
    model_dir = _installed_model(app.cfg.models_dir, "tiny")
    (model_dir / "extra.bin").write_bytes(b"x" * 4096)
    status, body = post(base + "/api/models/tiny/uninstall", {})
    assert status == 200 and body["ok"] is True and body["id"] == "tiny"
    assert body["freed_bytes"] >= 4096
    assert not model_dir.exists()
    _s, state = get(base + "/api/state")
    assert state["installed"] == []
    status, _body = post(base + "/api/models/tiny/uninstall", {})
    assert status == 404


def test_start_chat_proxy_and_stop_with_a_fake_backend(app_server, tmp_path):
    base, app = app_server()
    _installed_model(app.cfg.models_dir, "tiny", context=4096)

    status, body = get(base + "/api/state")
    assert body["installed"][0]["id"] == "tiny"
    _s, models = get(base + "/v1/models")  # the library is listed before anything loads
    assert [(m["id"], m["loaded"]) for m in models["data"]] == [("tiny", False)]

    status, body = post(base + "/api/models/tiny/start")
    assert status == 202
    state = wait_for(lambda: (lambda s: s if s["running"]["state"] == "running" else None)(
        get(base + "/api/state")[1]))
    run = state["running"]
    assert run["model_id"] == "tiny" and run["context"] == 4096 and run["tuned"]
    cmd = run["command"]
    # Exact tuned profile, with our own host/port (profile's --port dropped).
    assert cmd[cmd.index("-c") + 1] == "4096" and cmd[cmd.index("-ngl") + 1] == "99"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd.count("--port") == 1 and cmd[cmd.index("--port") + 1] != "1"
    assert int(cmd[cmd.index("--port") + 1]) not in (8099, 8787, 8090)

    _s, models = get(base + "/v1/models")
    assert models["data"][0]["id"] == "tiny" and models["data"][0]["loaded"] is True
    assert "--alias" in cmd and cmd[cmd.index("--alias") + 1] == "tiny"

    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps({"stream": True, "messages": [{"role": "user", "content": "oi"}],
                         "temperature": 0.2, "max_tokens": 16}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        assert r.headers["Content-Type"].startswith("text/event-stream")
        sse = r.read().decode()
    chunks = [json.loads(line[5:]) for line in sse.splitlines()
              if line.startswith("data:") and "[DONE]" not in line]
    assert "".join(c["choices"][0]["delta"]["content"] for c in chunks) == "olá do fake"
    assert sse.rstrip().endswith("data: [DONE]")
    assert {c["model"] for c in chunks} == {"tiny"}  # model defaulted by the gateway

    _s, status_body = get(base + "/api/status")
    assert status_body["ok"] is True and status_body["context"] == 4096

    proc = app.runner.proc
    status, body = post(base + "/api/stop")
    assert body["running"]["state"] == "idle"
    assert proc.poll() is not None
    _s, models = get(base + "/v1/models")
    assert models["data"][0]["loaded"] is False
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(base + "/v1/props")  # backend-only routes need a loaded model
    assert err.value.code == 503


def test_starting_a_second_model_stops_the_first(app_server):
    base, app = app_server()
    _installed_model(app.cfg.models_dir, "one")
    _installed_model(app.cfg.models_dir, "two")
    post(base + "/api/models/one/start")
    wait_for(lambda: app.runner.status()["state"] == "running")
    first = app.runner.proc
    post(base + "/api/models/two/start")
    wait_for(lambda: app.runner.status()["state"] == "running" and app.runner.status()["model_id"] == "two")
    assert first.poll() is not None


def test_start_failure_is_reported_with_the_log(app_server, tmp_path):
    bad = tmp_path / "bad-bin"
    bad.mkdir()
    _exe(bad / "llama-server", "#!/bin/sh\necho 'ggml_backend_cuda: out of memory' >&2\nexit 1\n")
    _exe(bad / "llama-bench", "#!/bin/sh\n")
    base, app = app_server(llama_bin=bad)
    _installed_model(app.cfg.models_dir, "tiny")
    post(base + "/api/models/tiny/start")
    st = wait_for(lambda: (lambda s: s if s["state"] == "error" else None)(app.runner.status()))
    assert "memória" in st["hint"] and "out of memory" in st["log_tail"]


def test_install_and_start_end_to_end(app_server, hub, monkeypatch):
    """The 'Instalar e conversar' path: download -> tune -> start -> /v1 works."""
    fake_tune(monkeypatch)
    base, app = app_server()
    seed_hub(hub, app)
    _s, started = post(base + "/api/install", {"start": True})
    snaps = events(base, started["job_id"])
    stages = [s["stage"] for s in snaps]
    assert stages[-1] == "done", snaps[-1]
    assert "starting" in stages
    _s, models = get(base + "/v1/models")
    assert models["data"][0]["id"] == app.plan().model.id and models["data"][0]["loaded"]


def test_cli_install_dry_run_still_works(monkeypatch, capsys):
    """The install refactor (plan_install/write_manifest) keeps the CLI output."""
    def fake_tree(repo):
        return [{"path": "Q/m-%s.gguf" % q, "size": 1000} for q in ("UD-IQ4_XS", "Q4_K_M", "Q8_0", "UD-Q4_K_XL", "IQ4_XS")]

    monkeypatch.setattr(install, "fetch_tree", fake_tree)
    monkeypatch.setattr(cli, "detect", lambda *a, **k: Hardware(
        vram_total_mib=VRAM, ram_total_mib=RAM, gpu_vendor="nvidia", gpu_name="x"))
    code = cli.main(["install", "--dry-run", "--vram-mib", str(VRAM), "--ram-mib", str(RAM)])
    out = capsys.readouterr().out
    assert code == 0
    assert "one model:" in out and "dry run: nothing downloaded" in out and "tune:" in out


# --- manual browse


def test_models_endpoint_has_badges_recommended_and_manual_order(app_server):
    base, _app = app_server()
    status, data = get(base + "/api/models")
    assert status == 200
    models = data["models"]
    ids = [m["id"] for m in models]
    assert ids[:3] == ["qwen4-35b-a3b", "qwen38-27b", "inkling2-mini"]
    by = {m["id"]: m for m in models}
    assert by["qwen4-35b-a3b"]["badges"][:2] == ["recommended", "moe"]
    assert [m for m in models if "recommended" in m["badges"]] == [by["qwen4-35b-a3b"]]
    assert "dense" in by["qwen38-27b"]["badges"] and by["qwen38-27b"]["manual_rank"] == 2
    ink = by["inkling2-mini"]
    assert {"moe", "looped"} <= set(ink["badges"]) and ink["loop"]["passes"] == 48
    assert ink["manual_noted"] and "contexto longo" in ink["manual_note"].lower()
    for m in models:  # fit/architecture badges only
        assert set(m["badges"]) <= {"recommended", "tight", "nofit", "moe", "dense", "looped"}
        assert "personality" not in m
    q38 = {q["quant"]: q for q in by["qwen38-27b"]["quants"]}
    assert q38["IQ4_XS"]["grade"] == "no" and q38["IQ3_S"]["grade"] == "ok"
    assert data["manual"]["vram_gb"] == 16 and data["manual"]["ram_gb"] == 32
    for m in models:  # badges agree with the grade of the default quant
        assert ("nofit" in m["badges"]) == (m["grade"] == "no")
        assert ("tight" in m["badges"]) == (m["grade"] == "tight")
        assert ("moe" in m["badges"]) != ("dense" in m["badges"])
    _s, state = get(base + "/api/state")
    assert state["recommendation"]["id"] == "qwen4-35b-a3b" and state["recommendation"]["looped"] is False


def test_no_fit_install_is_refused_unless_forced_and_never_autostarts(app_server, hub, monkeypatch):
    fake_tune(monkeypatch)
    base, app = app_server()
    q = "IQ4_XS"
    hub.files = {"m-%s.gguf" % q: os.urandom(4096)}
    status, body = post(base + "/api/install", {"model": "qwen38-27b", "quant": q, "context": 32768,
                                                "start": True})
    assert status == 409 and body["grade"] == "no"
    assert hub.requests == []
    # dry run of a no-fit pick is allowed (it only plans)
    status, body = post(base + "/api/install", {"model": "qwen38-27b", "quant": q, "dry_run": True})
    assert status == 202
    events(base, body["job_id"])
    # forced: downloads, but start is dropped
    status, body = post(base + "/api/install", {"model": "qwen38-27b", "quant": q, "context": 32768,
                                                "start": True, "force": True, "no_tune": True})
    assert status == 202
    snaps = events(base, body["job_id"])
    assert snaps[-1]["stage"] == "done" and snaps[-1]["start"] is False
    assert "starting" not in [s["stage"] for s in snaps]
    assert app.runner.status()["state"] == "idle"
    _s, state = get(base + "/api/state")
    [entry] = state["installed"]
    assert entry["grade"] == "no"
    # starting it needs force too
    status, body = post(base + "/api/models/%s/start" % entry["id"])
    assert status == 409


def test_unknown_manual_quant_is_rejected(app_server):
    base, _app = app_server()
    status, body = post(base + "/api/install", {"model": "qwen38-27b", "quant": "Q9_NOPE"})
    assert status == 400


# --- redesign: tune progress, static kit, page wiring

CAPTURED_TUNE = """\
preload  ngl=0 ub=256 kv=q8_0 fa=on
  -> page cache warm (0.0s)
screen 1/2  ngl=0 ub=256 kv=q8_0 fa=on
  -> tg 46.2  pp 513  (0.0s)
screen 2/2  ngl=0 ub=512 kv=q8_0 fa=on
  -> tg 47.4  pp 526  (0.0s)
screened 2 candidate(s) in 0s
confirm  ngl=0 ub=512 kv=q8_0 fa=on
  -> tg 47.4 ± 0.5  pp 526 ± 1
confirm  ngl=0 ub=256 kv=q8_0 fa=on
  -> tg 46.2 ± 0.5  pp 513 ± 1

flagtune 0.1.0 — m.gguf
screened (128/32, 1 rep)
  ngl=0 ub=512 kv=q8_0 fa=on                 tg   47.4  pp    526  0.0s
  ngl=0 ub=256 kv=q8_0 fa=on                 tg   46.2  pp    513  0.0s

best     ngl=0 ub=512 kv=q8_0 fa=on
         decode   47.4 ± 0.5 tok/s   prefill    526 tok/s
         runner-up within 2.6% — plateau
         stopped: plateau · 0s · 2 screened, 2 confirmed
"""


def test_tune_tracker_reads_screen_confirm_and_the_final_report():
    t = ui.TuneTracker()
    phases = []
    for line in CAPTURED_TUNE.splitlines():
        t.feed(line)
        phases.append(t.data["phase"])
    d = t.snapshot()
    assert d["seen"] == ["screen", "confirm", "report"]
    assert "screen" in phases and "confirm" in phases
    assert len(d["rows"]) == 4  # the report's tables are not counted twice
    assert [r["stage"] for r in d["rows"]] == ["screen", "screen", "confirm", "confirm"]
    best = d["best"]
    assert best["final"] and best["flags"] == "ngl=0 ub=512 kv=q8_0 fa=on"
    assert best["flag_map"] == {"ngl": "0", "ub": "512", "kv": "q8_0", "fa": "on"}
    assert best["tg"] == 47.4 and best["tg_std"] == 0.5 and best["pp"] == 526
    assert d["stopped"].startswith("plateau")


def test_tune_tracker_reads_placement_probes_and_context_validation():
    t = ui.TuneTracker()
    lines = [
        "probe    ncmoe=18 ub=512", "  -> CUDA out of memory",
        "probe    ncmoe=24 ub=512", "  -> fits, 1210 MiB free (5.2s)",
        "placement: 1 feasible pair(s), benchmarking those",
        "screen 1/1  ngl=99 ncmoe=24 ub=512 kv=q8_0 fa=on", "  -> tg 51.0  pp 800  (3.0s)",
        "confirm  ngl=99 ncmoe=24 ub=512 kv=q8_0 fa=on", "  rejected: load failed",
        "validate context 131072  ngl=99 ncmoe=24 ub=512 kv=q8_0 fa=on",
        "flagtune 0.1.0 — q.gguf",
        "context  131072 validated in 6.4s, 1462 MiB VRAM free after load (target 512)",
    ]
    snaps = []
    for line in lines:
        t.feed(line)
        snaps.append(t.data["phase"])
    d = t.snapshot()
    assert d["seen"] == ["placement", "screen", "confirm", "validate", "report"]
    assert [p["ok"] for p in d["probes"]] == [False, True]
    assert d["probes"][1]["free_mib"] == 1210 and "out of memory" in d["probes"][0]["error"]
    assert d["rows"][1]["ok"] is False and d["best"]["tg"] == 51.0  # failed confirm keeps screen best
    assert d["best"]["flag_map"]["ncmoe"] == "24"
    assert d["validated"] is True and d["context"] == 131072
    assert "validate" in snaps


def test_cli_prints_the_validation_stage_the_tracker_reads(tmp_path, monkeypatch, capsys):
    from helpers import FAKE_BENCH, llama_gguf
    from flagtune.context import ProbeResult
    bench = tmp_path / "llama-bench"
    bench.write_text(FAKE_BENCH)
    bench.chmod(0o755)
    model = llama_gguf(tmp_path / "m.gguf", layers=8, ctx=32768)
    monkeypatch.setattr(cli, "detect", lambda vram=0: Hardware(
        gpu_name="Fake", vram_total_mib=16384, vram_free_mib=16000, gpu_vendor="nvidia",
        cpu_physical=4, cpu_logical=8, ram_total_mib=32768, ram_available_mib=30000, backend="cuda"))
    monkeypatch.setattr(cli, "find_binary", lambda *a: "/fake/llama-server")
    monkeypatch.setattr(cli, "validate", lambda path, cand, ctx, headroom, **k: (
        ProbeResult(True, ctx, cand.ubatch, vram_free_mib=900, load_s=1.5), cand, ctx))
    rc = cli.main(["tune", str(model), "--llama-bin", str(tmp_path), "--preset", "balanced",
                   "--max-seconds", "60", "--no-placement-probe"])
    out = capsys.readouterr().out
    assert rc == 0
    t = ui.TuneTracker()
    for line in out.splitlines():
        t.feed(line)
    d = t.snapshot()
    assert "validate" in d["seen"] and d["validated"] is True and d["context"] == 32768
    assert d["best"]["final"] and d["best"]["tg"] > 0


def test_install_job_exposes_structured_tune_progress(app_server, hub, monkeypatch):
    fake_tune(monkeypatch)
    base, app = app_server()
    seed_hub(hub, app)
    _s, started = post(base + "/api/install", {})
    snaps = events(base, started["job_id"])
    tuned = [s for s in snaps if s.get("tune")]
    assert tuned, "no tune progress streamed"
    last = snaps[-1]["tune"]
    assert last["seen"][:1] == ["screen"] and last["best"]["tg"] == 52.1
    assert last["best"]["flag_map"]["ub"] == "1024"
    _s, state = get(base + "/api/state")
    assert "flags" in state["installed"][0] and "validated" in state["installed"][0]


def test_lively_kit_is_served_locally_and_nothing_else(app_server):
    base, _app = app_server()
    for path, ctype in (("/lively/kit.css", "text/css"), ("/lively/kit.js", "text/javascript"),
                        ("/lively/sprites.js", "text/javascript"), ("/lively/fonts/geist.woff2", "font/woff2"),
                        ("/lively/fonts/geist-mono.woff2", "font/woff2")):
        with urllib.request.urlopen(base + path) as r:
            assert r.status == 200 and r.headers["Content-Type"].startswith(ctype)
            assert len(r.read()) > 1000
    with urllib.request.urlopen(base + "/favicon.ico") as r:
        assert r.status == 204  # no 404 noise in the browser console
    for bad in ("/lively/../ui.py", "/lively/%2e%2e/ui.py", "/lively/nope.css", "/lively/../web/ui.html"):
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(base + bad)
        assert err.value.code == 404


def test_page_wires_the_kit_wizard_and_every_view(app_server):
    import re
    base, _app = app_server()
    with urllib.request.urlopen(base + "/") as r:
        html = r.read().decode()
    refs = re.findall(r'(?:src|href)="([^"#][^"]*)"', html)
    assert {"lively/kit.css", "lively/kit.js", "lively/sprites.js"} <= set(refs)
    for ref in refs:  # every local asset the page names resolves
        with urllib.request.urlopen(base + "/" + ref) as r:
            assert r.status == 200
    assert html.index("lively/sprites.js") < html.index("lively/kit.js") < html.index('type="module"')
    for marker in ('id="v-onboard"', 'id="v-home"', 'id="v-models"', 'id="v-job"', 'id="v-chat"',
                   "Rever onboarding", "Pular tour", "Instalar e conversar", "/api/jobs/", "/v1/chat/completions",
                   "prefers-reduced-motion", "Recomendado", "Encaixe justo", "Não cabe", "Loop", "Denso"):
        assert marker in html, marker
    script = html.split('<script type="module">', 1)[1].split("</script>", 1)[0]
    for kit_global in ("$", "$$", "esc", "store", "toast", "patch"):  # never redeclared over kit.js
        assert not re.search(r"^(?:const|let|var|function)\s+%s\b" % re.escape(kit_global), script, re.M), kit_global
    assert "!" not in re.sub(r"!==?|!\w|!\(|!!", "", " ".join(re.findall(r">([^<>{}`$]*[A-Za-zÀ-ú][^<>{}`$]*)<", html)))


@pytest.mark.skipif(not __import__("shutil").which("node"), reason="node not installed")
def test_page_script_parses(app_server, tmp_path):
    import subprocess
    base, _app = app_server()
    with urllib.request.urlopen(base + "/") as r:
        html = r.read().decode()
    script = html.split('<script type="module">', 1)[1].split("</script>", 1)[0]
    f = tmp_path / "ui.mjs"
    f.write_text(script)
    out = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


# --------------------------------------------------------------------------
# the gateway a harness talks to, bring your own, take it out


def _chat(base, model=None, headers=None, path="/v1/chat/completions"):
    body = {"messages": [{"role": "user", "content": "oi"}]}
    if model:
        body["model"] = model
    return post(base + path, body, headers)


def test_gateway_loads_the_model_a_request_names(app_server):
    base, app = app_server()
    _installed_model(app.cfg.models_dir, "one")
    _installed_model(app.cfg.models_dir, "two")
    status, body = _chat(base, "two")
    assert status == 200 and body["choices"][0]["message"]["content"] == "ok:two"
    assert app.runner.status()["model_id"] == "two"
    status, body = _chat(base, "flagtune/one")  # provider prefixes are tolerated
    assert status == 200 and app.runner.status()["model_id"] == "one"
    status, body = _chat(base, "gpt-4o")  # unknown names go to whatever is loaded
    assert status == 200 and app.runner.status()["model_id"] == "one"
    _s, models = get(base + "/v1/models")
    assert [m["id"] for m in models["data"]] == ["one", "two"] and models["data"][0]["loaded"]
    _s, card = get(base + "/v1/models/two")
    assert card["id"] == "two" and card["loaded"] is False


def test_gateway_loads_a_default_when_nothing_runs(app_server):
    base, app = app_server()
    _installed_model(app.cfg.models_dir, "only")
    status, body = _chat(base)  # no model field at all
    assert status == 200 and body["choices"][0]["message"]["content"] == "ok:only"


def test_gateway_without_autoload_or_models_says_why(app_server):
    base2, _app2 = app_server()
    status, body = _chat(base2, "x")
    assert status == 503 and "no model installed" in body["error"]["message"]
    base, app = app_server(autoload=False)
    status, body = _chat(base, "x")
    assert status == 503 and "no model is running" in body["error"]["message"]
    _installed_model(app.cfg.models_dir, "a")
    _installed_model(app.cfg.models_dir, "b")
    post(base + "/api/models/a/start")
    wait_for(lambda: app.runner.status()["state"] == "running")
    status, body = _chat(base, "b")
    assert status == 409 and "autoload is off" in body["error"]["message"]


def test_api_key_guards_v1_but_not_the_page_chat(app_server):
    base, app = app_server(api_key="s3cret")
    _installed_model(app.cfg.models_dir, "tiny")
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(base + "/v1/models")
    assert err.value.code == 401
    req = urllib.request.Request(base + "/v1/models", headers={"Authorization": "Bearer s3cret"})
    with urllib.request.urlopen(req) as r:
        assert json.load(r)["data"][0]["id"] == "tiny"
    status, _body = _chat(base, "tiny", {"Authorization": "Bearer nope"})
    assert status == 401
    status, body = _chat(base, "tiny", path="/api/chat/completions")
    assert status == 200 and body["choices"][0]["message"]["content"] == "ok:tiny"
    status, _body = _chat(base, "tiny", {"Origin": "http://evil.example"}, path="/api/chat/completions")
    assert status == 403
    _s, state = get(base + "/api/state")
    assert state["api"]["key_required"] is True and "s3cret" not in json.dumps(state)


def test_api_only_serves_just_the_gateway(app_server):
    base, app = app_server(api_only=True)
    _installed_model(app.cfg.models_dir, "tiny")
    for path in ("/", "/api/state", "/lively/kit.css"):
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(base + path)
        assert err.value.code == 404
    _s, models = get(base + "/v1/models")
    assert models["data"][0]["id"] == "tiny"
    _s, health = get(base + "/health")
    assert health["ok"] is True


def test_gateway_streams_any_sse_endpoint(app_server):
    base, app = app_server()
    _installed_model(app.cfg.models_dir, "tiny")
    req = urllib.request.Request(base + "/v1/completions",
                                 data=json.dumps({"model": "tiny", "prompt": "a", "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        assert r.headers["Content-Type"].startswith("text/event-stream")
        assert "[DONE]" in r.read().decode()


def _gguf_file(path, size=4096):
    from helpers import llama_gguf
    path.parent.mkdir(parents=True, exist_ok=True)
    llama_gguf(str(path), size_bytes=size)
    return path


def test_bring_your_own_link_then_tune_then_chat(app_server, monkeypatch, tmp_path):
    seen = {}

    def factory(model, first, context, cfg, profile):
        seen.update(context=context, first=str(first), preset=cfg.preset)
        code = ("import json,sys; print('screen 1/1  ngl=99 ub=512 kv=q8_0 fa=on', flush=True);"
                "print('  -> tg 33.0  pp 500  (1.0s)', flush=True);"
                "json.dump({'result': {'context': 8192, 'decode_tok_s': 33.0,"
                "'command': ['llama-server', '-m', sys.argv[1], '-c', '8192', '-ngl', '99']}}, open(sys.argv[2], 'w'))")
        return [sys.executable, "-c", code, str(first), str(profile)]

    monkeypatch.setattr(ui, "tune_command", factory)
    base, app = app_server()
    src = _gguf_file(tmp_path / "mine" / "Mine-Q4_K_M.gguf")
    status, body = post(base + "/api/import/local", {"path": str(src.parent)})
    assert status == 201 and body["model"]["id"] == "mine-q4_k_m" and body["model"]["linked"]
    assert body["model"]["grade"] == "ok"  # graded from the GGUF header
    status, body = post(base + "/api/import/local", {"path": str(src)})
    assert status == 409

    _s, started = post(base + "/api/models/mine-q4_k_m/tune", {"preset": "fastest", "start": True})
    snaps = events(base, started["job_id"])
    assert snaps[-1]["stage"] == "done", snaps[-1]
    assert seen == {"context": 0, "first": str(src.resolve()), "preset": "fastest"}
    entry = app.find_installed("mine-q4_k_m")
    assert entry["tuned"] and entry["decode_tok_s"] == 33.0 and entry["context"] == 8192
    assert not Path(entry["dir"], "profile.new.json").exists()
    assert app.runner.status()["model_id"] == "mine-q4_k_m"
    status, body = _chat(base, "mine-q4_k_m")
    assert status == 200


def test_bring_your_own_copy_import_job(app_server, tmp_path):
    base, app = app_server()
    src = _gguf_file(tmp_path / "in" / "Copied-Q8_0.gguf", size=300_000)
    _s, started = post(base + "/api/import/local", {"path": str(src), "mode": "copy", "name": "Copied"})
    snaps = events(base, started["job_id"])
    assert snaps[-1]["stage"] == "done", snaps[-1]
    assert any(s["stage"] == "copying" for s in snaps)
    entry = app.find_installed("copied")
    assert entry and not entry["linked"] and src.is_file()


def test_bring_your_own_from_hugging_face(app_server, hub, monkeypatch):
    fake_tune(monkeypatch)
    base, app = app_server()
    hub.files = {"Foo-Q4_K_M.gguf": os.urandom(20000), "Foo-Q8_0.gguf": os.urandom(30000),
                 "mmproj-F16.gguf": b"x" * 10}
    _s, choices = get(base + "/api/hf?repo=https://huggingface.co/someone/Foo-GGUF")
    assert choices["repo"] == "someone/Foo-GGUF"
    assert [g["quant"] for g in choices["groups"]] == ["Q4_K_M", "Q8_0"]
    assert choices["groups"][0]["fit"] == "full" and choices["mmproj"]
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(base + "/api/hf?repo=not-a-repo")
    assert err.value.code == 400

    _s, started = post(base + "/api/import/hf", {"repo": "someone/Foo-GGUF", "files": ["Foo-Q4_K_M.gguf"],
                                                 "vision": True})
    snaps = events(base, started["job_id"])
    assert snaps[-1]["stage"] == "done", snaps[-1]
    entry = app.find_installed("foo-q4_k_m")
    assert entry and entry["source"] == "hf" and entry["tuned"] and entry["mmproj"]
    assert entry["model_path"].endswith("Foo-Q4_K_M.gguf")  # the mmproj is never the model
    _s, again = get(base + "/api/hf?repo=someone/Foo-GGUF")
    assert again["groups"][0]["installed"] is None  # installed with the mmproj: a different file set


def test_take_it_out_downloads_and_bundle(app_server, tmp_path):
    base, app = app_server()
    model_dir = _installed_model(app.cfg.models_dir, "tiny")
    _s, info = get(base + "/api/models/tiny/export")
    assert "-c 4096 -ngl 99" in info["command"] and "--port 1 " not in info["command"]
    assert info["run_sh"].startswith("#!/bin/sh")
    with urllib.request.urlopen(base + "/api/models/tiny/export/run.sh") as r:
        assert 'attachment; filename="tiny-run.sh"' == r.headers["Content-Disposition"]
        assert b"exec" in r.read()
    with urllib.request.urlopen(base + "/api/models/tiny.tar") as r:
        import io
        import tarfile
        names = tarfile.open(fileobj=io.BytesIO(r.read())).getnames()
    assert "tiny/tiny-Q4_K_M.gguf" in names and "tiny/profile.json" in names

    status, body = post(base + "/api/models/tiny/export", {"dest": "relative/path"})
    assert status == 400
    _s, started = post(base + "/api/models/tiny/export", {"dest": str(tmp_path / "out"), "move": True})
    snaps = events(base, started["job_id"])
    assert snaps[-1]["stage"] == "done", snaps[-1]
    assert (tmp_path / "out" / "tiny" / "run.sh").is_file() and not model_dir.exists()


def test_connect_endpoint_builds_snippets_for_this_host(app_server):
    base, app = app_server()
    _installed_model(app.cfg.models_dir, "tiny")
    _s, data = get(base + "/api/connect")
    assert data["base_url"] == base + "/v1" and data["models"][0]["id"] == "tiny"
    env = next(s for s in data["snippets"] if s["id"] == "env")["text"]
    assert "OPENAI_BASE_URL=%s/v1" % base in env and "OPENAI_MODEL=tiny" in env


def test_scan_endpoint_lists_found_models(app_server, tmp_path):
    folder = tmp_path / "found"
    folder.mkdir()
    with open(folder / "Found-Q4_K_M.gguf", "wb") as f:
        f.truncate(60 * 1024 * 1024)
    base, app = app_server(scan_dirs=[str(folder)])
    _s, data = get(base + "/api/scan?refresh=1")
    assert str(folder) in data["roots"]
    assert any(r["file"] == "Found-Q4_K_M.gguf" and not r["registered"] for r in data["found"])


def test_tune_refuses_while_a_job_runs_and_start_refuses_while_tuning(app_server, hub, monkeypatch):
    fake_tune(monkeypatch, "sleep")
    base, app = app_server()
    _installed_model(app.cfg.models_dir, "tiny")
    _s, started = post(base + "/api/models/tiny/tune", {})
    wait_for(lambda: app.get_job(started["job_id"]).data["stage"] == "tuning")
    status, body = post(base + "/api/models/tiny/tune", {})
    assert status == 409 and body["job_id"] == started["job_id"]
    status, body = post(base + "/api/models/tiny/start", {})
    assert status == 409 and "medição" in body["error"]
    status, body = _chat(base, "tiny")
    assert status == 503 and "measuring" in body["error"]["message"]
    post(base + "/api/jobs/%s/cancel" % started["job_id"])
    snaps = events(base, started["job_id"])
    assert snaps[-1]["stage"] == "cancelled"
    assert app.find_installed("tiny")["decode_tok_s"] == 99.5  # the old profile is untouched
