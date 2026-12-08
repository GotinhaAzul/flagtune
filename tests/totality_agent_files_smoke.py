#!/usr/bin/env python3
"""Linux/macOS integration smoke: native Flagtune and Totality, scripted model.

Usage: python3 tests/totality_agent_files_smoke.py FLAGTUNE
Place the packaged flagtune-totality companion beside FLAGTUNE.
"""
import argparse
import contextlib
from pathlib import Path
import struct
import tempfile

from totality_agent_smoke import port, request, start, turn, until


# Executed as the test's llama-server. Native Totality must expose exactly
# the file tools and execute the scripted model's regular tool calls.
FAKE_LLAMA = """#!/usr/bin/env python3
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if "--version" in sys.argv:
    print("version: 1 (fixture)")
    raise SystemExit()
if "--help" in sys.argv:
    print("--jinja --port --ctx-size --n-gpu-layers")
    raise SystemExit()

port = int(sys.argv[sys.argv.index("--port") + 1])
model = sys.argv[sys.argv.index("--alias") + 1]
expected_tools = {"read", "grep", "glob", "write", "edit", "patch", "undo"}


def tool(name, args, number):
    return {
        "index": 0, "id": f"{name}-{number}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


class Server(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.json_reply({"status": "ok"})
        elif self.path == "/v1/models":
            self.json_reply({"object": "list", "data": [{"id": model, "object": "model"}]})
        else:
            self.send_error(404)

    def json_reply(self, data):
        raw = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
        tools = {x["function"]["name"] for x in payload.get("tools", [])}
        if tools == {"probe_echo"}:
            self.json_reply({"choices": [{"message": {
                "role": "assistant", "tool_calls": [tool("probe_echo", {"value": "ok"}, 0)],
            }}]})
            return
        assert tools == expected_tools, tools

        messages = payload["messages"]
        start = max(i for i, m in enumerate(messages) if m["role"] == "user")
        prompt = messages[start]["content"]
        count = sum(m["role"] == "tool" for m in messages[start:])
        if prompt.startswith("EDIT_FIXTURE") and count == 0:
            action = tool("read", {"path": "notes.md"}, len(messages))
        elif prompt.startswith("EDIT_FIXTURE") and count == 1:
            action = tool("edit", {"path": "notes.md", "old": "before", "new": "after"}, len(messages))
        elif prompt.startswith("UNDO_FIXTURE") and count == 0:
            action = tool("undo", {"path": "notes.md"}, len(messages))
        else:
            action = None

        delta = {"tool_calls": [action]} if action else {"content": "OK"}
        finish = "tool_calls" if action else "stop"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in ({"delta": delta}, {"delta": {}, "finish_reason": finish}):
            self.wfile.write(("data: " + json.dumps({"choices": [chunk]}) + "\\n\\n").encode())
        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()


ThreadingHTTPServer(("127.0.0.1", port), Server).serve_forever()
"""


def fake_weights(file):
    def gguf_str(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    metadata = {
        "llama.block_count": 24,
        "llama.context_length": 8192,
        "llama.embedding_length": 2048,
        "llama.attention.head_count": 16,
        "llama.attention.head_count_kv": 4,
        "llama.attention.key_length": 128,
        "llama.attention.value_length": 128,
    }
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, len(metadata) + 1)
    header += gguf_str("general.architecture") + struct.pack("<I", 8) + gguf_str("llama")
    for key, val in metadata.items():
        header += gguf_str(key) + struct.pack("<II", 4, val)
    with file.open("wb") as handle:
        handle.write(header)
        handle.truncate(60 << 20)  # sparse; only the header is read


def run(binary):
    with tempfile.TemporaryDirectory(prefix="flagtune-agent-files-") as temp:
        root = Path(temp)
        server = root / "llama-server"
        server.write_text(FAKE_LLAMA)
        server.chmod(0o700)
        weights = root / "fixture.gguf"
        fake_weights(weights)
        local, backend = port(), port()
        while local == backend:
            backend = port()
        base = f"http://127.0.0.1:{local}"
        work = root / "selected folder"
        work.mkdir()
        notes = work / "notes.md"
        original = b"Result: before\n"
        notes.write_bytes(original)

        with start(binary, root, "serve", str(weights), "--llama-bin", str(root), "--port", str(local),
                   "--backend-port", str(backend), "--context", "8192", "--startup-timeout", "30") as app:
            try:
                state = until("model readiness", lambda: (
                    state if (state := request(base, "/health"))["backend"] == "running" else None
                ), app, seconds=35)
                request(base, "/api/settings", {"agent_dir": str(work)})
                sid = request(base, "/api/agent/sessions", {"model": state["model"]}, status=201)["id"]
                assert turn(base, sid, "EDIT_FIXTURE") == "OK"
                assert notes.read_bytes() == b"Result: after\n"
                assert turn(base, sid, "UNDO_FIXTURE") == "OK"
                assert notes.read_bytes() == original
                # Undo must not clobber unrelated edits made since the agent wrote the file.
                assert turn(base, sid, "EDIT_FIXTURE") == "OK"
                assert notes.read_bytes() == b"Result: after\n"
                outside_edit = b"Result: manually updated\n"
                notes.write_bytes(outside_edit)
                assert turn(base, sid, "UNDO_FIXTURE") == "OK"
                assert notes.read_bytes() == outside_edit
                print("File-only tool surface, in-place edit, exact undo and conflict preservation passed.")
            finally:
                with contextlib.suppress(OSError, AssertionError):
                    request(base, "/api/agent/stop", {})
                    request(base, "/api/stop", {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flagtune", type=lambda p: Path(p).resolve(strict=True))
    run(parser.parse_args().flagtune)
