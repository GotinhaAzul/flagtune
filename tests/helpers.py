from __future__ import annotations

import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _s(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _v(t: int, value) -> bytes:
    if t == 8:
        return _s(value)
    if t == 9:
        at, items = value
        return struct.pack("<I", at) + struct.pack("<Q", len(items)) + b"".join(
            _v(at, x) for x in items
        )
    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t]
    return struct.pack("<" + fmt, value)


def write_gguf(path, kv, version: int = 3) -> None:
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", version)
    out += struct.pack("<Q", 0)  # tensor count
    out += struct.pack("<Q", len(kv))
    for key, t, value in kv:
        out += _s(key)
        out += struct.pack("<I", t)
        out += _v(t, value)
    with open(path, "wb") as f:
        f.write(out)


def write_gguf_tensors(path, kv, tensors) -> None:
    """Write a GGUF with a tensor table; tensors = [(name, offset, size)]."""
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", len(kv))
    for key, t, value in kv:
        out += _s(key)
        out += struct.pack("<I", t)
        out += _v(t, value)
    for name, offset, size in tensors:
        out += _s(name)
        out += struct.pack("<I", 1)
        out += struct.pack("<Q", max(1, size // 4))
        out += struct.pack("<I", 0)  # F32
        out += struct.pack("<Q", offset)
    while len(out) % 32:
        out += b"\0"
    data_len = max((off + size for _, off, size in tensors), default=0)
    out += b"\0" * data_len
    with open(path, "wb") as f:
        f.write(out)


def llama_gguf(path, layers=8, ctx=32768, embd=4096, heads=32, kv_heads=8,
               moe=False, size_bytes=None):
    kv = [
        ("general.architecture", 8, "llama"),
        ("general.name", 8, "test-model"),
        ("llama.block_count", 4, layers),
        ("llama.context_length", 4, ctx),
        ("llama.embedding_length", 4, embd),
        ("llama.attention.head_count", 4, heads),
        ("llama.attention.head_count_kv", 4, kv_heads),
        ("llama.attention.key_length", 4, embd // heads if heads else 128),
        ("llama.attention.value_length", 4, embd // heads if heads else 128),
    ]
    if moe:
        kv += [("llama.expert_count", 4, 64), ("llama.expert_used_count", 4, 8)]
    write_gguf(path, kv)
    if size_bytes:
        with open(path, "ab") as f:
            f.write(b"\0" * max(0, size_bytes - os.path.getsize(path)))
    return path


FAKE_BENCH = r'''#!/usr/bin/env python3
import json, sys

args = sys.argv
if "--help" in args:
    print("usage: fake llama-bench")
    print("  -ctk, --cache-type-k <t>")
    print("  -ctv, --cache-type-v <t>")
    print("  -ncmoe, --n-cpu-moe <n>")
    print("  -nopo, --no-op-offload <0|1>")
    print("  -ot --override-tensor <pattern>")
    print("  --no-warmup")
    print("  -o, --output <csv|json>")
    print("  -fa, --flash-attn <on|off|auto>")
    sys.exit(0)

def get(flag, default):
    return args[args.index(flag) + 1] if flag in args else default

ub = int(get("-ub", "512"))
ncmoe = int(get("-ncmoe", "0"))
p = int(get("-p", "128"))
n = int(get("-n", "32"))
pp = 500 + ub / 20.0 - ncmoe * 2.0
tg = 50 - abs(ub - 1024) / 200.0 - ncmoe * 0.1
rows = [
    {"n_prompt": p, "n_gen": 0, "avg_ts": pp, "stddev_ts": 1.0},
    {"n_prompt": 0, "n_gen": n, "avg_ts": tg, "stddev_ts": 0.5},
]
print(json.dumps(rows))
'''
