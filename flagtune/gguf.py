"""Minimal, dependency-free GGUF metadata reader.

Only the fields flagtune needs to budget memory are parsed. Tensor data is never
read, so this costs one header read per model (a few hundred KB at most).
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional

MAGIC = b"GGUF"

# GGUF metadata value types -> struct format (None handled specially).
_TYPES = {
    0: "B",   # uint8
    1: "b",   # int8
    2: "H",   # uint16
    3: "h",   # int16
    4: "I",   # uint32
    5: "i",   # int32
    6: "f",   # float32
    7: "?",   # bool
    8: None,  # string
    9: None,  # array
    10: "Q",  # uint64
    11: "q",  # int64
    12: "d",  # float64
}

_MAX_STRING = 100_000_000
_MAX_ARRAY = 10_000_000

# Bytes per cached element, including per-block scale overhead where relevant.
_KV_ELEM_BYTES = {
    "f16": 2.0,
    "bf16": 2.0,
    "f32": 4.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}


class GGUFError(Exception):
    pass


class _Reader:
    def __init__(self, f):
        self.f = f

    def _read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise GGUFError("truncated GGUF header")
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self._read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self._read(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > _MAX_STRING:
            raise GGUFError("implausible string length %d" % n)
        return self._read(n).decode("utf-8", "replace")

    def value(self, t: int):
        if t == 8:
            return self.string()
        if t == 9:
            at = self.u32()
            n = self.u64()
            if n > _MAX_ARRAY:
                raise GGUFError("implausible array length %d" % n)
            return [self.value(at) for _ in range(n)]
        fmt = _TYPES.get(t)
        if fmt is None:
            raise GGUFError("unknown metadata value type %d" % t)
        size = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self._read(size))[0]


def read_metadata(path: str, max_kv: int = 256) -> Dict[str, object]:
    """Read the leading metadata block of a GGUF file.

    Stops after ``max_kv`` entries: architecture fields live in the first few
    dozen entries, tokenizer arrays come later and can be very large.
    """
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            raise GGUFError("%s is not a GGUF file" % path)
        version = struct.unpack("<I", f.read(4))[0]
        if version not in (2, 3):
            raise GGUFError("unsupported GGUF version %d (need 2 or 3)" % version)
        f.read(8)  # tensor count
        n_kv = struct.unpack("<Q", f.read(8))[0]
        r = _Reader(f)
        kv: Dict[str, object] = {}
        for _ in range(min(n_kv, max_kv)):
            key = r.string()
            kv[key] = r.value(r.u32())
    return kv


def _as_int(v, default: int = 0) -> int:
    if isinstance(v, (list, tuple)):
        vals = [int(x) for x in v if isinstance(x, (int, float))]
        return max(vals) if vals else default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _natural_size(path: str) -> int:
    """Size of a GGUF, summing shards when the file is part of a split set."""
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return os.path.getsize(path)
    prefix, _, count = m.group(1), m.group(2), int(m.group(3))
    total = 0
    for i in range(1, count + 1):
        p = "%s-%05d-of-%05d.gguf" % (prefix, i, count)
        if os.path.exists(p):
            total += os.path.getsize(p)
        else:  # partial set: fall back to this shard only
            return os.path.getsize(path)
    return total


@dataclass
class ModelInfo:
    path: str
    size_bytes: int
    arch: str
    block_count: int
    context_length: int
    embedding_length: int
    head_count: int
    head_count_kv: List[int]
    key_length: int
    value_length: int
    expert_count: int
    expert_used_count: int
    metadata: Dict[str, object]

    @property
    def weights_mib(self) -> float:
        return self.size_bytes / (1024.0 * 1024.0)

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 0 and 0 < self.expert_used_count < self.expert_count

    @property
    def logical_layers(self) -> int:
        """Layer count the engine will expose, from the GGUF's own loop geometry.

        llama.cpp expands a looped model in load_arch_hparams():
            n_layer_all = block_count + (loop.count - 1) * (loop.end - loop.start)
        so the arithmetic is the format's, not a guess from the architecture name.
        """
        def kv_int(name: str) -> int:
            v = self.metadata.get("%s.%s" % (self.arch, name))
            return _as_int(v, -1) if v is not None else -1

        count = kv_int("loop.count")
        start = kv_int("loop.start")
        end = kv_int("loop.end")
        if count >= 2 and 0 <= start < end <= self.block_count:
            return self.block_count + (count - 1) * (end - start)
        return self.block_count

    @property
    def layer_slots(self) -> int:
        """Layer count used by -ngl / -ncmoe."""
        return self.logical_layers

    def kv_bytes_per_token(self, kv_type: str = "f16") -> float:
        """KV cache bytes for one token, counting only layers that store KV."""
        elem = _KV_ELEM_BYTES.get(kv_type)
        if elem is None:
            raise GGUFError("unsupported cache type for estimation: %s" % kv_type)
        layers = self.block_count
        if layers <= 0:
            return 0.0
        kv_heads = self.head_count_kv
        total = 0.0
        for i in range(layers):
            if kv_heads:
                h = kv_heads[i] if i < len(kv_heads) else kv_heads[-1]
            else:
                h = self.head_count
            total += float(h) * float(self.key_length + self.value_length) * elem
        return total

    def summary(self) -> str:
        kind = "MoE" if self.is_moe else "dense"
        layers = "%d layers" % self.block_count
        if self.logical_layers != self.block_count:
            layers += " / %d passes" % self.logical_layers
        return (
            "%s (%s, %s, %dK native ctx, %.1f GiB)"
            % (
                self.arch,
                kind,
                layers,
                self.context_length // 1024,
                self.size_bytes / (1024.0 ** 3),
            )
        )


def read_model(path: str) -> ModelInfo:
    if not os.path.isfile(path):
        raise GGUFError("model not found: %s" % path)
    md = read_metadata(path)
    arch = str(md.get("general.architecture", "")).strip()
    if not arch:
        raise GGUFError("missing general.architecture")

    def key(name: str):
        return md.get("%s.%s" % (arch, name))

    block_count = _as_int(key("block_count"))
    if block_count <= 0:
        raise GGUFError("missing %s.block_count" % arch)

    embd = _as_int(key("embedding_length"), 0)
    heads = _as_int(key("attention.head_count"), 0)
    kv_raw = key("attention.head_count_kv")
    if isinstance(kv_raw, list):
        kv_heads = [_as_int(v) for v in kv_raw]
    elif kv_raw is None:
        kv_heads = [heads] * block_count
    else:
        kv_heads = [_as_int(kv_raw)] * block_count

    head_dim = (embd // heads) if heads else 0
    key_len = _as_int(key("attention.key_length"), head_dim)
    value_len = _as_int(key("attention.value_length"), head_dim)

    return ModelInfo(
        path=os.path.abspath(path),
        size_bytes=_natural_size(path),
        arch=arch,
        block_count=block_count,
        context_length=_as_int(key("context_length"), 4096),
        embedding_length=embd,
        head_count=heads,
        head_count_kv=kv_heads,
        key_length=key_len,
        value_length=value_len,
        expert_count=_as_int(key("expert_count"), 0),
        expert_used_count=_as_int(key("expert_used_count"), 0),
        metadata=md,
    )
