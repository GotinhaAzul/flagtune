from __future__ import annotations

import pytest

from flagtune.gguf import GGUFError, read_model

from helpers import llama_gguf, write_gguf


def test_reads_metadata_and_kv_slope(tmp_path):
    path = tmp_path / "m.gguf"
    llama_gguf(path, layers=8, ctx=65536, embd=4096, heads=32, kv_heads=8)
    m = read_model(str(path))
    assert m.arch == "llama"
    assert m.block_count == 8
    assert m.context_length == 65536
    assert not m.is_moe
    # 8 layers * 8 kv heads * (128 + 128) * 2 bytes
    assert m.kv_bytes_per_token("f16") == 8 * 8 * 256 * 2
    assert m.kv_bytes_per_token("q8_0") == pytest.approx(8 * 8 * 256 * 34 / 32)


def test_head_count_kv_as_per_layer_array(tmp_path):
    path = tmp_path / "m.gguf"
    kv = [
        ("general.architecture", 8, "llama"),
        ("llama.block_count", 4, 4),
        ("llama.context_length", 4, 8192),
        ("llama.embedding_length", 4, 4096),
        ("llama.attention.head_count", 4, 32),
        ("llama.attention.head_count_kv", 9, (4, [8, 8, 2, 2])),
    ]
    write_gguf(path, kv)
    m = read_model(str(path))
    assert m.head_count_kv == [8, 8, 2, 2]
    assert m.kv_bytes_per_token("f16") == (8 + 8 + 2 + 2) * 128 * 2 * 2


def test_head_count_as_list_is_accepted(tmp_path):
    path = tmp_path / "m.gguf"
    kv = [
        ("general.architecture", 8, "llama"),
        ("llama.block_count", 4, 4),
        ("llama.context_length", 4, 8192),
        ("llama.embedding_length", 4, 4096),
        ("llama.attention.head_count", 9, (4, [32, 32, 32, 32])),
        ("llama.attention.head_count_kv", 4, 8),
    ]
    write_gguf(path, kv)
    m = read_model(str(path))
    assert m.head_count == 32
    assert m.key_length == 128


def test_moe_flags(tmp_path):
    path = tmp_path / "m.gguf"
    llama_gguf(path, moe=True)
    m = read_model(str(path))
    assert m.is_moe
    assert m.expert_count == 64
    assert m.expert_used_count == 8


def test_rejects_non_gguf(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"not a model")
    with pytest.raises(GGUFError):
        read_model(str(path))
