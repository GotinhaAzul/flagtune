from __future__ import annotations

import pytest

from flagtune.gguf import GGUFError, read_model, read_tensor_sizes

from helpers import llama_gguf, write_gguf, write_gguf_tensors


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


def test_loop_metadata_expands_the_logical_layer_count(tmp_path):
    path = tmp_path / "loop.gguf"
    kv = [
        ("general.architecture", 8, "inkling2_loop"),
        ("inkling2_loop.block_count", 4, 24),
        ("inkling2_loop.context_length", 4, 1048576),
        ("inkling2_loop.embedding_length", 4, 2304),
        ("inkling2_loop.attention.head_count", 4, 24),
        ("inkling2_loop.attention.head_count_kv", 4, 8),
        ("inkling2_loop.attention.key_length", 4, 96),
        ("inkling2_loop.attention.value_length", 4, 96),
        ("inkling2_loop.loop.count", 4, 3),
        ("inkling2_loop.loop.start", 4, 6),
        ("inkling2_loop.loop.end", 4, 18),
    ]
    write_gguf(path, kv)
    m = read_model(str(path))
    assert m.block_count == 24
    assert m.logical_layers == 24 + 2 * 12
    assert m.layer_slots == 48


def test_no_loop_metadata_means_physical_layers(tmp_path):
    path = tmp_path / "m.gguf"
    llama_gguf(path, layers=8)
    m = read_model(str(path))
    assert m.logical_layers == 8


def test_tensor_sizes_come_from_the_tensor_table(tmp_path):
    path = tmp_path / "t.gguf"
    write_gguf_tensors(
        path,
        [
            ("general.architecture", 8, "llama"),
            ("llama.block_count", 4, 8),
            ("llama.context_length", 4, 8192),
            ("llama.embedding_length", 4, 4096),
            ("llama.attention.head_count", 4, 32),
            ("llama.attention.head_count_kv", 4, 8),
        ],
        [("big.weight", 0, 400), ("small.weight", 400, 100)],
    )
    sizes = read_tensor_sizes(str(path))
    assert sizes == {"big.weight": 400, "small.weight": 100}


def test_override_patterns_subtract_tensor_bytes(tmp_path):
    path = tmp_path / "t.gguf"
    write_gguf_tensors(
        path,
        [
            ("general.architecture", 8, "llama"),
            ("llama.block_count", 4, 8),
            ("llama.context_length", 4, 8192),
            ("llama.embedding_length", 4, 4096),
            ("llama.attention.head_count", 4, 32),
            ("llama.attention.head_count_kv", 4, 8),
        ],
        [("per_layer_token_embd.weight", 0, 2 * 1024 * 1024), ("blk.0.weight", 2 * 1024 * 1024, 1024)],
    )
    m = read_model(str(path))
    assert m.overridden_mib(["per_layer_token_embd=CPU"]) == 2.0
    assert m.overridden_mib(["per_layer_token_embd.weight=CPU"]) == 2.0
    assert m.overridden_mib([]) == 0.0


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
