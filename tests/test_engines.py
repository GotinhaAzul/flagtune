from __future__ import annotations

import json

from flagtune import cli
from flagtune.engines import format_of, recommend
from flagtune.gguf import ModelInfo
from flagtune.hardware import Hardware

from helpers import llama_gguf


def model(size_gib=11.0, layers=24, moe=True, arch="llama", ctx=131072):
    return ModelInfo(
        path="/fake/model.gguf",
        size_bytes=int(size_gib * (1024 ** 3)),
        arch=arch,
        block_count=layers,
        context_length=ctx,
        embedding_length=2304,
        head_count=24,
        head_count_kv=[8] * layers,
        key_length=96,
        value_length=96,
        expert_count=128 if moe else 0,
        expert_used_count=8 if moe else 0,
        metadata={},
    )


def nvidia(vram=16384, free=15516, cc="12.0", flags=("avx2",)):
    return Hardware(
        gpu_name="NVIDIA RTX", vram_total_mib=vram, vram_free_mib=free,
        cpu_physical=6, cpu_logical=12, ram_total_mib=32768, ram_available_mib=25000,
        backend="cuda", gpu_vendor="nvidia", gpu_count=1, compute_cap=cc, driver="590",
        cpu_flags=list(flags), backends=["cuda", "vulkan"],
    )


def apple(ram=32768):
    return Hardware(
        gpu_name="Apple M4 Pro", vram_total_mib=ram, vram_free_mib=ram,
        cpu_physical=12, cpu_logical=12, ram_total_mib=ram, ram_available_mib=ram,
        backend="metal", gpu_vendor="apple", gpu_count=1, unified_memory=True,
        cpu_flags=["neon"], backends=["metal"],
    )


def cpu(flags=("avx2",)):
    return Hardware(
        cpu_physical=6, cpu_logical=12, ram_total_mib=32768, ram_available_mib=25000,
        backend="cpu", gpu_vendor="none", cpu_flags=list(flags), backends=[],
    )


def test_partial_gguf_prefers_llamacpp_and_rules_out_vllm():
    recs = recommend(nvidia(), model(size_gib=30, moe=True), "gguf", "chat", 1, 8192)
    assert recs[0].engine.id == "llamacpp"
    vllm = next(r for r in recs if r.engine.id == "vllm")
    assert vllm.verdict == "not compatible"
    assert any("no practical CPU offload" in r for r in vllm.reasons)


def test_concurrent_safetensors_prefers_vllm():
    recs = recommend(nvidia(vram=81920, free=80000), model(size_gib=40, moe=False),
                     "safetensors", "server", 16, 8192)
    assert recs[0].engine.id == "vllm"
    assert recs[0].verdict == "recommended"


def test_apple_prefers_mlx():
    recs = recommend(apple(), model(size_gib=8, moe=False), "mlx", "chat", 1, 8192)
    assert recs[0].engine.id == "mlx"
    assert any("unified memory" in r for r in recs[0].reasons)


def test_safetensors_chat_prefers_native_engine():
    recs = recommend(nvidia(vram=81920, free=80000), model(size_gib=40, moe=False),
                     "safetensors", "chat", 1, 8192)
    assert recs[0].engine.id == "vllm"


def test_cpu_only_prefers_llamacpp():
    recs = recommend(cpu(), model(size_gib=4, moe=False), "gguf", "chat", 1, 8192)
    assert recs[0].engine.id == "llamacpp"
    vllm = next(r for r in recs if r.engine.id == "vllm")
    assert vllm.verdict == "not compatible"


def test_inkling_surfaces_ninfer_for_conversion():
    recs = recommend(nvidia(), model(size_gib=11, arch="inkling2_loop"), "gguf", "chat", 1, 65536)
    ninfer = next(r for r in recs if r.engine.id == "ninfer")
    assert ninfer.verdict != "not compatible"
    assert any("Inkling" in r for r in ninfer.reasons)
    assert any(".ninfer" in r for r in ninfer.reasons)


def test_unknown_format_is_inferred_from_path():
    assert format_of("x.gguf") == "gguf"
    assert format_of("/models/x/model.safetensors") == "safetensors"
    assert format_of("/models/x/model.ninfer") == "ninfer"
    assert format_of(None) is None


def test_doctor_json_from_cli(monkeypatch, capsys):
    monkeypatch.setattr(cli, "detect", lambda vram=0, disk_path="": nvidia())
    rc = cli.main(["doctor", "--json"])
    out = capsys.readouterr().out
    data = json.loads(out)
    assert rc == 0
    assert data["hardware"]["gpu_vendor"] == "nvidia"
    assert data["hardware"]["compute_cap"] == "12.0"
    assert data["hardware"]["capacity_mib"] == 16384 - 512


def test_engines_json_from_cli(tmp_path, monkeypatch, capsys):
    path = llama_gguf(tmp_path / "m.gguf", layers=24, moe=True)
    monkeypatch.setattr(cli, "detect", lambda vram=0, disk_path="": nvidia())
    rc = cli.main(["engines", "--model", str(path), "--json"])
    out = capsys.readouterr().out
    data = json.loads(out)
    assert rc == 0
    assert data["recommendations"][0]["id"] == "llamacpp"
    assert data["model"]["format"] == "gguf"
