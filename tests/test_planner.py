from __future__ import annotations

import pytest

from flagtune.gguf import ModelInfo
from flagtune.hardware import Hardware
from flagtune.planner import PlanError, build, fit_context
from flagtune.presets import get


def make_model(layers=32, size_gib=8.0, moe=False, ctx=131072, arch="llama"):
    metadata = {}
    if arch == "inkling2_loop":
        metadata = {
            "inkling2_loop.loop.count": 3,
            "inkling2_loop.loop.start": 6,
            "inkling2_loop.loop.end": 18,
        }
    return ModelInfo(
        path="/fake/model.gguf",
        size_bytes=int(size_gib * (1024 ** 3)),
        arch=arch,
        block_count=layers,
        context_length=ctx,
        embedding_length=4096,
        head_count=32,
        head_count_kv=[8] * layers,
        key_length=128,
        value_length=128,
        expert_count=128 if moe else 0,
        expert_used_count=8 if moe else 0,
        metadata=metadata,
    )


HW = Hardware(
    gpu_name="test gpu",
    vram_total_mib=16384,
    vram_free_mib=15000,
    cpu_physical=6,
    cpu_logical=12,
    ram_total_mib=32768,
    ram_available_mib=30000,
    backend="cuda",
)


def test_dense_fitting_model_uses_full_offload_and_three_ubatches():
    m = make_model()
    plan = build(m, HW, get("balanced"), 32768)
    assert plan.fits_full
    assert {c.ngl for c in plan.candidates} == {33}
    assert {c.ubatch for c in plan.candidates} == {512, 1024, 2048}
    assert all(c.ncmoe == 0 for c in plan.candidates)


def test_dense_too_large_is_refused_by_balanced():
    m = make_model(size_gib=14)
    with pytest.raises(PlanError):
        build(m, HW, get("balanced"), 32768)


def test_dense_too_large_is_partial_under_fastest():
    m = make_model(size_gib=14)
    plan = build(m, HW, get("fastest"), 8192)
    assert not plan.fits_full
    assert plan.candidates
    assert all(c.ngl < 33 for c in plan.candidates)


def test_moe_overflow_gets_an_expert_ladder():
    m = make_model(layers=40, size_gib=20, moe=True)
    plan = build(m, HW, get("balanced"), 32768)
    assert not plan.fits_full
    assert {c.ngl for c in plan.candidates} == {41}
    ncmoe = {c.ncmoe for c in plan.candidates}
    assert len(ncmoe) >= 2
    assert all(1 <= v <= 40 for v in ncmoe)


def test_quality_context_is_the_largest_that_fits():
    m = make_model()
    ctx = fit_context(m, HW, get("quality"), None)
    assert 70000 < ctx <= 131072


def test_balanced_aims_for_64k_and_steps_down_when_it_does_not_fit():
    roomy = make_model(ctx=131072)
    assert fit_context(roomy, HW, get("balanced"), None) == 65536
    tight = make_model(ctx=131072, size_gib=13)
    ctx = fit_context(tight, HW, get("balanced"), None)
    assert 2048 <= ctx < 65536


def test_moe_quality_context_stays_at_the_long_context_tier():
    m = make_model(layers=40, size_gib=30, moe=True)
    ctx = fit_context(m, HW, get("quality"), None)
    assert ctx == 131072


def test_overrides_drive_a_looped_moe_past_its_physical_layer_count():
    m = make_model(layers=24, size_gib=11.66, moe=True, arch="inkling2_loop")
    plan = build(
        m, HW, get("balanced"), 65536,
        ncmoe_override=[0, 18, 24, 48],
        ubatch_override=[128, 256],
        threads_override=4,
    )
    assert {c.ngl for c in plan.candidates} == {49}
    assert {c.ncmoe for c in plan.candidates} == {0, 18, 24, 48}
    assert {c.ubatch for c in plan.candidates} == {128, 256}
    assert all(c.threads == 4 for c in plan.candidates)


def test_override_tensor_is_subtracted_from_the_fit_math():
    m = make_model(size_gib=14)
    m.tensor_sizes = {"per_layer_token_embd.weight": 8 * (1024 ** 3)}
    with pytest.raises(PlanError):
        build(m, HW, get("balanced"), 32768)
    plan = build(m, HW, get("balanced"), 32768,
                 override_tensor=["per_layer_token_embd=CPU"])
    assert plan.overridden_mib == 8 * 1024
    assert plan.fits_full


def test_explicit_context_is_clamped_to_native():
    m = make_model()
    assert fit_context(m, HW, get("balanced"), 999999) == 131072
    assert fit_context(m, HW, get("balanced"), 4096) == 4096
