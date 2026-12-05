from __future__ import annotations

from flagtune.context import ProbeResult
from flagtune.gguf import ModelInfo
from flagtune.hardware import Hardware
from flagtune.placement import PlacementRow, feasible, find_frontier, ladder, needs_probe
from flagtune.planner import Candidate, Plan

TEMPLATE = Candidate(42, 25, 4, 1024, 1024, "q8_0", "q8_0", "on")


def model(moe=True):
    return ModelInfo(
        path="/fake.gguf", size_bytes=30 * 1024 ** 3, arch="qwen4exp",
        block_count=41, context_length=1048576, embedding_length=2304,
        head_count=24, head_count_kv=[2] * 41, key_length=256, value_length=256,
        expert_count=256 if moe else 0, expert_used_count=8 if moe else 0, metadata={},
    )


def gpu():
    return Hardware(gpu_name="RTX", vram_total_mib=16384, vram_free_mib=15516,
                    backend="cuda", gpu_vendor="nvidia", gpu_count=1)


def plan(fits_full=False, ncmoe=(10, 14, 18, 22), ubatch=(2048, 1024)):
    cands = [Candidate(42, n, 4, u, u, "q8_0", "q8_0", "on")
             for n in ncmoe for u in ubatch]
    return Plan(candidates=cands, context=131072, context_wanted=131072,
                fits_full=fits_full, kv_mib=5576, usable_mib=14236)


def fake_probe(calls, threshold=18, free=968):
    def _probe(model_path, cand, context, timeout=180, bin_dir=None, server_args=None):
        calls.append((cand.ncmoe, cand.ubatch))
        ok = cand.ncmoe >= threshold
        return ProbeResult(ok, context, cand.ubatch,
                           vram_free_mib=free if ok else 0,
                           load_s=1.0, error="" if ok else "OOM")
    return _probe


def test_needs_probe_only_for_partial_moe_on_gpu():
    assert needs_probe(model(), gpu(), plan(fits_full=False))
    assert not needs_probe(model(), gpu(), plan(fits_full=True))
    assert not needs_probe(model(moe=False), gpu(), plan(fits_full=False))
    cpu = Hardware(backend="cpu", vram_total_mib=0)
    assert not needs_probe(model(), cpu, plan(fits_full=False))


def test_ladder_prefers_large_ubatch_and_ascending_ncmoe():
    ncmoe, ub = ladder(plan(ncmoe=(22, 10, 18), ubatch=(1024, 2048)))
    assert ncmoe == [10, 18, 22]
    assert ub == [2048, 1024]
    ncmoe, _ = ladder(plan(ncmoe=(22, 10, 18), ubatch=(1024, 2048)), layers=41)
    assert 10 in ncmoe and 20 in ncmoe and 30 in ncmoe
    assert ncmoe == sorted(ncmoe)


def test_finds_the_lowest_loading_ncmoe_per_ubatch():
    calls = []
    rows = find_frontier(
        "/fake.gguf", 131072, TEMPLATE, [10, 14, 18, 22], [2048, 1024],
        headroom_mib=512, max_probes=8, budget_s=60,
        probe_fn=fake_probe(calls),
    )
    got = {(r.ncmoe, r.ubatch) for r in feasible(rows)}
    assert got == {(18, 2048), (18, 1024)}
    # 10/14 fail, 18 loads, then the descent tries 17 and fails.
    assert calls == [(10, 2048), (14, 2048), (18, 2048), (17, 2048),
                     (10, 1024), (14, 1024), (18, 1024), (17, 1024)]


def test_headroom_target_rejects_a_load_with_too_little_free_vram():
    calls = []
    rows = find_frontier(
        "/fake.gguf", 131072, TEMPLATE, [18], [2048],
        headroom_mib=1024, max_probes=4, budget_s=60,
        probe_fn=fake_probe(calls, threshold=18, free=600),
    )
    assert rows and not rows[0].ok
    assert "below the 1024 MiB target" in rows[0].error
    assert feasible(rows) == []


def test_probe_cap_is_respected():
    calls = []
    rows = find_frontier(
        "/fake.gguf", 131072, TEMPLATE, [10, 12, 14, 16, 18], [2048],
        headroom_mib=512, max_probes=3, budget_s=60,
        probe_fn=fake_probe(calls, threshold=18),
    )
    assert len(calls) == 3
    assert not feasible(rows)
