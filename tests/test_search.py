from __future__ import annotations

from fasttune.engine import FakeEngine
from fasttune.planner import Candidate
from fasttune.presets import get
from fasttune.search import tune


def cand(ub, ncmoe=0):
    return Candidate(33, ncmoe, 6, ub, ub, "q8_0", "q8_0", "on")


def tg(c, p, n):
    return 100.0 - abs(c.ubatch - 1024) / 50.0 - c.ncmoe * 0.5


def pp(c, p, n):
    return 500.0 + c.ubatch / 20.0


def test_finds_the_ubatch_that_maximizes_the_preset_score():
    engine = FakeEngine(tg, pp)
    out = tune(engine, "/m", [cand(512), cand(1024), cand(2048)], get("balanced"), budget_s=60)
    assert out.best is not None
    assert out.best.cand.ubatch == 1024
    assert out.confirmed >= 1


def test_oom_candidate_is_rejected_and_search_continues():
    engine = FakeEngine(tg, pp, fail={cand(2048).label()})
    out = tune(engine, "/m", [cand(512), cand(1024), cand(2048)], get("balanced"), budget_s=60)
    assert out.best is not None
    assert out.best.cand.ubatch == 1024
    rejected = [m for m in out.measurements if not m.ok]
    assert rejected and "simulated" in rejected[0].error


def test_budget_stops_before_confirmation():
    class StepClock:
        def __init__(self, step=10.0):
            self.t = 0.0
            self.step = step

        def __call__(self):
            self.t += self.step
            return self.t

    engine = FakeEngine(tg, pp)
    out = tune(engine, "/m", [cand(512), cand(1024), cand(2048)], get("balanced"),
               budget_s=15, clock=StepClock())
    assert out.stopped == "budget"
    assert out.best is not None


def test_flat_surface_is_a_plateau_and_screens_only_a_few():
    flat = FakeEngine(lambda c, p, n: 50.0, lambda c, p, n: 500.0)
    cands = [cand(ub) for ub in (128, 256, 512, 1024, 2048)]
    out = tune(flat, "/m", cands, get("balanced"), budget_s=60)
    assert out.stopped == "plateau"
    assert out.plateau
    assert out.screened < len(cands) + 1


def test_no_valid_candidate_reports_none():
    everything = {c.label() for c in [cand(512), cand(1024)]}
    engine = FakeEngine(tg, pp, fail=everything)
    out = tune(engine, "/m", [cand(512), cand(1024)], get("balanced"), budget_s=60)
    assert out.best is None
    assert out.stopped == "no-valid"
