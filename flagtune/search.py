"""Budgeted two-stage search: screen everything cheap, confirm the winners.

Stage 1 ranks every planned candidate with a small payload (no warmup).
Stage 2 re-measures the top two with llama-bench's normal 512/128 workload and
three repetitions, which is where the standard deviation used for the plateau
decision comes from. Nothing re-runs a rejected candidate without a new reason.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Protocol

from .engine import BenchEngine, BenchError, BenchResult
from .planner import Candidate
from .presets import Preset

SCREEN_PROMPT = 128
SCREEN_GEN = 32
CONFIRM_PROMPT = 512
CONFIRM_GEN = 128
CONFIRM_REPS = 3
PLATEAU_MARGIN = 0.03  # relative score gap below which two configs are a tie
EARLY_STOP_AFTER_STALE = 3


class EngineLike(Protocol):
    def run(
        self,
        model_path: str,
        cand: Candidate,
        n_prompt: int,
        n_gen: int,
        reps: int = 1,
        warmup: bool = False,
        timeout: Optional[int] = None,
    ) -> BenchResult:
        ...


@dataclass
class Measurement:
    cand: Candidate
    stage: str
    tg: float = 0.0
    pp: float = 0.0
    tg_std: float = 0.0
    pp_std: float = 0.0
    wall_s: float = 0.0
    score: float = 0.0
    ok: bool = True
    error: str = ""


@dataclass
class Outcome:
    best: Optional[Measurement]
    measurements: List[Measurement] = field(default_factory=list)
    elapsed_s: float = 0.0
    stopped: str = "done"
    plateau: bool = False
    screened: int = 0
    confirmed: int = 0
    runner_up: Optional[Measurement] = None


def _refs(rows: List[Measurement]) -> tuple:
    valid = [r for r in rows if r.ok and (r.tg > 0 or r.pp > 0)]
    if not valid:
        return 0.0, 0.0
    return max(r.tg for r in valid), max(r.pp for r in valid)


def _score(rows: List[Measurement], ref_tg: float, ref_pp: float, preset: Preset) -> None:
    for r in rows:
        r.score = preset.score(r.tg, r.pp, ref_tg, ref_pp) if r.ok else 0.0


def _confirm_cost(m: Measurement) -> float:
    """Estimate one confirm run from the screened throughput, not its wall time."""
    pp = max(m.pp, 1e-6)
    tg = max(m.tg, 1e-6)
    load = max(0.5, m.wall_s - SCREEN_PROMPT / pp - SCREEN_GEN / tg)
    return max(2.0, load + CONFIRM_PROMPT / pp + CONFIRM_GEN * CONFIRM_REPS / tg)


def tune(
    engine: EngineLike,
    model_path: str,
    candidates: List[Candidate],
    preset: Preset,
    budget_s: float = 300.0,
    progress: Optional[Callable[[str], None]] = None,
    clock: Callable[[], float] = time.monotonic,
) -> Outcome:
    say = progress or (lambda _msg: None)
    start = clock()
    measurements: List[Measurement] = []
    screen_ok: List[Measurement] = []
    ref_tg = ref_pp = 0.0
    best_score = 0.0
    stale = 0
    first_cost = 0.0
    stopped = "done"

    # One tiny pass before screening: the first load pays the disk read, and
    # without this the candidate that happens to run first looks slower than
    # identical ones that follow it from the page cache.
    if len(candidates) > 1:
        say("preload  %s" % candidates[0].label())
        try:
            pre = engine.run(
                model_path,
                candidates[0],
                n_prompt=16,
                n_gen=4,
                reps=1,
                warmup=False,
            )
            first_cost = max(pre.wall_s, 0.05)
            say("  -> page cache warm (%.1fs)" % pre.wall_s)
        except BenchError:
            pass

    # -- stage 1: screen ---------------------------------------------------
    for idx, cand in enumerate(candidates, 1):
        elapsed = clock() - start
        if screen_ok and elapsed >= budget_s * 0.65:
            stopped = "budget"
            break
        if len(screen_ok) >= 4 and stale >= EARLY_STOP_AFTER_STALE:
            stopped = "plateau"
            break
        say("screen %d/%d  %s" % (idx, len(candidates), cand.label()))
        try:
            r = engine.run(
                model_path,
                cand,
                n_prompt=SCREEN_PROMPT,
                n_gen=SCREEN_GEN,
                reps=1,
                warmup=False,
            )
            m = Measurement(cand=cand, stage="screen", tg=r.tg, pp=r.pp,
                            tg_std=r.tg_std, pp_std=r.pp_std, wall_s=r.wall_s)
            screen_ok.append(m)
            if not first_cost:
                first_cost = max(r.wall_s, 0.05)
            if not ref_tg:
                ref_tg, ref_pp = _refs(screen_ok)
            m.score = preset.score(m.tg, m.pp, ref_tg, ref_pp)
            if m.score > best_score * (1.0 + PLATEAU_MARGIN):
                best_score = m.score
                stale = 0
            else:
                best_score = max(best_score, m.score)
                stale += 1
        except BenchError as e:
            m = Measurement(cand=cand, stage="screen", ok=False, error=str(e))
            say("  rejected: %s" % (str(e).splitlines()[0]))
        measurements.append(m)
        if m.ok:
            say("  -> tg %.1f  pp %.0f  (%.1fs)" % (m.tg, m.pp, m.wall_s))
        else:
            say("  -> no result")

    screened = len(screen_ok)
    say("screened %d candidate(s) in %.0fs" % (screened, clock() - start))
    if not screen_ok:
        return Outcome(best=None, measurements=measurements,
                       elapsed_s=clock() - start, stopped="no-valid")

    ranked = sorted(screen_ok, key=lambda m: m.score, reverse=True)

    # -- stage 2: confirm top two -----------------------------------------
    confirmed: List[Measurement] = []
    for cand_m in ranked[:2]:
        elapsed = clock() - start
        cost = _confirm_cost(cand_m)
        if elapsed + cost > budget_s * 0.95:
            stopped = "budget"
            break
        say("confirm  %s" % cand_m.cand.label())
        try:
            r = engine.run(
                model_path,
                cand_m.cand,
                n_prompt=CONFIRM_PROMPT,
                n_gen=CONFIRM_GEN,
                reps=CONFIRM_REPS,
                warmup=True,
            )
            cm = Measurement(cand=cand_m.cand, stage="confirm", tg=r.tg, pp=r.pp,
                             tg_std=r.tg_std, pp_std=r.pp_std, wall_s=r.wall_s)
            confirmed.append(cm)
            measurements.append(cm)
            say("  -> tg %.1f ± %.1f  pp %.0f ± %.0f"
                % (cm.tg, cm.tg_std, cm.pp, cm.pp_std))
        except BenchError as e:
            measurements.append(
                Measurement(cand=cand_m.cand, stage="confirm", ok=False, error=str(e))
            )
            say("  rejected: %s" % (str(e).splitlines()[0]))

    if confirmed:
        ctg, cpp = _refs(confirmed)
        _score(confirmed, ctg, cpp, preset)
        confirmed.sort(key=lambda m: m.score, reverse=True)
        best = confirmed[0]
        runner = confirmed[1] if len(confirmed) > 1 else None
        plateau = False
        if runner is not None and best.score > 0:
            plateau = ((best.score - runner.score) / best.score) < PLATEAU_MARGIN
    else:
        best = ranked[0]
        runner = ranked[1] if len(ranked) > 1 else None
        plateau = stopped == "plateau"
        if runner is not None and best.score > 0:
            plateau = ((best.score - runner.score) / best.score) < PLATEAU_MARGIN

    if stopped == "done" and plateau:
        stopped = "plateau"

    return Outcome(
        best=best,
        measurements=measurements,
        elapsed_s=clock() - start,
        stopped=stopped,
        plateau=plateau,
        screened=screened,
        confirmed=len(confirmed),
        runner_up=runner,
    )
