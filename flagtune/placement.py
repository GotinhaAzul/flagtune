"""Find the MoE offload frontier with load-only probes.

Arithmetic narrows the `-ncmoe` neighbourhood, but it cannot predict the
engine's real KV allocation or the per-architecture attention layout. The
loader can: a config either allocates its buffers at the target context or it
does not. This phase probes a small ladder of (ncmoe, ubatch) pairs, keeps the
lowest ncmoe that loads with headroom for each ubatch, and hands only those to
the throughput search.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from .context import ProbeResult, probe
from .gguf import ModelInfo
from .hardware import Hardware
from .planner import Candidate, Plan


@dataclass
class PlacementRow:
    ncmoe: int
    ubatch: int
    ok: bool
    vram_free_mib: int = 0
    load_s: float = 0.0
    error: str = ""


def needs_probe(model: ModelInfo, hw: Hardware, plan: Plan) -> bool:
    return bool(hw.has_gpu and model.is_moe and not plan.fits_full)


def ladder(plan: Plan, layers: int = 0) -> tuple:
    """(ncmoe values ascending, ubatch values descending).

    Adds quarter points of the model to the plan's own ladder: the planner caps
    its candidate list, and the true frontier can sit below the cap.
    """
    ncmoe = {c.ncmoe for c in plan.candidates}
    if layers > 0:
        ncmoe |= {max(1, layers // 4), max(1, layers // 2), max(1, layers * 3 // 4)}
    ubatch = sorted({c.ubatch for c in plan.candidates}, reverse=True)
    return sorted(ncmoe), ubatch


def _cand(template: Candidate, ncmoe: int, ubatch: int) -> Candidate:
    return Candidate(
        ngl=template.ngl,
        ncmoe=ncmoe,
        threads=template.threads,
        batch=ubatch,
        ubatch=ubatch,
        ctk=template.ctk,
        ctv=template.ctv,
        fa=template.fa,
    )


def find_frontier(
    model_path: str,
    context: int,
    template: Candidate,
    ncmoe_values: List[int],
    ubatch_values: List[int],
    headroom_mib: int,
    bin_dir: Optional[str] = None,
    server_args: Optional[List[str]] = None,
    max_probes: int = 8,
    budget_s: float = 120.0,
    timeout: int = 180,
    progress: Optional[Callable[[str], None]] = None,
    probe_fn: Callable[..., ProbeResult] = probe,
) -> List[PlacementRow]:
    say = progress or (lambda _msg: None)
    rows: List[PlacementRow] = []
    probes = 0
    start = time.monotonic()

    def try_one(ncmoe: int, ubatch: int) -> PlacementRow:
        nonlocal probes
        cand = _cand(template, ncmoe, ubatch)
        say("probe    ncmoe=%d ub=%d" % (ncmoe, ubatch))
        res = probe_fn(
            model_path,
            cand,
            context,
            timeout=timeout,
            bin_dir=bin_dir,
            server_args=server_args,
        )
        probes += 1
        ok = res.ok and (res.vram_free_mib == 0 or res.vram_free_mib >= headroom_mib)
        if res.ok and not ok:
            error = "loaded with %d MiB free, below the %d MiB target" % (
                res.vram_free_mib,
                headroom_mib,
            )
        else:
            error = "" if res.ok else res.error
        row = PlacementRow(
            ncmoe=ncmoe,
            ubatch=ubatch,
            ok=ok,
            vram_free_mib=res.vram_free_mib,
            load_s=res.load_s,
            error=error,
        )
        rows.append(row)
        if ok:
            say("  -> fits, %d MiB free (%.1fs)" % (row.vram_free_mib, row.load_s))
        else:
            say("  -> %s" % (error or "failed"))
        return row

    for ub in ubatch_values:
        frontier = None
        for ncmoe in ncmoe_values:
            if probes >= max_probes or time.monotonic() - start >= budget_s:
                break
            row = try_one(ncmoe, ub)
            if row.ok:
                frontier = ncmoe
                break
        if frontier is None:
            continue
        # Walk down to the exact minimum: the ladder is coarse, and one layer
        # of offload is worth real tok/s.
        ncmoe = frontier - 1
        steps = 0
        while ncmoe >= 0 and steps < 3 and probes < max_probes:
            if time.monotonic() - start >= budget_s:
                break
            row = try_one(ncmoe, ub)
            if not row.ok:
                break
            ncmoe -= 1
            steps += 1
        if probes >= max_probes or time.monotonic() - start >= budget_s:
            break

    return rows


def feasible(rows: List[PlacementRow]) -> List[PlacementRow]:
    """Lowest successful ncmoe per ubatch, largest ubatch first."""
    best = {}
    for row in rows:
        if not row.ok:
            continue
        if row.ubatch not in best or row.ncmoe < best[row.ubatch].ncmoe:
            best[row.ubatch] = row
    return sorted(best.values(), key=lambda r: r.ubatch, reverse=True)
