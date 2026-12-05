"""Tuning presets: the three products the tool ships with.

A preset is a policy bundle, not a magic mode: it fixes what may be traded
away (KV precision, context, VRAM headroom) and how throughput is scored.
Quality-affecting choices are constraints, never objectives, so the search can
never "win" by making the model dumber than the user allowed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Preset:
    name: str
    tagline: str
    kv_types: Tuple[str, ...]
    context: Optional[int]  # None = largest that fits
    headroom_mib: int
    weight_tg: float
    weight_pp: float
    allow_partial: bool

    def score(self, tg: float, pp: float, best_tg: float, best_pp: float) -> float:
        """Weighted, scale-free score inside one measurement stage."""
        tg_part = (tg / best_tg) if best_tg > 0 else 0.0
        pp_part = (pp / best_pp) if best_pp > 0 else 0.0
        return self.weight_tg * tg_part + self.weight_pp * pp_part


PRESETS = {
    "fastest": Preset(
        name="fastest",
        tagline="everything for decode speed; KV precision and context may drop",
        kv_types=("q8_0", "q4_0"),
        context=8192,
        headroom_mib=256,
        weight_tg=0.8,
        weight_pp=0.2,
        allow_partial=True,
    ),
    "balanced": Preset(
        name="balanced",
        tagline="q8_0 KV, aim for 64K context, step down only if it does not fit",
        kv_types=("q8_0",),
        context=65536,
        headroom_mib=512,
        weight_tg=0.5,
        weight_pp=0.5,
        allow_partial=False,
    ),
    "quality": Preset(
        name="quality",
        tagline="q8_0 KV, largest context that fits, 1 GiB headroom",
        kv_types=("q8_0",),
        context=None,
        headroom_mib=1024,
        weight_tg=0.3,
        weight_pp=0.7,
        allow_partial=False,
    ),
}


def get(name: str) -> Preset:
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError("unknown preset %r (choose %s)" % (name, ", ".join(PRESETS)))
