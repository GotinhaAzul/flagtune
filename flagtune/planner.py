"""Turn model metadata + hardware + preset into a small set of candidates.

The planner is where "fast" comes from: most of the flag space is decided by
arithmetic before anything loads, so the benchmark only has to settle the few
axes that actually interact with this machine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional

from .gguf import ModelInfo
from .hardware import Hardware
from .presets import Preset

# CUDA context, compute buffers and allocator slack, in MiB. Deliberately
# generous: a config that loads with 200 MiB to spare is a coin flip later.
OVERHEAD_MIB = 768

MIN_CONTEXT = 2048


class PlanError(Exception):
    pass


@dataclass(frozen=True)
class Candidate:
    ngl: int
    ncmoe: int
    threads: int
    batch: int
    ubatch: int
    ctk: str
    ctv: str
    fa: str

    def label(self) -> str:
        parts = ["ngl=%d" % self.ngl]
        if self.ncmoe:
            parts.append("ncmoe=%d" % self.ncmoe)
        parts.append("ub=%d" % self.ubatch)
        parts.append("kv=%s" % self.ctk)
        if self.fa != "auto":
            parts.append("fa=%s" % self.fa)
        return " ".join(parts)


@dataclass
class Plan:
    candidates: List[Candidate]
    context: int
    context_wanted: int
    fits_full: bool
    kv_mib: float
    usable_mib: int
    note: str = ""
    weights_mib: float = 0.0
    overridden_mib: float = 0.0


def usable_vram_mib(hw: Hardware, preset: Preset) -> int:
    if not hw.has_gpu:
        return 0
    return max(0, hw.vram_free_mib - preset.headroom_mib - OVERHEAD_MIB)


def fit_context(
    model: ModelInfo,
    hw: Hardware,
    preset: Preset,
    override: Optional[int],
    override_tensor: Optional[List[str]] = None,
) -> int:
    """Largest context to aim for, before any load."""
    native = max(MIN_CONTEXT, model.context_length)
    if override:
        return max(MIN_CONTEXT, min(override, native))
    if preset.context is not None:
        target = max(MIN_CONTEXT, min(preset.context, native))
        if not hw.has_gpu:
            return target
        kv_tok = model.kv_bytes_per_token("q8_0") / (1024.0 * 1024.0)
        if kv_tok <= 0:
            return target
        usable = usable_vram_mib(hw, preset)
        weights = max(0.0, model.weights_mib - model.overridden_mib(override_tensor))
        if model.is_moe and weights > usable:
            # Experts move to the host; the KV cache still gets the card.
            return target
        room = usable - weights
        if room <= 0:
            return MIN_CONTEXT
        fitting = max(MIN_CONTEXT, int(room / kv_tok) // 1024 * 1024)
        return min(target, fitting)
    if not hw.has_gpu:
        return min(native, 8192)
    kv_tok = model.kv_bytes_per_token("q8_0") / (1024.0 * 1024.0)
    usable = usable_vram_mib(hw, preset)
    if kv_tok <= 0:
        return native
    weights = max(0.0, model.weights_mib - model.overridden_mib(override_tensor))
    if model.is_moe and weights > usable:
        # MoE that cannot be fully resident: experts move to the host, so the
        # KV cache can use the card. 128K is the practical long-context tier;
        # the load check walks it down if compute buffers disagree.
        return min(native, 131072)
    ctx = int((usable - weights) / kv_tok)
    ctx = max(MIN_CONTEXT, min(ctx, native))
    return (ctx // 1024) * 1024


def _ncmoe_ladder(model: ModelInfo, deficit_mib: float, weights_mib: float) -> List[int]:
    layers = model.block_count
    per_layer = weights_mib / float(layers + 1)
    estimate = int(math.ceil(max(0.0, deficit_mib) / max(per_layer, 1e-6))) + 1
    raw = [
        estimate,
        estimate + 4,
        estimate + 8,
        max(1, estimate - 6),
        max(1, estimate // 2),
        int(layers * 0.5),
    ]
    out: List[int] = []
    for v in raw:
        v = max(1, min(layers, v))
        if v not in out:
            out.append(v)
    return out[:5]


def _ubatches(model: ModelInfo, hw: Hardware, fits_full: bool, context: int) -> List[int]:
    if not hw.has_gpu:
        return [256, 512]
    if not fits_full or context >= 65536:
        return [128, 256, 512]
    if hw.vram_free_mib - model.weights_mib >= 2048:
        return [512, 1024, 2048]
    return [256, 512, 1024]


def _ngl_options(
    model: ModelInfo,
    hw: Hardware,
    preset: Preset,
    fits_full: bool,
    kv_mib: float,
    weights_mib: float,
) -> List[int]:
    # -ngl counts logical layers on looped architectures (24 blocks, 48 passes),
    # so "all" is layer_slots + 1, not block_count + 1.
    all_layers = model.layer_slots + 1
    if fits_full or not hw.has_gpu:
        return [all_layers if hw.has_gpu else 0]
    if model.is_moe:
        # Keep the whole model on the GPU layer-wise; experts move separately.
        return [all_layers]
    if not preset.allow_partial:
        raise PlanError(
            "model does not fit fully on this GPU at the target context "
            "(needs %.0f MiB, budget %.0f MiB). Use --preset fastest, a smaller "
            "quant, or --context %d."
            % (weights_mib + kv_mib, usable_vram_mib(hw, preset), MIN_CONTEXT)
        )
    per_layer = weights_mib / float(all_layers)
    ngl_max = int((usable_vram_mib(hw, preset) - kv_mib) / max(per_layer, 1e-6))
    ngl_max = max(1, min(all_layers, ngl_max))
    opts = [ngl_max]
    if ngl_max > 2:
        opts.append(max(1, ngl_max - 2))
    return opts


def build(
    model: ModelInfo,
    hw: Hardware,
    preset: Preset,
    context: int,
    kv_types: Optional[Iterable[str]] = None,
    max_candidates: int = 12,
    ncmoe_override: Optional[Iterable[int]] = None,
    ubatch_override: Optional[Iterable[int]] = None,
    threads_override: Optional[int] = None,
    override_tensor: Optional[List[str]] = None,
) -> Plan:
    kv_list = list(kv_types or preset.kv_types)
    overridden = model.overridden_mib(override_tensor)
    weights_mib = max(0.0, model.weights_mib - overridden)
    kv_mib = model.kv_bytes_per_token(kv_list[0]) * context / (1024.0 * 1024.0)
    usable = usable_vram_mib(hw, preset)
    fits_full = hw.has_gpu and (weights_mib + kv_mib) <= usable

    note = ""
    if not hw.has_gpu:
        note = "no GPU detected: tuning CPU only"
    elif not fits_full and not preset.allow_partial and not model.is_moe:
        note = "model exceeds VRAM; partial dense offload is not offered by this preset"

    ngls = _ngl_options(model, hw, preset, fits_full, kv_mib, weights_mib)
    if fits_full or not hw.has_gpu:
        ncmoe_opts = [0]
    elif model.is_moe:
        deficit = weights_mib + kv_mib - usable
        ncmoe_opts = _ncmoe_ladder(model, deficit, weights_mib)
    else:
        ncmoe_opts = [0]

    ubs = _ubatches(model, hw, fits_full, context)
    threads = min(hw.cpu_physical or hw.cpu_logical or 4, 16)
    if not hw.has_gpu:
        threads = max(2, (hw.cpu_physical or hw.cpu_logical or 4) // 2)

    if ncmoe_override is not None:
        ncmoe_opts = sorted({max(0, min(model.layer_slots, int(v))) for v in ncmoe_override})
    if ubatch_override is not None:
        ubs = sorted({max(64, min(8192, int(v))) for v in ubatch_override})
    if threads_override is not None:
        threads = max(1, min(int(threads_override), hw.cpu_logical or int(threads_override)))

    # Order matters when the cap truncates: closest-to-fit placement first,
    # then ubatch, then KV alternatives.
    ordered = []
    for ngl in ngls:
        for ncmoe in ncmoe_opts:
            for ub in ubs:
                for kv in kv_list:
                    fa = "auto" if kv == "f16" else "on"
                    cand = Candidate(
                        ngl=ngl,
                        ncmoe=ncmoe,
                        threads=threads,
                        batch=ub,
                        ubatch=ub,
                        ctk=kv,
                        ctv=kv,
                        fa=fa,
                    )
                    if cand not in ordered:
                        ordered.append(cand)

    if len(ordered) > max_candidates:
        ordered = ordered[:max_candidates]
        note = (note + "; " if note else "") + "candidate set capped at %d" % max_candidates

    if not ordered:
        raise PlanError("no candidate configuration could be built")

    return Plan(
        candidates=ordered,
        context=context,
        context_wanted=context,
        fits_full=fits_full,
        kv_mib=kv_mib,
        usable_mib=usable,
        note=note,
        weights_mib=weights_mib,
        overridden_mib=overridden,
    )
