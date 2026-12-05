"""Human report and machine-readable profile."""

from __future__ import annotations

import json
import os
from typing import List, Optional

from .gguf import ModelInfo
from .hardware import Hardware
from .planner import Candidate, Plan
from .presets import Preset
from .search import Measurement, Outcome

VERSION = "0.1.0"


def server_command(
    model_path: str, cand: Candidate, context: int, extra_args: Optional[List[str]] = None
) -> List[str]:
    cmd = [
        "llama-server",
        "-m",
        model_path,
        "-c",
        str(context),
        "-ngl",
        str(cand.ngl),
        "-t",
        str(cand.threads),
        "-b",
        str(cand.batch),
        "-ub",
        str(cand.ubatch),
        "-ctk",
        cand.ctk,
        "-ctv",
        cand.ctv,
        "-fa",
        cand.fa,
    ]
    if cand.ncmoe:
        cmd += ["-ncmoe", str(cand.ncmoe)]
    cmd += list(extra_args or [])
    return cmd


def _fmt_cmd(cmd: List[str]) -> str:
    return " ".join(cmd)


def report(
    model: ModelInfo,
    hw: Hardware,
    preset: Preset,
    plan: Plan,
    outcome: Outcome,
    probe=None,
    final_cand: Optional[Candidate] = None,
    final_context: Optional[int] = None,
    extra_args: Optional[List[str]] = None,
    placement=None,
) -> str:
    lines: List[str] = []
    lines.append("flagtune %s — %s" % (VERSION, os.path.basename(model.path)))
    lines.append("preset   %s: %s" % (preset.name, preset.tagline))
    lines.append("hardware %s" % hw.summary())
    lines.append("model    %s" % model.summary())
    lines.append(
        "plan     %d candidate(s), ctx %d, KV %.0f MiB%s, weights %.0f MiB%s, %s"
        % (
            len(plan.candidates),
            plan.context,
            plan.kv_mib,
            "",
            plan.weights_mib,
            (" (%.0f offloaded by -ot)" % plan.overridden_mib) if plan.overridden_mib else "",
            "fits in VRAM" if plan.fits_full else "partial placement",
        )
    )
    if plan.note:
        lines.append("note     %s" % plan.note)
    if placement:
        lines.append("placement (load probe at %d)" % plan.context)
        for row in placement:
            if row.ok:
                status = "fits, %d MiB free (%.1fs)" % (row.vram_free_mib, row.load_s)
            else:
                status = row.error or "failed"
            lines.append("  ncmoe=%-3d ub=%-4d %s" % (row.ncmoe, row.ubatch, status))
    lines.append("")

    stage1 = [m for m in outcome.measurements if m.stage == "screen"]
    if stage1:
        lines.append("screened (128/32, 1 rep)")
        for m in sorted(stage1, key=lambda x: x.score, reverse=True):
            if m.ok:
                lines.append(
                    "  %-42s tg %6.1f  pp %6.0f  %.1fs"
                    % (m.cand.label(), m.tg, m.pp, m.wall_s)
                )
            else:
                lines.append("  %-42s rejected: %s" % (m.cand.label(), m.error.splitlines()[0]))
        lines.append("")

    stage2 = [m for m in outcome.measurements if m.stage == "confirm"]
    if stage2:
        lines.append("confirmed (512/128, 3 reps)")
        for m in sorted(stage2, key=lambda x: x.score, reverse=True):
            if m.ok:
                lines.append(
                    "  %-42s tg %6.1f ± %4.1f  pp %6.0f ± %4.0f"
                    % (m.cand.label(), m.tg, m.tg_std, m.pp, m.pp_std)
                )
            else:
                lines.append("  %-42s rejected: %s" % (m.cand.label(), m.error.splitlines()[0]))
        lines.append("")

    if outcome.best is None:
        lines.append("no configuration loaded successfully — nothing to recommend")
        return "\n".join(lines)

    best = outcome.best
    cand = final_cand or best.cand
    ctx = final_context if final_context is not None else plan.context
    lines.append("best     %s" % cand.label())
    lines.append(
        "         decode %6.1f ± %.1f tok/s   prefill %6.0f tok/s"
        % (best.tg, best.tg_std, best.pp)
    )
    if outcome.runner_up is not None and outcome.runner_up.score > 0:
        gap = (best.score - outcome.runner_up.score) / best.score * 100.0
        lines.append(
            "         runner-up within %.1f%% — %s"
            % (abs(gap), "plateau" if outcome.plateau else "clear winner")
        )
    if final_cand is not None and final_cand.label() != best.cand.label():
        lines.append(
            "         measurements are for %s; load-checked with %s"
            % (best.cand.label(), final_cand.label())
        )
    lines.append(
        "         stopped: %s · %.0fs · %d screened, %d confirmed"
        % (outcome.stopped, outcome.elapsed_s, outcome.screened, outcome.confirmed)
    )

    if probe is not None:
        if probe.ok:
            lines.append(
                "context  %d validated in %.1fs, %d MiB VRAM free after load (target %d)"
                % (ctx, probe.load_s, probe.vram_free_mib, preset.headroom_mib)
            )
            if probe.vram_free_mib and probe.vram_free_mib < preset.headroom_mib:
                lines.append(
                    "         WARNING: below the preset's %d MiB headroom" % preset.headroom_mib
                )
        else:
            lines.append(
                "context  NOT validated (%s); the config may fail to load at %d"
                % (probe.error, ctx)
            )
            if probe.log_tail:
                lines.append("         " + probe.log_tail.strip().splitlines()[-1][:160])

    lines.append("")
    lines.append("run it:")
    lines.append("  " + _fmt_cmd(server_command(model.path, cand, ctx, extra_args)))
    return "\n".join(lines)


def as_json(
    model: ModelInfo,
    hw: Hardware,
    preset: Preset,
    plan: Plan,
    outcome: Outcome,
    probe=None,
    final_cand: Optional[Candidate] = None,
    final_context: Optional[int] = None,
    extra_args: Optional[List[str]] = None,
    placement=None,
) -> dict:
    best = outcome.best
    cand = final_cand or (best.cand if best else plan.candidates[0])
    ctx = final_context if final_context is not None else plan.context
    return {
        "tool": "flagtune",
        "version": VERSION,
        "model": {
            "path": model.path,
            "arch": model.arch,
            "layers": model.block_count,
            "context_length": model.context_length,
            "size_bytes": model.size_bytes,
            "moe": model.is_moe,
        },
        "hardware": {
            "gpu": hw.gpu_name,
            "vram_total_mib": hw.vram_total_mib,
            "vram_free_mib": hw.vram_free_mib,
            "cpu_physical": hw.cpu_physical,
            "ram_total_mib": hw.ram_total_mib,
            "backend": hw.backend,
        },
        "preset": {
            "name": preset.name,
            "kv_types": list(preset.kv_types),
            "context_target": preset.context,
            "headroom_mib": preset.headroom_mib,
        },
        "plan": {
            "context": plan.context,
            "kv_mib": round(plan.kv_mib, 1),
            "fits_full": plan.fits_full,
            "candidates": [
                {
                    "ngl": c.ngl,
                    "ncmoe": c.ncmoe,
                    "threads": c.threads,
                    "batch": c.batch,
                    "ubatch": c.ubatch,
                    "ctk": c.ctk,
                    "ctv": c.ctv,
                    "fa": c.fa,
                }
                for c in plan.candidates
            ],
        },
        "result": {
            "context": ctx,
            "flags": {
                "ngl": cand.ngl,
                "ncmoe": cand.ncmoe,
                "threads": cand.threads,
                "batch": cand.batch,
                "ubatch": cand.ubatch,
                "ctk": cand.ctk,
                "ctv": cand.ctv,
                "fa": cand.fa,
            },
            "decode_tok_s": round(best.tg, 2) if best else 0,
            "decode_std": round(best.tg_std, 2) if best else 0,
            "prefill_tok_s": round(best.pp, 1) if best else 0,
            "plateau": outcome.plateau,
            "stopped": outcome.stopped,
            "elapsed_s": round(outcome.elapsed_s, 1),
            "validated": bool(probe.ok) if probe is not None else False,
            "vram_free_after_load_mib": probe.vram_free_mib if probe and probe.ok else None,
            "command": server_command(model.path, cand, ctx, extra_args),
            "extra_args": list(extra_args or []),
        },
        "measurements": [
            {
                "stage": m.stage,
                "config": m.cand.label(),
                "tg": round(m.tg, 2),
                "pp": round(m.pp, 1),
                "tg_std": round(m.tg_std, 2),
                "pp_std": round(m.pp_std, 1),
                "score": round(m.score, 4),
                "wall_s": round(m.wall_s, 2),
                "ok": m.ok,
                "error": m.error.splitlines()[0] if m.error else "",
            }
            for m in outcome.measurements
        ],
        "placement": [
            {
                "ncmoe": r.ncmoe,
                "ubatch": r.ubatch,
                "ok": r.ok,
                "vram_free_mib": r.vram_free_mib,
                "load_s": round(r.load_s, 2),
                "error": r.error,
            }
            for r in (placement or [])
        ],
    }


def write_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
