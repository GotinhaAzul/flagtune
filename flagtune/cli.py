"""Command line entry point."""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional

from . import presets as presets_mod
from .context import validate
from .engine import BenchEngine, EngineError, find_binary
from .gguf import GGUFError, read_model
from .hardware import detect
from .planner import MIN_CONTEXT, PlanError, build, fit_context, usable_vram_mib
from .report import VERSION, as_json, report, write_json
from .search import tune

DEFAULT_BUDGET = 300


def _kv_list(raw: Optional[str]) -> Optional[List[str]]:
    if not raw:
        return None
    out = [p.strip() for p in raw.split(",") if p.strip()]
    return out or None


def _int_list(raw: Optional[str]) -> Optional[List[int]]:
    if not raw:
        return None
    out = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(int(part))
        except ValueError:
            raise argparse.ArgumentTypeError("expected a comma list of integers, got %r" % raw)
    return out or None


def _print_info(model, hw) -> None:
    print("model    %s" % model.path)
    print("format   GGUF · %s · %s" % (model.arch, "MoE" if model.is_moe else "dense"))
    print("layers   %d · native context %d" % (model.block_count, model.context_length))
    print("weights  %.1f GiB" % (model.size_bytes / (1024.0 ** 3)))
    print("hardware %s" % hw.summary())
    print("")
    print("KV cache per token")
    for kv in ("f16", "q8_0", "q4_0"):
        try:
            mib = model.kv_bytes_per_token(kv) / (1024.0 * 1024.0)
        except GGUFError:
            continue
        print("  %-6s %.3f MiB" % (kv, mib))
    print("")
    print("fit at each preset's target")
    for name in ("fastest", "balanced", "quality"):
        p = presets_mod.get(name)
        ctx = fit_context(model, hw, p, None)
        kv_mib = model.kv_bytes_per_token("q8_0") * ctx / (1024.0 * 1024.0)
        need = model.weights_mib + kv_mib
        budget = usable_vram_mib(hw, p) if hw.has_gpu else 0
        if not hw.has_gpu:
            verdict = "CPU only"
        elif need <= budget:
            verdict = "fits (%.0f / %.0f MiB)" % (need, budget)
        elif model.is_moe:
            verdict = "needs expert offload (%.0f / %.0f MiB)" % (need, budget)
        else:
            verdict = "does not fit (%.0f / %.0f MiB)" % (need, budget)
        print("  %-8s ctx %6d  %s" % (name, ctx, verdict))


def _dry_run(model, hw, preset, plan, engine: BenchEngine, budget: int) -> None:
    print("flagtune %s — dry run" % VERSION)
    print("model    %s" % model.summary())
    print("hardware %s" % hw.summary())
    print("preset   %s" % preset.name)
    print("context  %d · KV %.0f MiB · %s" % (
        plan.context, plan.kv_mib, "fits" if plan.fits_full else "partial placement"))
    if plan.note:
        print("note     %s" % plan.note)
    print("budget   %ds" % budget)
    print("")
    print("%d planned candidate(s):" % len(plan.candidates))
    for i, cand in enumerate(plan.candidates, 1):
        cmd = engine.command(model.path, cand, 128, 32, 1, False)
        print("  %2d. %s" % (i, cand.label()))
        print("      " + " ".join(cmd))
    print("")
    print("dry run: nothing was loaded")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="flagtune",
        description="Find the fastest llama.cpp flags for one model on one machine, in minutes.",
    )
    ap.add_argument("--version", action="version", version="flagtune " + VERSION)
    sub = ap.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("tune", "search flags and print a ready llama-server command"),
        ("info", "read model metadata and show the memory arithmetic"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("model", help="path to a .gguf file (first shard if split)")
        p.add_argument("--llama-bin", help="directory with llama-bench/llama-server (or LLAMA_BIN)")
        p.add_argument("--vram-mib", type=int, default=0, help="override detected VRAM")
        if name == "tune":
            p.add_argument("--preset", choices=sorted(presets_mod.PRESETS), default="balanced")
            p.add_argument("--context", type=int, help="context to target, overriding the preset")
            p.add_argument("--kv", help="comma list of cache types, e.g. q8_0,q4_0")
            p.add_argument("--max-seconds", type=int, default=DEFAULT_BUDGET)
            p.add_argument("--max-candidates", type=int, default=12)
            p.add_argument("--json", help="write the profile to this path")
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--no-validate", action="store_true",
                           help="skip the load-only context check")
            p.add_argument("--no-op-offload", action="store_true",
                           help="pass --no-op-offload to every candidate")
            p.add_argument("--override-tensor", action="append", metavar="PATTERN",
                           help="extra -ot pattern, repeated for each rule")
            p.add_argument("--ncmoe-list", type=_int_list,
                           help="comma list of -ncmoe values to try")
            p.add_argument("--ubatch-list", type=_int_list,
                           help="comma list of ubatch values to try")
            p.add_argument("--threads", type=int, help="override the thread count")

    args = ap.parse_args(argv)

    try:
        model = read_model(args.model)
    except (GGUFError, OSError) as e:
        print("flagtune: %s" % e, file=sys.stderr)
        return 2

    hw = detect(args.vram_mib)
    if args.command == "info":
        _print_info(model, hw)
        return 0

    preset = presets_mod.get(args.preset)
    kv = _kv_list(args.kv)
    try:
        ctx = fit_context(model, hw, preset, args.context)
        plan = build(model, hw, preset, ctx, kv_types=kv,
                     max_candidates=max(1, args.max_candidates),
                     ncmoe_override=args.ncmoe_list,
                     ubatch_override=args.ubatch_list,
                     threads_override=args.threads)
    except PlanError as e:
        print("flagtune: %s" % e, file=sys.stderr)
        return 3

    if args.dry_run:
        try:
            engine = BenchEngine(
                args.llama_bin,
                no_op_offload=args.no_op_offload,
                override_tensor=args.override_tensor,
            )
            _dry_run(model, hw, preset, plan, engine, args.max_seconds)
        except EngineError as e:
            print("flagtune: %s" % e, file=sys.stderr)
            return 2
        return 0

    start = time.monotonic()
    try:
        engine = BenchEngine(
            args.llama_bin,
            no_op_offload=args.no_op_offload,
            override_tensor=args.override_tensor,
        )
        engine.capabilities()
    except EngineError as e:
        print("flagtune: %s" % e, file=sys.stderr)
        return 2

    def progress(msg: str) -> None:
        print(msg, flush=True)

    outcome = tune(
        engine,
        model.path,
        plan.candidates,
        preset,
        budget_s=args.max_seconds,
        progress=progress,
    )

    probe = None
    best_cand = outcome.best.cand if outcome.best else None
    final_cand = best_cand
    final_ctx = plan.context
    server_extra: List[str] = []
    if args.no_op_offload:
        server_extra.append("--no-op-offload")
    for pattern in args.override_tensor or []:
        server_extra += ["-ot", pattern]
    if not args.no_validate and best_cand is not None and hw.has_gpu:
        elapsed = time.monotonic() - start
        if elapsed + 20 <= args.max_seconds * 1.25:
            try:
                find_binary(args.llama_bin, "llama-server")
                probe, final_cand, final_ctx = validate(
                    model.path,
                    best_cand,
                    plan.context,
                    preset.headroom_mib,
                    bin_dir=args.llama_bin,
                    server_args=server_extra,
                )
            except EngineError as e:
                print("note: context not validated (%s)" % e, flush=True)
        else:
            print("note: budget spent, context not validated", flush=True)

    text = report(model, hw, preset, plan, outcome, probe, final_cand, final_ctx,
                  extra_args=server_extra)
    print("")
    print(text)
    if args.json:
        write_json(
            args.json,
            as_json(model, hw, preset, plan, outcome, probe, final_cand, final_ctx,
                    extra_args=server_extra),
        )
        print("\nprofile written to %s" % args.json)

    if outcome.best is None:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
