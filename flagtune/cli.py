"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from . import placement
from . import presets as presets_mod
from . import catalog as catalog_mod
from . import install as install_mod
from . import local as local_mod
from . import serve as serve_mod
from .context import ProbeResult, validate
from .engines import format_of, recommend
from .engine import BenchEngine, EngineError, find_binary
from .gguf import GGUFError, ModelInfo, read_model
from .hardware import Hardware, detect
from .planner import MIN_CONTEXT, Candidate, PlanError, build, fit_context, usable_vram_mib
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


def _hw_dict(hw: Hardware) -> dict:
    return {
        "os": hw.os_name,
        "cpu_physical": hw.cpu_physical,
        "cpu_logical": hw.cpu_logical,
        "cpu_flags": [f for f in hw.cpu_flags if f in ("avx2", "avx512f", "amx_bf16", "amx_int8")],
        "avx512": hw.has_avx512,
        "amx": hw.has_amx,
        "ram_total_mib": hw.ram_total_mib,
        "ram_available_mib": hw.ram_available_mib,
        "gpu_name": hw.gpu_name,
        "gpu_vendor": hw.gpu_vendor,
        "gpu_count": hw.gpu_count,
        "vram_total_mib": hw.vram_total_mib,
        "vram_free_mib": hw.vram_free_mib,
        "compute_cap": hw.compute_cap,
        "driver": hw.driver,
        "unified_memory": hw.unified_memory,
        "capacity_mib": hw.capacity_mib,
        "backends": hw.backends,
        "disk_free_gib": round(hw.disk_free_gib, 1),
    }


def _doctor(hw: Hardware) -> None:
    print("platform  %s" % (hw.os_name or "unknown"))
    print(
        "cpu       %d cores / %d threads — %s"
        % (
            hw.cpu_physical,
            hw.cpu_logical,
            ", ".join(
                f for f in ("avx2", "avx512f", "amx_bf16", "amx_int8") if f in hw.cpu_flags
            )
            or "baseline",
        )
    )
    print("ram       %.1f GiB total, %.1f GiB available"
          % (hw.ram_total_mib / 1024.0, hw.ram_available_mib / 1024.0))
    if hw.has_gpu:
        print("gpu       %s" % hw.gpu_name)
        extra = []
        if hw.compute_cap:
            extra.append("sm_%s" % hw.compute_cap.replace(".", ""))
        if hw.driver:
            extra.append("driver %s" % hw.driver)
        print(
            "          %d MiB total, %d MiB free%s"
            % (hw.vram_total_mib, hw.vram_free_mib, (" · " + " · ".join(extra)) if extra else "")
        )
    else:
        print("gpu       none detected")
    print("backends  %s" % (", ".join(hw.backends) or "cpu"))
    print("disk      %.0f GiB free" % hw.disk_free_gib)


def _synthetic_model(size_gib: float, context: int, path: str) -> ModelInfo:
    return ModelInfo(
        path=path,
        size_bytes=int(size_gib * (1024 ** 3)),
        arch="unknown",
        block_count=0,
        context_length=context,
        embedding_length=0,
        head_count=0,
        head_count_kv=[],
        key_length=0,
        value_length=0,
        expert_count=0,
        expert_used_count=0,
        metadata={},
    )


def _print_engines(hw, model, fmt, recs, workload, concurrency, context) -> None:
    print("hardware  %s" % hw.summary())
    if model is not None:
        print("model     %.1f GiB%s, context %d"
              % (model.weights_mib / 1024.0, (" " + fmt.upper()) if fmt else "", context))
    print("workload  %s, concurrency %d" % (workload, concurrency))
    print("")
    shown = 0
    for rec in recs:
        if rec.verdict == "not compatible":
            continue
        print("  %-2d %-20s %-13s %s"
              % (shown + 1, rec.engine.name, rec.verdict, "; ".join(rec.reasons)))
        shown += 1
        if shown >= 5:
            break
    bad = [r for r in recs if r.verdict == "not compatible"]
    if bad:
        print("\nnot compatible")
        for rec in bad:
            print("     %-20s %s" % (rec.engine.name, "; ".join(rec.reasons)))


def _print_info(model, hw) -> None:
    print("model    %s" % model.path)
    print("format   GGUF · %s · %s" % (model.arch, "MoE" if model.is_moe else "dense"))
    print("layers   %d physical%s · native context %d"
          % (model.block_count,
             (" / %d passes" % model.logical_layers) if model.logical_layers != model.block_count else "",
             model.context_length))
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
    print("context  %d · KV %.0f MiB · weights %.0f MiB%s · %s" % (
        plan.context, plan.kv_mib, plan.weights_mib,
        (" (%.0f offloaded)" % plan.overridden_mib) if plan.overridden_mib else "",
        "fits" if plan.fits_full else "partial placement"))
    if placement.needs_probe(model, hw, plan):
        ncmoe, ubs = placement.ladder(plan, model.block_count)
        print("probe    would try ncmoe=%s × ub=%s" % (
            ",".join(str(v) for v in ncmoe), ",".join(str(v) for v in ubs)))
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


def _fit_dict(fit) -> dict:
    return {
        "id": fit.model.id,
        "name": fit.model.name,
        "repo": fit.model.repo,
        "quant": fit.quant,
        "download_gb": fit.model.quants.get(fit.quant),
        "status": fit.status,
        "context": fit.context,
        "max_ctx": fit.max_ctx,
        "weights_gib": round(fit.weights_mib / 1024.0, 2),
        "kv_gib": round(fit.kv_mib / 1024.0, 2),
        "total_gib": round(fit.total_mib / 1024.0, 2),
        "host_gib": round(fit.host_mib / 1024.0, 2),
        "tier": fit.model.tiers.get("chat", 0),
        "license": fit.model.license,
        "modalities": fit.model.modalities,
        "evidence": fit.model.evidence,
        "reason": fit.reason,
    }


def _pick(args) -> int:
    try:
        models = catalog_mod.load(args.catalog)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print("flagtune: catalog: %s" % e, file=sys.stderr)
        return 2
    hw = detect(args.vram_mib)
    vram = args.vram_mib or hw.vram_total_mib
    ram = args.ram_mib or hw.ram_total_mib
    unified = args.unified or hw.unified_memory
    try:
        fit, kind, rung = catalog_mod.pick_tier(models, vram, ram, unified)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print("flagtune: tiers: %s" % e, file=sys.stderr)
        return 2
    if fit is None:
        fit = catalog_mod.pick_model(models, vram, ram, 32768, unified)
        kind, rung = "fallback", None
    if fit is None:
        print("flagtune: nothing in the catalog fits this machine safely", file=sys.stderr)
        return 3
    if args.context:
        fit = catalog_mod.fit_model(fit.model, fit.quant, vram, ram, args.context, unified)

    if args.json:
        print(json.dumps({
            "hardware": _hw_dict(hw),
            "vram_mib": vram,
            "ram_mib": ram,
            "unified": unified,
            "tier": {"kind": kind, "rung": rung} if rung else None,
            "one": _fit_dict(fit),
        }, indent=2))
        return 0

    label = {"full": "full GPU", "partial": "offload", "cpu": "CPU",
             "no": "tight"}[fit.status]
    grade = catalog_mod.TIER_NAMES.get(fit.model.tiers.get("chat", 0), "-")
    print("one model for this machine")
    print("  %s · %s" % (fit.model.name, fit.quant))
    if rung:
        if kind == "ram":
            budget = "RAM %d GB" % rung["ram_gb"]
        elif kind == "vram":
            budget = "VRAM %d GB" % rung["vram_gb"]
        else:
            budget = "%d GB VRAM + %d GB RAM" % (rung["vram_gb"], rung["ram_gb"])
        print("  tier: %s" % budget)
    print("  %.1f GB download · %dK target · %s · up to %dK" % (
        fit.model.quants[fit.quant], fit.context // 1024, label, fit.max_ctx // 1024))
    if fit.model.repo:
        print("  %s · %s · %s" % (
            fit.model.repo, fit.model.license, ", ".join(fit.model.modalities)))
    extra = ""
    if fit.status == "partial":
        extra = ", %.1f GiB on the host" % (fit.host_mib / 1024.0)
    print("  why: chat tier %s, %s%s" % (grade, fit.reason, extra))
    if fit.model.evidence:
        print("  measured: %s" % fit.model.evidence)
    if fit.model.notes:
        print("  note: %s" % fit.model.notes)
    if fit.status == "no":
        print("  warning: the arithmetic is tight; expect mmap/swap to carry it")
    print("")
    print("next: download the GGUF, then `flagtune tune <model.gguf> --llama-bin DIR`")
    return 0


def _tiers(args) -> int:
    try:
        models = catalog_mod.load(args.catalog)
        tiers = catalog_mod.load_tiers()
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print("flagtune: tiers: %s" % e, file=sys.stderr)
        return 2
    print(catalog_mod.tiers_text(tiers, models))
    return 0


def _tune_command(model, model_path: Path, context: int, args, profile: Path) -> List[str]:
    cmd = [sys.executable, "-m", "flagtune", "tune", str(model_path), "--preset", args.preset]
    if context:  # own models leave the context to the preset
        cmd += ["--context", str(context)]
    cmd += ["--max-seconds", str(args.max_seconds), "--json", str(profile)]
    if args.llama_bin:
        cmd += ["--llama-bin", args.llama_bin]
    cmd += list(model.tune_args)
    return cmd


def _models_dir(args) -> Path:
    return Path(args.dir).expanduser() if getattr(args, "dir", None) else install_mod.DEFAULT_DIR


def _api_key(args) -> str:
    return (getattr(args, "api_key", None) or os.environ.get("FLAGTUNE_API_KEY", "")).strip()


def _serve(args) -> int:
    try:
        return serve_mod.run(
            model=args.model,
            profile_path=args.profile,
            bin_dir=args.llama_bin,
            host=args.host,
            port=args.port,
            backend_port=args.backend_port,
            context=args.context or None,
            startup_timeout=args.startup_timeout,
            dry_run=args.dry_run,
            api_key=_api_key(args),
            api_only=args.api_only,
            models_dir=_models_dir(args),
            autoload=not args.no_autoload,
        )
    except (serve_mod.ServeError, EngineError) as e:
        print("flagtune: serve: %s" % e, file=sys.stderr)
        return 2


def _list(args) -> int:
    from . import library

    entries = library.installed_models(_models_dir(args))
    if args.json:
        print(json.dumps(entries, indent=2))
        return 0
    if not entries:
        print("nothing installed in %s" % _models_dir(args))
        print("  flagtune install          download the model picked for this machine")
        print("  flagtune import FILE      bring your own GGUF (linked in place, nothing copied)")
        return 0
    print("%-28s %-9s %6s %9s %8s  %s" % ("id", "quant", "ctx", "decode", "size", "source"))
    for m in entries:
        ctx = ("%dK" % (int(m["context"]) // 1024)) if m.get("context") else "-"
        tg = ("%.1f t/s" % m["decode_tok_s"]) if m.get("decode_tok_s") else ("untuned" if m["complete"] else "-")
        src = "linked" if m["linked"] else m["source"]
        if not m["complete"]:
            src += " (incomplete)"
        print("%-28s %-9s %6s %9s %8s  %s" % (m["id"][:28], (m["quant"] or "-")[:9], ctx, tg,
                                               install_mod.human(m["bytes_total"] or 0), src))
    return 0


def _import(args) -> int:
    from . import library
    from . import ui as ui_mod

    root = _models_dir(args)
    src = args.source
    hf = src.startswith(("hf:", "https://huggingface.co/")) or (
        not os.path.exists(os.path.expanduser(src)) and ui_mod.REPO_RE.match(src.strip("/")) is not None)
    if hf:
        return _import_hf(args, root)
    try:
        if args.copy:
            def progress(done, total, name, last=[0.0]):
                now = time.monotonic()
                if now - last[0] >= 2 or done >= total:
                    last[0] = now
                    print("  %s %3d%% %s/%s" % (name, int(done * 100 / max(1, total)),
                                                install_mod.human(done), install_mod.human(total)), flush=True)
            entry = library.copy_in(root, src, args.name or "", progress)
        else:
            entry = library.register_local(root, src, args.name or "", args.profile)
    except library.LibraryError as e:
        print("flagtune: import: %s" % e, file=sys.stderr)
        return 2
    print("%s %s as %s" % ("copied" if args.copy else "linked", entry.get("model_path"), entry["id"]))
    if not args.copy:
        print("the file stays where it is; `flagtune remove %s` only forgets it" % entry["id"])
    return _after_import(args, entry)


def _import_hf(args, root: Path) -> int:
    from . import library
    from . import ui as ui_mod

    try:
        repo = ui_mod.normalize_repo(args.source)
        tree = install_mod.fetch_tree(repo)
        if not args.quant and not args.file:
            groups = library.hf_groups(tree)["groups"]
            print("%s has these GGUF choices; pass --quant or --file:" % repo)
            for g in groups:
                print("  %-12s %9s  %s" % (g["quant"], install_mod.human(g["size"]), g["files"][0]))
            return 2
        files = install_mod.pick_files(tree, quant=args.quant, files=args.file, vision=args.vision)
    except install_mod.InstallError as e:
        print("flagtune: import: %s" % e, file=sys.stderr)
        return 2
    main_file = next((f for f in files if "mmproj" not in f.path.lower()), files[0])
    prev = library.hf_entry_for(root, repo, [f.path for f in files])
    quant = library.guess_quant(main_file.path)
    base = repo.split("/")[-1].replace("-GGUF", "").replace("-gguf", "") + ("-" + quant if quant else "")
    ident = prev["id"] if prev else library.unique_id(root, base)
    dest = root / ident
    total = sum(f.size for f in files)
    print("repo:  %s\nfiles: %s\nsize:  %s\ndest:  %s" % (repo, ", ".join(f.path for f in files),
                                                          install_mod.human(total), dest))
    if not args.yes:
        if not sys.stdin.isatty():
            print("flagtune: pass --yes to download non-interactively", file=sys.stderr)
            return 2
        if input("download? [y/N] ").strip().lower() not in ("y", "yes"):
            print("cancelled")
            return 1
    library.write_hf_manifest(dest, ident, repo, files, args.name or "")
    state = {"last": 0.0}

    def progress(remote, done, total_bytes):
        now = time.monotonic()
        if now - state["last"] >= 3 or (total_bytes and done >= total_bytes):
            state["last"] = now
            print("  %s %3d%% %s" % (remote.path, int(done * 100 / max(1, total_bytes or remote.size)),
                                     install_mod.human(done)), flush=True)
    try:
        install_mod.install_files(repo, files, dest, progress)
    except (install_mod.InstallError, OSError) as e:
        print("flagtune: import: %s (run again to resume)" % e, file=sys.stderr)
        return 2
    library.write_hf_manifest(dest, ident, repo, files, args.name or "")
    entry = library.find(root, ident)
    print("downloaded %s as %s" % (repo, ident))
    return _after_import(args, entry)


def _after_import(args, entry: dict) -> int:
    if not args.tune:
        print("next:  flagtune tune %s    (measure flags)   or   flagtune serve %s" % (entry["id"], entry["id"]))
        return 0
    cmd = _tune_command(type("M", (), {"tune_args": []})(), Path(entry["model_path"]), 0, args,
                        Path(entry["dir"]) / "profile.json")
    print("tuning ...", flush=True)
    return subprocess.run(cmd).returncode


def _export(args) -> int:
    from . import library

    root = _models_dir(args)
    entry = library.find(root, args.id)
    if entry is None or not entry.get("model_path"):
        print("flagtune: export: %s is not installed (see `flagtune list`)" % args.id, file=sys.stderr)
        return 2
    server = "llama-server"
    try:
        server = find_binary(args.llama_bin, "llama-server")
    except EngineError:
        pass
    printers = {
        "command": lambda: library.shell_command(entry, server) + "\n",
        "script": lambda: library.run_script(entry),
        "modelfile": lambda: library.modelfile(entry),
        "llama-swap": lambda: library.llama_swap(entry, server),
    }
    if args.print:
        sys.stdout.write(printers[args.print]())
        return 0
    if not args.dest:
        print("flagtune: export: pass a destination folder, or --print command|script|modelfile|llama-swap",
              file=sys.stderr)
        return 2
    dest = Path(args.dest).expanduser().resolve()

    def progress(done, total, name, last=[0.0]):
        now = time.monotonic()
        if now - last[0] >= 2 or done >= total:
            last[0] = now
            print("  %s %3d%%" % (name, int(done * 100 / max(1, total))), flush=True)
    try:
        out = library.export_bundle(entry, dest, move=args.move, models_dir=root, progress=progress)
    except library.LibraryError as e:
        print("flagtune: export: %s" % e, file=sys.stderr)
        return 2
    moved = args.move and not entry.get("linked")
    print("%s to %s" % ("moved" if moved else "copied", out))
    print("run it:   %s/run.sh        ollama: ollama create %s -f %s/Modelfile" % (out, entry["id"], out))
    if moved:
        print("it left the library; `flagtune import %s` brings it back" % out)
    return 0


def _remove(args) -> int:
    from . import library

    root = _models_dir(args)
    entry = library.find(root, args.id)
    if entry is None:
        print("flagtune: remove: %s is not installed" % args.id, file=sys.stderr)
        return 2
    what = ("forget %s (the linked files stay where they are)" % args.id if entry["linked"]
            else "delete %s and %s of weights" % (args.id, install_mod.human(entry["bytes_total"] or 0)))
    if not args.yes:
        if not sys.stdin.isatty():
            print("flagtune: pass --yes to %s" % what, file=sys.stderr)
            return 2
        if input("%s? [y/N] " % what).strip().lower() not in ("y", "yes"):
            print("cancelled")
            return 1
    try:
        result = library.remove(root, args.id)
    except (LookupError, library.LibraryError) as e:
        print("flagtune: remove: %s" % e, file=sys.stderr)
        return 2
    print("removed %s, freed %s" % (result["id"], install_mod.human(result["freed_bytes"])))
    for p in result.get("kept") or []:
        print("kept    %s" % p)
    return 0


def _connect(args) -> int:
    import urllib.request

    from . import library

    url = args.url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    models = []
    reachable = False
    try:
        req = urllib.request.Request(url + "/v1/models")
        key = _api_key(args)
        if key:
            req.add_header("Authorization", "Bearer " + key)
        with urllib.request.urlopen(req, timeout=3) as r:
            models = [{"id": m["id"], "name": m.get("name") or m["id"]} for m in json.load(r).get("data", [])]
            reachable = True
    except Exception:  # noqa: BLE001 - offline is fine, fall back to the local library
        models = [{"id": m["id"], "name": m["name"]} for m in library.installed_models(_models_dir(args))
                  if m["complete"]]
    if args.model:
        models.sort(key=lambda m: m["id"] != args.model)
    snippets = library.connect_snippets(url, models, bool(_api_key(args)) or args.key_required)
    if not reachable:
        print("# %s is not answering; start it with: flagtune serve" % url, file=sys.stderr)
    for snip in snippets:
        if args.format != "all" and snip["id"] != args.format:
            continue
        if args.format == "all":
            print("# %s" % snip["title"])
        sys.stdout.write(snip["text"])
        if args.format == "all":
            print()
    return 0


def _ui(args) -> int:
    from . import ui as ui_mod

    cfg = ui_mod.Config(
        llama_bin=args.llama_bin,
        vram_mib=args.vram_mib,
        ram_mib=args.ram_mib,
        models_dir=_models_dir(args),
        backend_port=args.backend_port,
        preset=args.preset,
        max_seconds=args.max_seconds,
        startup_timeout=args.startup_timeout,
        api_key=_api_key(args),
        autoload=not args.no_autoload,
        scan_dirs=list(args.scan or []),
    )
    try:
        return ui_mod.run(cfg, args.host, args.port)
    except serve_mod.ServeError as e:
        print("flagtune: ui: %s" % e, file=sys.stderr)
        return 2


def _install(args) -> int:
    try:
        models = catalog_mod.load()
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print("flagtune: catalog: %s" % e, file=sys.stderr)
        return 2

    hw = detect(args.vram_mib)
    vram = args.vram_mib or hw.vram_total_mib
    ram = args.ram_mib or hw.ram_total_mib
    unified = hw.unified_memory

    try:
        plan = install_mod.plan_install(
            models, vram, ram, unified,
            model_id=args.model, quant=args.quant, context=args.context, repo=args.repo,
            preset=args.preset,
        )
        model, quant, context, repo, fit = plan.model, plan.quant, plan.context, plan.repo, plan.fit
        tree = install_mod.fetch_tree(repo)
        files = install_mod.pick_files(tree, quant=quant, files=args.file, vision=args.vision)
    except install_mod.InstallError as e:
        print("flagtune: install: %s" % e, file=sys.stderr)
        return 2

    total = sum(f.size for f in files)
    dest = Path(args.dir).expanduser() / model.id if args.dir else install_mod.DEFAULT_DIR / model.id
    profile = dest / "profile.json"
    first = dest / files[0].path
    tune_cmd = _tune_command(model, first, context, args, profile)
    status = plan.status

    print("one model: %s · %s" % (model.name, quant))
    print("repo:      %s" % repo)
    print("files:     %d · %s" % (len(files), install_mod.human(total)))
    print("dest:      %s" % dest)
    print("fit:       %s at %dK" % (status, context // 1024))
    if args.dry_run:
        for f in files:
            print("  %s  %s" % (f.path, install_mod.human(f.size)))
        if not args.no_tune:
            print("tune:      " + " ".join(tune_cmd))
        print("dry run: nothing downloaded")
        return 0

    if not args.yes:
        if not sys.stdin.isatty():
            print("flagtune: pass --yes to download %s non-interactively" %
                  install_mod.human(total), file=sys.stderr)
            return 2
        answer = input("download %s to %s? [y/N] " % (install_mod.human(total), dest))
        if answer.strip().lower() not in ("y", "yes"):
            print("cancelled")
            return 1

    state = {"i": 0, "last": {}, "next": {}}

    def progress(remote, done, total_bytes):
        key = remote.path
        if key not in state["last"]:
            state["i"] += 1
            state["last"][key] = 0.0
            state["next"][key] = 0
        total_bytes = total_bytes or remote.size
        pct = int(done * 100 / total_bytes) if total_bytes else 0
        now = time.monotonic()
        final = total_bytes and done >= total_bytes
        if pct >= state["next"][key] or now - state["last"][key] >= 5 or final:
            print("  [%d/%d] %s %3d%% %s/%s" % (
                state["i"], len(files), key, pct,
                install_mod.human(done), install_mod.human(total_bytes),
            ), flush=True)
            state["last"][key] = now
            state["next"][key] = (pct // 5 + 1) * 5

    try:
        paths = install_mod.install_files(repo, files, dest, progress)
        install_mod.write_manifest(dest, plan, files)
    except (install_mod.InstallError, OSError) as e:
        print("flagtune: install: %s" % e, file=sys.stderr)
        return 2

    print("downloaded %d file(s) to %s" % (len(paths), dest), flush=True)
    if args.no_tune:
        print("next: %s" % " ".join(tune_cmd), flush=True)
        return 0
    try:
        find_binary(args.llama_bin, "llama-bench")
    except EngineError as e:
        print("download complete; tune skipped: %s" % e, flush=True)
        print("next: %s" % " ".join(tune_cmd), flush=True)
        return 0
    print("tuning ...", flush=True)
    code = subprocess.run(tune_cmd).returncode
    if code == 0:
        print("profile: %s" % profile)
    else:
        print("tune exited %d; the download is kept" % code, file=sys.stderr)
    return code


def _models(args) -> int:
    try:
        models = catalog_mod.load(args.catalog)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print("flagtune: catalog: %s" % e, file=sys.stderr)
        return 2

    if args.matrix:
        rows = catalog_mod.matrix(models, args.context)
        if args.json:
            payload = []
            for row in rows:
                item = {"class": row["class"], "vram_mib": row["vram_mib"],
                        "ram_mib": row["ram_mib"], "unified": row["unified"]}
                for use, _title in catalog_mod.MATRIX_USES:
                    fit = row.get(use)
                    item[use] = _fit_dict(fit) if fit else None
                payload.append(item)
            print(json.dumps(payload, indent=2))
        else:
            print(catalog_mod.matrix_markdown(models, args.context))
        return 0

    hw = detect(args.vram_mib)
    vram = args.vram_mib or hw.vram_total_mib
    ram = args.ram_mib or hw.ram_total_mib
    unified = args.unified or hw.unified_memory
    fits = catalog_mod.recommend(
        models, vram, ram, args.context, args.use, unified, limit=10, require_tier=True
    )

    if args.json:
        print(json.dumps({
            "hardware": _hw_dict(hw),
            "vram_mib": vram,
            "ram_mib": ram,
            "unified": unified,
            "use": args.use,
            "context": args.context,
            "fits": [_fit_dict(f) for f in fits],
        }, indent=2))
        return 0

    if unified:
        where = "%.1f GiB unified" % (ram / 1024.0)
    elif vram:
        where = "%.1f GiB VRAM · %.1f GiB RAM" % (vram / 1024.0, ram / 1024.0)
    else:
        where = "CPU · %.1f GiB RAM" % (ram / 1024.0)
    print(where + " · use=%s @ %dK" % (args.use, args.context // 1024))
    if not fits:
        print("nothing in the catalog fits; try a smaller quant or --context")
        return 0
    for i, fit in enumerate(fits, 1):
        label = {"full": "full GPU", "partial": "offload", "cpu": "CPU"}[fit.status]
        extra = ""
        if fit.status == "partial":
            extra = " · %.1f GiB host" % (fit.host_mib / 1024.0)
        print("%2d. %-25s %-11s %-7s %3dK  %5.1f GiB%s" % (
            i, fit.model.name, fit.quant, label, fit.context // 1024,
            fit.total_mib / 1024.0, extra,
        ))
    print("")
    print("fit only — no model was loaded. Verify the frontier with `flagtune tune --dry-run`.")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="flagtune",
        description="The easiest path to a local AI: pick the model that fits, download it, tune it, and chat.",
    )
    ap.add_argument("--version", action="version", version="flagtune " + VERSION)
    sub = ap.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("tune", "search flags and print a ready llama-server command"),
        ("info", "read model metadata and show the memory arithmetic"),
        ("local", "tune weights already on disk (file or folder; no download)"),
    ):
        p = sub.add_parser(name, help=help_text)
        if name == "local":
            p.add_argument(
                "model", nargs="?", default=str(local_mod.DEFAULT_WEIGHTS),
                help="GGUF file or folder of weights (default ~/Downloads)",
            )
        else:
            p.add_argument("model", help="path to a .gguf file (first shard if split)")
        p.add_argument("--llama-bin", help="directory with llama-bench/llama-server (or LLAMA_BIN)")
        p.add_argument("--vram-mib", type=int, default=0, help="override detected VRAM")
        if name in ("tune", "local"):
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
            p.add_argument("--no-placement-probe", action="store_true",
                           help="skip the load probes that find the MoE offload frontier")
            p.add_argument("--max-probes", type=int, default=8,
                           help="cap the placement probes (default 8)")

    p = sub.add_parser("doctor", help="detect hardware and available backends")
    p.add_argument("--vram-mib", type=int, default=0)
    p.add_argument("--disk-path", default="")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("engines", help="rank inference engines for this machine")
    p.add_argument("--model", help="GGUF model used to size the recommendation")
    p.add_argument("--size-gib", type=float, help="weights size when the model is not a GGUF")
    p.add_argument("--format", choices=["gguf", "safetensors", "exl2", "mlx", "ninfer"])
    p.add_argument("--workload", choices=["chat", "server"], default="chat")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--vram-mib", type=int, default=0)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("models", help="fit the curated catalog to this machine")
    p.add_argument("--vram-mib", type=int, default=0, help="override detected VRAM")
    p.add_argument("--ram-mib", type=int, default=0, help="override detected RAM")
    p.add_argument("--context", type=int, default=32768, help="context to fit (default 32K)")
    p.add_argument("--use", default="chat",
                   choices=["chat", "code", "long", "agentic", "vision", "ocr", "fast"])
    p.add_argument("--unified", action="store_true", help="Apple/unified memory")
    p.add_argument("--matrix", action="store_true", help="print the hardware-class matrix")
    p.add_argument("--catalog", help="path to models.json")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("pick", help="choose one model for this machine (beginner path)")
    p.add_argument("--vram-mib", type=int, default=0, help="override detected VRAM")
    p.add_argument("--ram-mib", type=int, default=0, help="override detected RAM")
    p.add_argument("--context", type=int, default=0, help="override the tier context")
    p.add_argument("--unified", action="store_true", help="Apple/unified memory")
    p.add_argument("--catalog", help="path to models.json")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("tiers", help="print the RAM/VRAM quality ladder")
    p.add_argument("--catalog", help="path to models.json")

    p = sub.add_parser("install", help="pick one model, download it, and tune it")
    p.add_argument("--model", help="catalog id (default: pick for this machine)")
    p.add_argument("--quant", help="override the quant")
    p.add_argument("--context", type=int, default=0, help="override the tier context")
    p.add_argument("--dir", help="download root (default ~/.local/share/flagtune/models)")
    p.add_argument("--preset", choices=sorted(presets_mod.PRESETS), default="balanced")
    p.add_argument("--llama-bin", help="directory with llama-bench/llama-server")
    p.add_argument("--max-seconds", type=int, default=300)
    p.add_argument("--no-tune", action="store_true", help="download only")
    p.add_argument("--dry-run", action="store_true", help="resolve and print, download nothing")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    p.add_argument("--vision", action="store_true", help="also download the mmproj")
    p.add_argument("--repo", help="override the Hugging Face repo")
    p.add_argument("--file", action="append", help="exact Hugging Face path (repeatable)")
    p.add_argument("--vram-mib", type=int, default=0)
    p.add_argument("--ram-mib", type=int, default=0)

    p = sub.add_parser("serve", help="OpenAI-compatible gateway for a harness (plus the web UI)")
    p.add_argument("model", nargs="?",
                   help="library id, GGUF or folder to preload (default: newest installed model)")
    p.add_argument("--profile", help="profile.json from tune/install")
    p.add_argument("--llama-bin", help="directory with llama-server")
    p.add_argument("--host", default="127.0.0.1", help="bind address (or 'tailscale', or 0.0.0.0)")
    p.add_argument("--port", type=int, default=serve_mod.DEFAULT_PORT)
    p.add_argument("--backend-port", type=int, default=serve_mod.DEFAULT_BACKEND_PORT)
    p.add_argument("--dir", help="models root (default ~/.local/share/flagtune/models)")
    p.add_argument("--api-key", help="require this bearer token on /v1 (or set FLAGTUNE_API_KEY)")
    p.add_argument("--api-only", action="store_true", help="serve /v1 and /health only, no web UI")
    p.add_argument("--no-autoload", action="store_true",
                   help="do not load a model when a request names a different installed one")
    p.add_argument("--context", type=int, default=0, help="override context when no profile")
    p.add_argument("--startup-timeout", type=int, default=300)
    p.add_argument("--dry-run", action="store_true", help="print the commands, start nothing")

    p = sub.add_parser("connect", help="print config to plug a harness into the gateway")
    p.add_argument("--url", default="http://127.0.0.1:%d" % serve_mod.DEFAULT_PORT, help="gateway URL")
    p.add_argument("--format", default="all", choices=["all", "env", "curl", "python", "opencode", "aider"])
    p.add_argument("--model", help="model id to put first")
    p.add_argument("--api-key", help="key to send when listing models (or FLAGTUNE_API_KEY)")
    p.add_argument("--key-required", action="store_true", help="write snippets that read $FLAGTUNE_API_KEY")
    p.add_argument("--dir", help="models root, used when the gateway is not running")

    p = sub.add_parser("list", aliases=["ls"], help="installed models (catalog, downloaded and your own)")
    p.add_argument("--dir", help="models root (default ~/.local/share/flagtune/models)")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("import", help="bring your own model: a GGUF on disk or a Hugging Face repo")
    p.add_argument("source", help="GGUF file, folder, or Hugging Face repo (org/name or hf:org/name)")
    p.add_argument("--copy", action="store_true", help="copy into the library instead of linking in place")
    p.add_argument("--name", help="display name (also the id)")
    p.add_argument("--profile", help="an existing flagtune profile.json for this file")
    p.add_argument("--quant", help="Hugging Face: which quant to download")
    p.add_argument("--file", action="append", help="Hugging Face: exact file path (repeatable)")
    p.add_argument("--vision", action="store_true", help="Hugging Face: also download the mmproj")
    p.add_argument("--tune", action="store_true", help="measure flags right after importing")
    p.add_argument("--preset", choices=sorted(presets_mod.PRESETS), default="balanced")
    p.add_argument("--max-seconds", type=int, default=300)
    p.add_argument("--llama-bin", help="directory with llama-bench/llama-server")
    p.add_argument("--dir", help="models root (default ~/.local/share/flagtune/models)")
    p.add_argument("--yes", action="store_true", help="do not ask before downloading")

    p = sub.add_parser("export", help="take a model out: bundle with run.sh/Modelfile, or print its command")
    p.add_argument("id", help="library id (see `flagtune list`)")
    p.add_argument("dest", nargs="?", help="folder to write <id>/ into")
    p.add_argument("--move", action="store_true",
                   help="move the weights out instead of copying (linked models are always copied)")
    p.add_argument("--print", choices=["command", "script", "modelfile", "llama-swap"],
                   help="print one launch format instead of writing a bundle")
    p.add_argument("--llama-bin", help="directory with llama-server (for the printed command)")
    p.add_argument("--dir", help="models root (default ~/.local/share/flagtune/models)")

    p = sub.add_parser("remove", aliases=["rm"], help="delete a downloaded model, or forget a linked one")
    p.add_argument("id")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--dir", help="models root (default ~/.local/share/flagtune/models)")

    p = sub.add_parser("ui", help="local web app: detect, install, tune, run and chat")
    p.add_argument("--host", default="127.0.0.1", help="bind address (or 'tailscale')")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--backend-port", type=int, default=18091,
                   help="first port tried for the internal llama-server")
    p.add_argument("--llama-bin", help="directory with llama-bench/llama-server (or LLAMA_BIN)")
    p.add_argument("--dir", help="models root (default ~/.local/share/flagtune/models)")
    p.add_argument("--preset", choices=sorted(presets_mod.PRESETS), default="balanced")
    p.add_argument("--max-seconds", type=int, default=300, help="tune budget")
    p.add_argument("--startup-timeout", type=int, default=300)
    p.add_argument("--vram-mib", type=int, default=0, help="override detected VRAM")
    p.add_argument("--ram-mib", type=int, default=0, help="override detected RAM")
    p.add_argument("--api-key", help="require this bearer token on /v1 (or set FLAGTUNE_API_KEY)")
    p.add_argument("--no-autoload", action="store_true",
                   help="do not load a model when a /v1 request names a different installed one")
    p.add_argument("--scan", action="append", metavar="DIR",
                   help="extra folder to look for GGUFs in 'bring your own' (repeatable)")

    args = ap.parse_args(argv)
    args.command = {"ls": "list", "rm": "remove"}.get(args.command, args.command)

    if args.command in ("tune", "info") and not os.path.exists(os.path.expanduser(args.model)):
        from . import library  # a library id: tune the file it points at, into its profile

        entry = library.find(install_mod.DEFAULT_DIR, args.model)
        if entry is not None and entry.get("model_path"):
            args.model = entry["model_path"]
            if args.command == "tune" and not args.json and not args.dry_run:
                args.json = str(Path(entry["dir"]) / "profile.json")

    if args.command == "local":
        try:
            args.model = local_mod.resolve_model_path(args.model)
        except local_mod.WeightsError as e:
            print("flagtune: local: %s" % e, file=sys.stderr)
            return 2
        args.command = "tune"
    elif args.command in ("tune", "info") and os.path.isdir(os.path.expanduser(args.model)):
        try:
            args.model = local_mod.resolve_model_path(args.model)
        except local_mod.WeightsError as e:
            print("flagtune: local: %s" % e, file=sys.stderr)
            return 2

    if args.command == "serve":
        return _serve(args)

    handlers = {"list": _list, "import": _import, "export": _export, "remove": _remove, "connect": _connect}
    if args.command in handlers:
        return handlers[args.command](args)

    if args.command == "ui":
        return _ui(args)

    if args.command == "install":
        return _install(args)

    if args.command == "tiers":
        return _tiers(args)

    if args.command == "pick":
        return _pick(args)

    if args.command == "models":
        return _models(args)

    if args.command == "doctor":
        hw = detect(args.vram_mib, disk_path=args.disk_path)
        if args.json:
            print(json.dumps({"hardware": _hw_dict(hw)}, indent=2))
        else:
            _doctor(hw)
        return 0

    if args.command == "engines":
        hw = detect(args.vram_mib)
        fmt = format_of(args.model, args.format)
        model = None
        if args.model:
            try:
                model = read_model(args.model)
            except (GGUFError, OSError) as e:
                if not args.size_gib:
                    print("flagtune: %s (pass --size-gib for non-GGUF models)" % e,
                          file=sys.stderr)
                    return 2
                model = _synthetic_model(args.size_gib, args.context, args.model)
        elif args.size_gib:
            model = _synthetic_model(args.size_gib, args.context, "")
        recs = recommend(hw, model, fmt, args.workload, args.concurrency, args.context)
        if args.json:
            print(json.dumps({
                "hardware": _hw_dict(hw),
                "model": {
                    "path": model.path if model else None,
                    "format": fmt,
                    "size_gib": round(model.weights_mib / 1024.0, 2) if model else None,
                    "moe": model.is_moe if model else None,
                } if model else None,
                "workload": args.workload,
                "concurrency": args.concurrency,
                "recommendations": [
                    {
                        "id": r.engine.id,
                        "name": r.engine.name,
                        "verdict": r.verdict,
                        "score": round(r.score, 1),
                        "reasons": r.reasons,
                    }
                    for r in recs
                ],
            }, indent=2))
        else:
            _print_engines(hw, model, fmt, recs, args.workload, args.concurrency, args.context)
        return 0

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
        ctx = fit_context(model, hw, preset, args.context,
                          override_tensor=args.override_tensor)
        plan = build(model, hw, preset, ctx, kv_types=kv,
                     max_candidates=max(1, args.max_candidates),
                     ncmoe_override=args.ncmoe_list,
                     ubatch_override=args.ubatch_list,
                     threads_override=args.threads,
                     override_tensor=args.override_tensor)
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

    server_extra: List[str] = []
    if args.no_op_offload:
        server_extra.append("--no-op-offload")
    for pattern in args.override_tensor or []:
        server_extra += ["-ot", pattern]

    placement_rows = []
    if (
        not args.no_placement_probe
        and placement.needs_probe(model, hw, plan)
        and args.max_seconds >= 60
    ):
        ncmoe_values, ubatch_values = placement.ladder(plan, model.block_count)
        probe_budget = max(20.0, min(120.0, args.max_seconds * 0.35))
        placement_rows = placement.find_frontier(
            model.path,
            plan.context,
            plan.candidates[0],
            ncmoe_values,
            ubatch_values,
            preset.headroom_mib,
            bin_dir=args.llama_bin,
            server_args=server_extra,
            max_probes=max(1, args.max_probes),
            budget_s=probe_budget,
            timeout=min(120, args.max_seconds),
            progress=progress,
        )
        feasible = placement.feasible(placement_rows)
        if feasible:
            template = plan.candidates[0]
            plan.candidates = [
                Candidate(
                    ngl=template.ngl,
                    ncmoe=row.ncmoe,
                    threads=template.threads,
                    batch=row.ubatch,
                    ubatch=row.ubatch,
                    ctk=template.ctk,
                    ctv=template.ctv,
                    fa=template.fa,
                )
                for row in feasible
            ]
            print(
                "placement: %d feasible pair(s), benchmarking those" % len(feasible),
                flush=True,
            )
        else:
            print("placement: no pair loaded, falling back to the arithmetic plan", flush=True)

    elapsed = time.monotonic() - start
    tune_budget = max(20.0, args.max_seconds - elapsed)
    outcome = tune(
        engine,
        model.path,
        plan.candidates,
        preset,
        budget_s=tune_budget,
        progress=progress,
    )

    probe = None
    best_cand = outcome.best.cand if outcome.best else None
    final_cand = best_cand
    final_ctx = plan.context
    matched = None
    if placement_rows and best_cand is not None:
        for row in placement_rows:
            if row.ok and row.ncmoe == best_cand.ncmoe and row.ubatch == best_cand.ubatch:
                matched = row
                break
    if matched is not None:
        probe = ProbeResult(
            True,
            plan.context,
            matched.ubatch,
            vram_free_mib=matched.vram_free_mib,
            load_s=matched.load_s,
        )
        print("context validated by placement probe (%.1fs)" % matched.load_s, flush=True)
    elif not args.no_validate and best_cand is not None and hw.has_gpu:
        elapsed = time.monotonic() - start
        if elapsed + 20 <= args.max_seconds * 1.25:
            try:
                find_binary(args.llama_bin, "llama-server")
                print("validate context %d  %s" % (plan.context, best_cand.label()), flush=True)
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
                  extra_args=server_extra, placement=placement_rows)
    print("")
    print(text)
    if args.json:
        write_json(
            args.json,
            as_json(model, hw, preset, plan, outcome, probe, final_cand, final_ctx,
                    extra_args=server_extra, placement=placement_rows),
        )
        print("\nprofile written to %s" % args.json)

    if outcome.best is None:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
