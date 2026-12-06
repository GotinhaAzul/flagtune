"""Curated model catalog and deterministic fit arithmetic.

The catalog is editorial data (sizes, context, KV slope, tiers); the fit is
arithmetic against the machine. No model is loaded here, so the result is a
budget, not a benchmark: it says what can run and at what context, and labels
partial/CPU placement instead of pretending a dense model fits.
"""

from __future__ import annotations

import json
import math
import os
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

OVERHEAD_MIB = 768
GB_TO_MIB = 1000 ** 3 / 1024 ** 2
TIER_NAMES = {3: "S", 2: "A", 1: "B", 0: "-"}
# RAM the OS and its desktop need before a model may use the rest. A GGUF that
# fits "8 GB of RAM" only fits if 8 GB is the whole machine, not the model
# budget: the ladder is written in total RAM and this reserve is subtracted
# before any CPU fit is judged. Values live in catalog/tiers.json.
OS_RESERVE_DEFAULT_GB = 3.0

REQUIRED = (
    "id", "name", "params_total_b", "params_active_b", "moe", "license",
    "native_ctx", "modalities", "quants", "kv_mib_per_1k", "tiers", "evidence",
)


@dataclass
class Model:
    id: str
    name: str
    repo: str
    params_total_b: float
    params_active_b: float
    moe: bool
    license: str
    native_ctx: int
    practical_ctx: int
    modalities: List[str]
    quants: Dict[str, float]
    kv_mib_per_1k: float
    kv_source: str
    tiers: Dict[str, int]
    evidence: str
    notes: str
    tune_args: List[str] = field(default_factory=list)
    # Looped architectures run one block of weights several times per token,
    # e.g. {"blocks": 24, "passes": 48}. Empty for ordinary models.
    loop: Dict[str, object] = field(default_factory=dict)

    @property
    def tier_max(self) -> int:
        return max(self.tiers.values()) if self.tiers else 0

    @property
    def looped(self) -> bool:
        return bool(self.loop)


@dataclass
class Fit:
    model: Model
    quant: str
    status: str  # full, partial, cpu, no
    context: int
    max_ctx: int
    weights_mib: float
    kv_mib: float
    total_mib: float
    host_mib: float = 0.0
    headroom_mib: float = 0.0
    reason: str = ""


def catalog_path() -> Path:
    env = os.environ.get("FLAGTUNE_CATALOG")
    candidates = []
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve().parent
    candidates += [here.parent / "catalog" / "models.json", Path.cwd() / "catalog" / "models.json"]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("catalog/models.json not found (set FLAGTUNE_CATALOG)")


def tiers_path() -> Path:
    env = os.environ.get("FLAGTUNE_TIERS")
    candidates = []
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve().parent
    candidates += [here.parent / "catalog" / "tiers.json", Path.cwd() / "catalog" / "tiers.json"]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("catalog/tiers.json not found (set FLAGTUNE_TIERS)")


def load_tiers(path: Optional[str] = None) -> dict:
    source = Path(path) if path else tiers_path()
    data = json.loads(source.read_text(encoding="utf-8"))
    for key in ("ram", "vram", "combined"):
        if key not in data:
            raise ValueError("tiers.json: missing %s" % key)
    return data


_PLATFORM_KEYS = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}


def os_reserve_mib(tiers: Optional[dict] = None) -> int:
    """RAM kept for the OS and its desktop before a model may use the rest.

    A rung labelled "8 GB" means an 8 GB machine, so a CPU fit must leave room
    for the OS on top of the model. 3 GiB on Linux, 4 GiB on macOS/Windows;
    `catalog/tiers.json` carries the table as `os_reserve_gb`.
    """
    table = {}
    if tiers is not None:
        table = tiers.get("os_reserve_gb") or {}
    else:
        try:
            table = load_tiers().get("os_reserve_gb") or {}
        except (OSError, ValueError):
            table = {}
    key = _PLATFORM_KEYS.get(platform.system(), "")
    gb = table.get(key, table.get("default", OS_RESERVE_DEFAULT_GB))
    return int(float(gb) * 1024)



def tier_candidates(tiers: dict, vram_mib: int, ram_mib: int, unified: bool = False):
    """All reachable rungs, highest quality first."""
    vram_gb = vram_mib * 1.048576 / 1000.0
    ram_gb = ram_mib * 1.048576 / 1000.0
    if unified:
        rows = [(t["ram_gb"], 0, t, "ram") for t in tiers["ram"] if t["ram_gb"] <= ram_gb]
    elif vram_mib > 0:
        rows = [
            (t["vram_gb"], t.get("ram_gb", 0), t, "combined")
            for t in tiers["combined"]
            if t["vram_gb"] <= vram_gb and t["ram_gb"] <= ram_gb
        ]
        rows += [
            (t["vram_gb"], 0, t, "vram")
            for t in tiers["vram"]
            if t["vram_gb"] <= vram_gb
        ]
    else:
        rows = [(t["ram_gb"], 0, t, "ram") for t in tiers["ram"] if t["ram_gb"] <= ram_gb]
    return sorted(rows, key=lambda item: (item[0], item[1]), reverse=True)


def tier_for(tiers: dict, vram_mib: int, ram_mib: int, unified: bool = False):
    """Pick the highest quality rung the memory budget reaches."""
    rows = tier_candidates(tiers, vram_mib, ram_mib, unified)
    if not rows:
        return None, None
    _v, _r, row, kind = rows[0]
    return row, kind


def pick_tier(
    models: List[Model],
    vram_mib: int,
    ram_mib: int,
    unified: bool = False,
    tiers: Optional[dict] = None,
):
    """Return (fit, kind, rung) from the curated quality ladder.

    Walk down the ladder if the arithmetic says a rung cannot load (e.g. a
    24 GB card with only 8 GB of RAM cannot host Qwen4's experts).
    """
    data = tiers if tiers is not None else load_tiers()
    by_id = {m.id: m for m in models}
    first = None
    for _v, _r, rung, kind in tier_candidates(data, vram_mib, ram_mib, unified):
        model = by_id.get(rung["model"])
        if model is None:
            raise ValueError("tiers.json references unknown model %s" % rung["model"])
        context = min(int(rung.get("context", 32768)), model.practical_ctx)
        fit = fit_model(model, rung["quant"], vram_mib, ram_mib, context, unified,
                        reserve_mib=os_reserve_mib(data))
        if first is None:
            first = (fit, kind, rung)
        if fit.status != "no":
            return fit, kind, rung
    return first if first is not None else (None, None, None)


def tiers_text(tiers: dict, models: List[Model]) -> str:
    by_id = {m.id: m for m in models}

    def line(row: dict, budget: str) -> str:
        model = by_id.get(row["model"])
        name = model.name if model else row["model"]
        return "  %-9s %s · %s · %dK" % (
            budget, name, row["quant"], int(row.get("context", 0)) // 1024
        )

    out = ["RAM only (total RAM; each rung leaves %d GB for the OS)"
           % round(os_reserve_mib(tiers) / 1024)]
    for row in tiers["ram"]:
        out.append(line(row, "%d GB" % row["ram_gb"]))
    out.append("")
    out.append("VRAM (system RAM assumed available)")
    for row in tiers["vram"]:
        out.append(line(row, "%d GB" % row["vram_gb"]))
    out.append("")
    out.append("RAM + VRAM")
    for row in tiers["combined"]:
        out.append(line(row, "%d+%d" % (row["vram_gb"], row["ram_gb"])))
    return "\n".join(out)



def load(path: Optional[str] = None) -> List[Model]:
    source = Path(path) if path else catalog_path()
    data = json.loads(source.read_text(encoding="utf-8"))
    out = []
    for raw in data.get("models", []):
        missing = [k for k in REQUIRED if k not in raw]
        if missing:
            raise ValueError("%s: missing %s" % (raw.get("id", "?"), ", ".join(missing)))
        out.append(
            Model(
                id=raw["id"],
                name=raw["name"],
                repo=raw.get("repo", ""),
                params_total_b=float(raw["params_total_b"]),
                params_active_b=float(raw["params_active_b"]),
                moe=bool(raw["moe"]),
                license=raw["license"],
                native_ctx=int(raw["native_ctx"]),
                practical_ctx=int(raw.get("practical_ctx") or raw["native_ctx"]),
                modalities=list(raw["modalities"]),
                quants={k: float(v) for k, v in raw["quants"].items()},
                kv_mib_per_1k=float(raw["kv_mib_per_1k"]),
                kv_source=raw.get("kv_source", ""),
                tiers={k: int(v) for k, v in raw["tiers"].items()},
                evidence=raw.get("evidence", ""),
                notes=raw.get("notes", ""),
                tune_args=list(raw.get("tune_args", [])),
                loop=dict(raw.get("loop") or {}),
            )
        )
    return out


def _caps(vram_mib: int, ram_mib: int, unified: bool, reserve_mib: Optional[int] = None) -> tuple:
    if unified:
        return max(0, ram_mib - 4096), max(0, ram_mib - 1024)
    return max(0, vram_mib - 512), max(0, ram_mib - 1024)


def _cpu_cap(ram_mib: int, unified: bool = False, reserve_mib: Optional[int] = None) -> int:
    """RAM a CPU-only load may use: the whole machine minus the OS reserve."""
    reserve = os_reserve_mib() if reserve_mib is None else reserve_mib
    if unified:
        return max(0, ram_mib - max(4096, reserve))
    return max(0, ram_mib - reserve)


def fit_model(
    model: Model,
    quant: str,
    vram_mib: int,
    ram_mib: int,
    context: int,
    unified: bool = False,
    reserve_mib: Optional[int] = None,
) -> Fit:
    weights = model.quants[quant] * GB_TO_MIB
    ctx = max(1024, min(context, model.practical_ctx))
    kv = model.kv_mib_per_1k * ctx / 1000.0
    total = weights + kv + OVERHEAD_MIB
    vram_cap, ram_cap = _caps(vram_mib, ram_mib, unified, reserve_mib)

    if not unified and vram_mib <= 0:
        cpu_cap = _cpu_cap(ram_mib, unified, reserve_mib)
        if total <= cpu_cap * 0.95:
            return Fit(model, quant, "cpu", ctx, model.practical_ctx, weights, kv,
                       total, reason="CPU only; expect single-digit tok/s")
        return Fit(model, quant, "no", ctx, 0, weights, kv, total,
                   reason="does not fit in RAM")

    if total <= vram_cap:
        max_ctx = int((vram_cap - weights - OVERHEAD_MIB) / max(model.kv_mib_per_1k, 1e-6) * 1000)
        max_ctx = max(1024, min(model.practical_ctx, max_ctx))
        return Fit(model, quant, "full", ctx, max_ctx, weights, kv, total,
                   headroom_mib=vram_cap - total, reason="fully resident")

    if model.moe:
        gpu_floor = max(weights * 0.28, vram_cap - kv - OVERHEAD_MIB)
        host = weights - gpu_floor
        if gpu_floor <= vram_cap and host <= ram_cap * 0.65:
            return Fit(model, quant, "partial", ctx, model.practical_ctx, weights, kv,
                       total, host_mib=host, headroom_mib=vram_cap - (gpu_floor + kv + OVERHEAD_MIB),
                       reason="experts on the host")
    return Fit(model, quant, "no", ctx, 0, weights, kv, total,
               reason="needs %.1f GiB VRAM + KV; no safe offload" % (weights / 1024.0))


# A fit "loads but with little headroom" when, by the same arithmetic:
TIGHT_VRAM_HEADROOM_MIB = 1024   # full GPU with under 1 GiB left after weights + KV
TIGHT_HOST_SHARE = 0.60          # offload using >60% of usable RAM (the ceiling is 65%)
TIGHT_CPU_SHARE = 0.80           # CPU-only using >80% of usable RAM


def fit_grade(fit: Fit, vram_mib: int, ram_mib: int, unified: bool = False) -> str:
    """Collapse a Fit into what a beginner must know: "ok", "tight" or "no".

    `no` is fit_model's own verdict. `tight` means it loads by the arithmetic
    but close to an edge: under 1 GiB of VRAM headroom when fully resident,
    host experts near the offload ceiling, or a CPU load near all of RAM.
    """
    if fit.status == "no":
        return "no"
    _vram_cap, ram_cap = _caps(vram_mib, ram_mib, unified)
    if fit.status == "full" and fit.headroom_mib < TIGHT_VRAM_HEADROOM_MIB:
        return "tight"
    if fit.status == "partial" and ram_cap and fit.host_mib > ram_cap * TIGHT_HOST_SHARE:
        return "tight"
    if fit.status == "cpu" and fit.total_mib > _cpu_cap(ram_mib, unified) * TIGHT_CPU_SHARE:
        return "tight"
    return "ok"


def manual_row(tiers: dict, vram_mib: int, ram_mib: int, unified: bool = False) -> Optional[dict]:
    """The owner's hand-ordered list for the largest budget this machine reaches."""
    rows = tiers.get("manual") or []
    vram_gb = 0 if unified else vram_mib * 1.048576 / 1000.0
    ram_gb = ram_mib * 1.048576 / 1000.0
    reach = [r for r in rows if r.get("vram_gb", 0) <= vram_gb + 0.5 and r.get("ram_gb", 0) <= ram_gb + 0.5]
    if not reach:
        return None
    return max(reach, key=lambda r: (r.get("vram_gb", 0), r.get("ram_gb", 0)))


DEFAULT_BROWSE_CONTEXT = 32768


def browse(
    models: List[Model],
    vram_mib: int,
    ram_mib: int,
    unified: bool = False,
    tiers: Optional[dict] = None,
) -> dict:
    """Every catalog model fitted to this machine, for a manual override.

    Each entry has every quant's fit and grade; the default quant/context come
    from the ladder pick, then the manual row, then the best-fitting quant at
    32K. Order: Recommended, the manual row, then ok/tight/no by chat tier.
    """
    data = tiers if tiers is not None else load_tiers()
    pick, _kind, _rung = pick_tier(models, vram_mib, ram_mib, unified, tiers=data)
    manual = manual_row(data, vram_mib, ram_mib, unified)
    manual_by_id = {}
    for rank, row in enumerate((manual or {}).get("models", []), 1):
        manual_by_id[row["model"]] = dict(row, rank=rank)

    rank_grade = {"ok": 0, "tight": 1, "no": 2}
    entries = []
    for model in models:
        override = manual_by_id.get(model.id)
        if pick is not None and pick.model.id == model.id:
            quant, context = pick.quant, pick.context
        elif override and override.get("quant") in model.quants:
            quant, context = override["quant"], int(override.get("context") or DEFAULT_BROWSE_CONTEXT)
        else:
            quant, context = None, min(DEFAULT_BROWSE_CONTEXT, model.practical_ctx)
        fits = {}
        for q in sorted(model.quants, key=lambda q: model.quants[q], reverse=True):
            fit = fit_model(model, q, vram_mib, ram_mib, context, unified)
            fits[q] = (fit, fit_grade(fit, vram_mib, ram_mib, unified))
        if quant is None:
            ordered = sorted(fits, key=lambda q: (rank_grade[fits[q][1]], -_status_rank(fits[q][0].status),
                                                  -model.quants[q]))
            quant = ordered[0]
        entries.append({
            "model": model,
            "quant": quant,
            "context": context,
            "fits": fits,
            "grade": fits[quant][1],
            "recommended": pick is not None and pick.model.id == model.id,
            "manual": override,
        })

    def order(e):
        return (
            0 if e["recommended"] else 1,
            e["manual"]["rank"] if e["manual"] else 99,
            rank_grade[e["grade"]],
            -e["model"].tiers.get("chat", 0),
            -e["model"].params_total_b,
        )

    entries.sort(key=order)
    return {"entries": entries, "manual": manual, "pick": pick}


def best_quant(
    model: Model,
    vram_mib: int,
    ram_mib: int,
    context: int,
    unified: bool = False,
) -> Optional[Fit]:
    ordered = sorted(model.quants.items(), key=lambda kv: kv[1], reverse=True)
    fits = [fit_model(model, q, vram_mib, ram_mib, context, unified) for q, _ in ordered]
    for status in ("full", "partial", "cpu"):
        for fit in fits:
            if fit.status == status:
                return fit
    return fits[0] if fits else None


def _status_rank(status: str) -> int:
    return {"full": 3, "partial": 2, "cpu": 1}.get(status, 0)


PREFERRED_QUANTS = [
    "Q4_K_M", "UD-Q4_K_XL", "UD-Q5_K_XL", "Q5_K_M",
    "IQ4_XS", "UD-IQ4_XS", "Q8_0", "IQ3_S", "UD-IQ3_XXS",
    "UD-Q3_K_XL", "UD-Q2_K_XL", "UD-IQ1_M",
]


def pick_quant(
    model: Model,
    vram_mib: int,
    ram_mib: int,
    context: int,
    unified: bool = False,
    status: str = "full",
) -> Optional[Fit]:
    """Choose one quant: a sane default first, then the largest that fits."""
    fits = {q: fit_model(model, q, vram_mib, ram_mib, context, unified) for q in model.quants}
    for quant in PREFERRED_QUANTS:
        fit = fits.get(quant)
        if fit is not None and fit.status == status:
            return fit
    for quant in sorted(fits, key=lambda q: model.quants[q], reverse=True):
        if fits[quant].status == status:
            return fits[quant]
    return None


def pick_model(
    models: List[Model],
    vram_mib: int,
    ram_mib: int,
    context: int = 32768,
    unified: bool = False,
) -> Optional[Fit]:
    """One model for a beginner: full GPU, vision-capable, sane quant.

    Full fit only on a GPU; partial offload is the fallback when nothing fits
    fully. On a CPU-only host, prefer the smallest S-tier model.
    """
    gpu = unified or vram_mib > 0
    candidates = []
    for model in models:
        if model.tiers.get("chat", 0) < 2:
            continue
        fit = pick_quant(model, vram_mib, ram_mib, context, unified,
                         "full" if gpu else "cpu")
        if fit is not None:
            candidates.append(fit)
    if not candidates and gpu:
        for model in models:
            if model.tiers.get("chat", 0) < 2:
                continue
            fit = pick_quant(model, vram_mib, ram_mib, context, unified, "partial")
            if fit is not None:
                candidates.append(fit)
    if not candidates:
        return None
    if gpu:
        candidates.sort(key=lambda f: (f.model.tiers.get("chat", 0), f.model.params_total_b),
                        reverse=True)
    else:
        candidates.sort(key=lambda f: (f.model.tiers.get("chat", 0), -f.model.params_total_b),
                        reverse=True)
    return candidates[0]


def _use_tier(model: Model, use: str) -> int:
    if use == "vision":
        return max(model.tiers.get("vision", 0), model.tiers.get("ocr", 0))
    return model.tiers.get(use, 0)


def recommend(
    models: List[Model],
    vram_mib: int,
    ram_mib: int,
    context: int = 32768,
    use: str = "chat",
    unified: bool = False,
    limit: int = 5,
    require_tier: bool = False,
) -> List[Fit]:
    rows = []
    for model in models:
        tier = _use_tier(model, use)
        if require_tier and tier <= 0:
            continue
        fit = best_quant(model, vram_mib, ram_mib, context, unified)
        if fit is None or fit.status == "no":
            continue
        rows.append(fit)
    rows.sort(
        key=lambda f: (
            _use_tier(f.model, use),
            _status_rank(f.status),
            f.max_ctx,
            f.weights_mib,
        ),
        reverse=True,
    )
    return rows[:limit]


CLASSES = [
    ("8 GB / 16 GB RAM", 8192, 16384, False),
    ("12 GB / 32 GB RAM", 12288, 32768, False),
    ("16 GB / 32 GB RAM", 16384, 32768, False),
    ("24 GB / 64 GB RAM", 24576, 65536, False),
    ("48 GB / 128 GB RAM", 49152, 131072, False),
    ("Apple 16 GB unified", 16384, 16384, True),
    ("Apple 32 GB unified", 32768, 32768, True),
    ("Apple 64 GB unified", 65536, 65536, True),
    ("CPU only / 32 GB", 0, 32768, False),
]

MATRIX_USES = [("chat", "Chat"), ("long", "Longo"), ("code", "Código"), ("vision", "Visão/OCR")]


def matrix(models: List[Model], context: int = 32768) -> List[dict]:
    rows = []
    for label, vram, ram, unified in CLASSES:
        row = {"class": label, "vram_mib": vram, "ram_mib": ram, "unified": unified}
        for use, _title in MATRIX_USES:
            picks = recommend(models, vram, ram, context, use, unified, limit=1, require_tier=True)
            row[use] = picks[0] if picks else None
        rows.append(row)
    return rows


def matrix_markdown(models: List[Model], context: int = 32768) -> str:
    lines = [
        "| hardware | " + " | ".join(title for _use, title in MATRIX_USES) + " |",
        "|---|" + "---|" * len(MATRIX_USES),
    ]
    for row in matrix(models, context):
        cells = []
        for use, _title in MATRIX_USES:
            fit = row.get(use)
            if fit is None:
                cells.append("—")
            else:
                tag = {"full": "", "partial": " ⤓", "cpu": " CPU"}[fit.status]
                cells.append(
                    "%s %s %dK%s" % (fit.model.name, fit.quant, fit.context // 1024, tag)
                )
        lines.append("| %s | %s |" % (row["class"], " | ".join(cells)))
    lines.append("")
    lines.append("⤓ = experts offloaded to host RAM; CPU = RAM-only (slow). "
                 "Context shown is the requested target, not a measured ceiling.")
    return "\n".join(lines)
