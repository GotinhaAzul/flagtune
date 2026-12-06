"""The model library: what is installed, bringing your own, and taking it out.

Every model flagtune knows about is a folder under the models root with a
`model.json` manifest and, once tuned, a `profile.json`. The manifest lists the
GGUF files. A relative path lives inside that folder (a catalog download or a
copied import); an absolute path is a *linked* model that stays where the owner
keeps it, so flagtune never moves or deletes it.

Going out is the reverse: a bundle folder (or a streamed .tar) with the
weights, the tuned profile, a `run.sh` that starts llama-server with the
measured flags, an Ollama Modelfile and a README. Nothing in it needs flagtune.
"""

from __future__ import annotations

import io
import json
import os
import re
import shlex
import shutil
import tarfile
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from . import local as local_mod

MIN_MODEL_BYTES = 50 * 1024 * 1024
SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
QUANT = re.compile(
    r"(?i)(?:^|[-_.])((?:I?Q[1-8](?:_[0-9A-Z]{1,3}){0,3})|BF16|F16|F32|FP8|MXFP4(?:_MOE)?)(?=$|[-_.])"
)
COPY_CHUNK = 8 << 20
DEFAULT_CONTEXT = 32768


class LibraryError(Exception):
    pass


def read_json(path: Path) -> Optional[dict]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9._-]+", "-", str(text).lower()).strip("-._")
    s = re.sub(r"-{2,}", "-", s)
    return s[:64] or "model"


def unique_id(root: Path, base: str) -> str:
    base = slugify(base)
    ident, n = base, 2
    while (Path(root) / ident).exists():
        ident = "%s-%d" % (base, n)
        n += 1
    return ident


def model_stem(name: str) -> str:
    """File name without .gguf and without the -0000N-of-0000M shard suffix."""
    m = SHARD.search(name)
    if m:
        return name[:m.start()]
    return name[:-5] if name.lower().endswith(".gguf") else name


def guess_quant(name: str) -> str:
    found = QUANT.findall(model_stem(Path(name).name))
    return found[-1].upper() if found else ""


def pretty_name(stem: str) -> str:
    q = guess_quant(stem + ".gguf")
    if q:
        stem = re.sub(r"[-_.]" + re.escape(q) + r"$", "", stem, flags=re.I) or stem
    return stem


def shard_set(first: Path) -> List[Path]:
    """Every shard of a split GGUF (or just the file); refuses an incomplete set."""
    first = Path(first)
    m = SHARD.search(first.name)
    if not m:
        return [first]
    total = int(m.group(2))
    prefix = first.name[:m.start()]
    out = []
    for i in range(1, total + 1):
        p = first.with_name("%s-%05d-of-%05d.gguf" % (prefix, i, total))
        if not p.is_file():
            raise LibraryError("incomplete split model: %s is missing" % p.name)
        out.append(p)
    return out


def mmproj_for(first: Path) -> Optional[Path]:
    """The one vision projector next to a model, if there is exactly one."""
    found = sorted(p for p in Path(first).parent.glob("*.gguf") if "mmproj" in p.name.lower())
    return found[0] if len(found) == 1 else None


def _size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


# --------------------------------------------------------------------------
# what is installed


def installed_models(models_dir: Path) -> List[dict]:
    """Every folder under models_dir with a model.json and/or profile.json."""
    from . import serve as serve_mod

    out = []
    root = Path(models_dir)
    if not root.is_dir():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        manifest = read_json(d / "model.json")
        profile_path = d / "profile.json"
        profile = read_json(profile_path) if profile_path.is_file() else None
        if manifest is None and profile is None:
            continue
        files = (manifest or {}).get("files") or []
        have = total = 0
        complete = bool(files)
        mains, mmproj, paths = [], None, []
        external = False
        for f in files:
            rel = str(f.get("path", ""))
            p = d / rel  # an absolute path stays absolute
            external = external or Path(rel).is_absolute()
            size = int(f.get("size") or 0)
            got = _size(p) if p.is_file() else 0
            total += size or got
            have += min(got, size) if size else got
            if not p.is_file() or (size and got != size):
                complete = False
            paths.append(str(p))
            if "mmproj" in Path(rel).name.lower():
                mmproj = mmproj or str(p)
            else:
                mains.append(str(p))
        model_path = None
        if mains:
            model_path = sorted(mains)[0]
        elif profile:
            model_path = serve_mod._profile_model(profile)
            complete = bool(model_path and Path(model_path).is_file())
            if model_path:
                paths = [model_path]
                total = have = _size(Path(model_path))
                external = True
        result = (profile or {}).get("result") or {}
        m = manifest or {}
        source = m.get("source") or ("catalog" if manifest and not m.get("custom") else "local")
        out.append({
            "id": d.name,
            "dir": str(d),
            "catalog_id": m.get("model") or d.name,
            "name": m.get("name") or (pretty_name(model_stem(Path(model_path).name)) if model_path else d.name),
            "quant": m.get("quant") or (guess_quant(model_path) if model_path else ""),
            "context": serve_mod._profile_context(profile or {}) or m.get("context"),
            "native_ctx": m.get("native_ctx"),
            "model_path": model_path,
            "mmproj": mmproj,
            "paths": paths,
            "complete": complete,
            "bytes_done": have,
            "bytes_total": total,
            "custom": bool(m.get("custom")) or manifest is None,
            "source": source,
            "repo": m.get("repo") or "",
            "linked": external,
            "origin": m.get("origin") or "",
            "tuned": profile is not None,
            "profile_path": str(profile_path) if profile else None,
            "preset": _preset_name(profile),
            "gpu": ((profile or {}).get("hardware") or {}).get("gpu"),
            "decode_tok_s": result.get("decode_tok_s"),
            "prefill_tok_s": result.get("prefill_tok_s"),
            "command": result.get("command"),
            "flags": result.get("flags"),
            "validated": result.get("validated"),
            "tune_elapsed_s": result.get("elapsed_s"),
            "stopped": result.get("stopped"),
            "mtime": max(_mtime(d / "model.json"), _mtime(profile_path)),
        })
    return out


def _preset_name(profile: Optional[dict]) -> Optional[str]:
    preset = (profile or {}).get("preset")
    return preset.get("name") if isinstance(preset, dict) else preset


def find(models_dir: Path, ident: str) -> Optional[dict]:
    return next((m for m in installed_models(models_dir) if m["id"] == ident), None)


def owner_of(models_dir: Path, path: Path) -> Optional[dict]:
    """The installed entry that already points at this file, if any."""
    try:
        target = Path(path).resolve()
    except OSError:
        return None
    for m in installed_models(models_dir):
        for p in m["paths"]:
            try:
                if Path(p).resolve() == target:
                    return m
            except OSError:
                continue
    return None


# --------------------------------------------------------------------------
# fit for models that are not in the catalog, from the GGUF header


_GGUF_CACHE: Dict[Tuple[str, int, float], dict] = {}


def gguf_facts(path: str) -> Optional[dict]:
    """Architecture, native context, MoE and KV slope read from the GGUF header."""
    from .gguf import read_model

    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return None
    key = (str(p), st.st_size, st.st_mtime)
    if key in _GGUF_CACHE:
        return _GGUF_CACHE[key]
    try:
        info = read_model(str(p))
        kv_1k = info.kv_bytes_per_token("q8_0") * 1000.0 / (1024.0 * 1024.0)
        facts = {
            "arch": info.arch,
            "native_ctx": info.context_length,
            "moe": info.is_moe,
            "layers": info.block_count,
            "size_bytes": info.size_bytes,
            "kv_mib_per_1k": round(kv_1k, 3),
            "summary": info.summary(),
        }
    except Exception:  # noqa: BLE001 - any header we cannot read means "unknown"
        facts = None
    _GGUF_CACHE[key] = facts
    return facts


def custom_fit(path: str, vram_mib: int, ram_mib: int, unified: bool, context: int = 0) -> Optional[dict]:
    """catalog.fit_model + fit_grade for any GGUF, so own models get the same badges."""
    from . import catalog as catalog_mod

    facts = gguf_facts(path)
    if not facts:
        return None
    native = int(facts.get("native_ctx") or DEFAULT_CONTEXT)
    model = catalog_mod.Model(
        id="custom", name=Path(path).name, repo="", params_total_b=0.0, params_active_b=0.0,
        moe=bool(facts["moe"]), license="", native_ctx=native, practical_ctx=native, modalities=[],
        quants={"gguf": facts["size_bytes"] / 1e9}, kv_mib_per_1k=max(0.001, facts["kv_mib_per_1k"]),
        kv_source="gguf", tiers={}, evidence="", notes="",
    )
    ctx = context or min(DEFAULT_CONTEXT, native)
    fit = catalog_mod.fit_model(model, "gguf", vram_mib, ram_mib, ctx, unified)
    return {
        "grade": catalog_mod.fit_grade(fit, vram_mib, ram_mib, unified),
        "status": fit.status,
        "reason": fit.reason,
        "context": fit.context,
        "max_ctx": fit.max_ctx,
        "native_ctx": native,
        "total_gib": round(fit.total_mib / 1024.0, 1),
        "host_gib": round(fit.host_mib / 1024.0, 1),
        "headroom_gib": round(fit.headroom_mib / 1024.0, 1),
        "moe": bool(facts["moe"]),
        "arch": facts["arch"],
    }


# --------------------------------------------------------------------------
# bring your own: register a file in place, or copy it in


def _manifest_for(ident: str, name: str, first: Path, files: List[Path], linked: bool,
                  source: str, origin: str, repo: str = "") -> dict:
    facts = gguf_facts(str(first)) or {}
    native = facts.get("native_ctx")
    return {
        "model": ident,
        "name": name,
        "custom": True,
        "source": source,
        "repo": repo,
        "origin": origin,
        "quant": guess_quant(first.name),
        "context": min(DEFAULT_CONTEXT, int(native)) if native else DEFAULT_CONTEXT,
        "native_ctx": native,
        "arch": facts.get("arch"),
        "added": int(time.time()),
        "files": [{"path": str(p) if linked else p.name, "size": _size(p), "sha256": ""} for p in files],
    }


def resolve_source(path: str) -> Tuple[Path, List[Path]]:
    """First shard plus every file to take along (all shards, the mmproj)."""
    try:
        first = Path(local_mod.resolve_model_path(path)).resolve()
    except local_mod.WeightsError as e:
        raise LibraryError(str(e))
    files = shard_set(first)
    mm = mmproj_for(first)
    if mm is not None:
        files.append(mm.resolve())
    return first, files


def register_local(models_dir: Path, path: str, name: str = "", profile: Optional[str] = None) -> dict:
    """Link a GGUF where it is: write a manifest pointing at it, copy nothing."""
    first, files = resolve_source(path)
    taken = owner_of(models_dir, first)
    if taken is not None:
        raise LibraryError("already in flagtune as %s" % taken["id"])
    stem = model_stem(first.name)
    display = name.strip() or pretty_name(stem)
    root = Path(models_dir)
    root.mkdir(parents=True, exist_ok=True)
    ident = unique_id(root, name or stem)
    dest = root / ident
    dest.mkdir()
    manifest = _manifest_for(ident, display, first, files, True, "local", str(first))
    (dest / "model.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if profile:
        data = read_json(Path(profile).expanduser())
        if data is None:
            raise LibraryError("cannot read profile %s" % profile)
        (dest / "profile.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return find(root, ident) or {"id": ident}


def copy_file(src: Path, dst: Path, progress: Optional[Callable[[int], None]] = None, cancel=None) -> None:
    """Chunked copy that reports bytes and stops between chunks on cancel."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    done = 0
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            if cancel is not None and cancel.is_set():
                raise LibraryCancelled("cancelled")
            chunk = fi.read(COPY_CHUNK)
            if not chunk:
                break
            fo.write(chunk)
            done += len(chunk)
            if progress:
                progress(done)
    os.replace(tmp, dst)
    try:
        shutil.copystat(src, dst)
    except OSError:
        pass


class LibraryCancelled(LibraryError):
    pass


def copy_in(models_dir: Path, path: str, name: str = "",
            progress: Optional[Callable[[int, int, str], None]] = None, cancel=None) -> dict:
    """Copy a GGUF (all shards + mmproj) into the library; the source is untouched."""
    first, files = resolve_source(path)
    root = Path(models_dir)
    root.mkdir(parents=True, exist_ok=True)
    stem = model_stem(first.name)
    ident = unique_id(root, name or stem)
    dest = root / ident
    total = sum(_size(p) for p in files)
    free = shutil.disk_usage(str(root)).free
    if total + (512 << 20) > free:
        raise LibraryError("not enough disk: need %.1f GB, %.1f GB free" % (total / 1e9, free / 1e9))
    dest.mkdir()
    base = [0]
    try:
        for p in files:
            copy_file(p, dest / p.name,
                      (lambda n, p=p: progress(base[0] + n, total, p.name)) if progress else None, cancel)
            base[0] += _size(p)
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    manifest = _manifest_for(ident, name.strip() or pretty_name(stem), dest / first.name,
                             [dest / p.name for p in files], False, "local", str(first))
    (dest / "model.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return find(root, ident) or {"id": ident}


def write_hf_manifest(dest: Path, ident: str, repo: str, files, name: str = "") -> None:
    """Manifest for a Hugging Face repo that is not in the catalog (BYO download)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    mains = [f for f in files if "mmproj" not in f.path.lower()]
    first_name = Path(mains[0].path if mains else files[0].path).name
    old = read_json(dest / "model.json") or {}
    quant = guess_quant(first_name)
    display = name.strip() or old.get("name") or "%s %s" % (repo.split("/")[-1].replace("-GGUF", "").replace("-gguf", ""), quant)
    manifest = {
        "model": ident, "name": display.strip(), "custom": True, "source": "hf", "repo": repo,
        "origin": "https://huggingface.co/%s" % repo, "quant": quant,
        "context": old.get("context"), "native_ctx": old.get("native_ctx"),
        "added": old.get("added") or int(time.time()),
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in files],
    }
    first = dest / (mains[0].path if mains else files[0].path)
    if first.is_file():
        facts = gguf_facts(str(first)) or {}
        if facts.get("native_ctx"):
            manifest["native_ctx"] = facts["native_ctx"]
            manifest["context"] = min(DEFAULT_CONTEXT, int(facts["native_ctx"]))
            manifest["arch"] = facts.get("arch")
    (dest / "model.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def hf_entry_for(models_dir: Path, repo: str, paths: Iterable[str]) -> Optional[dict]:
    """An earlier (maybe partial) download of the same files, to resume into."""
    wanted = sorted(paths)
    root = Path(models_dir)
    if not root.is_dir():
        return None
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        m = read_json(d / "model.json") or {}
        if m.get("repo") == repo and sorted(f.get("path") for f in m.get("files") or []) == wanted:
            return {"id": d.name, "dir": str(d)}
    return None


def hf_groups(tree: Iterable[dict]) -> dict:
    """The GGUF choices in a Hugging Face repo: one row per model file / shard set."""
    rows: Dict[str, dict] = {}
    mmproj = []
    for e in tree:
        path = str(e.get("path") or "")
        if not path.lower().endswith(".gguf"):
            continue
        size = int(e.get("size") or 0)
        if "mmproj" in path.lower():
            mmproj.append({"path": path, "size": size})
            continue
        m = SHARD.search(path)
        key = path[:m.start()] if m else path
        row = rows.setdefault(key, {"key": key, "files": [], "size": 0, "shards": int(m.group(2)) if m else 1})
        row["files"].append(path)
        row["size"] += size
    out = []
    for key, row in rows.items():
        row["files"].sort()
        name = Path(row["files"][0]).name
        row["quant"] = guess_quant(name) or model_stem(name)
        row["label"] = model_stem(name)
        row["complete"] = len(row["files"]) == row["shards"]
        row["mtp"] = "mtp" in name.lower()
        out.append(row)
    out.sort(key=lambda r: (r["mtp"], r["size"]))
    return {"groups": out, "mmproj": sorted(mmproj, key=lambda r: r["size"])}


def rough_fit(size_bytes: int, vram_mib: int, ram_mib: int, unified: bool) -> str:
    """Weights-only verdict for a file we have not downloaded yet."""
    need = size_bytes / (1024.0 * 1024.0) + 768 + 1024  # weights + overhead + a modest KV
    vram_cap = (ram_mib - 4096) if unified else (vram_mib - 512)
    ram_cap = ram_mib - 1024
    if vram_mib > 0 and need <= vram_cap:
        return "full"
    if need <= vram_cap + ram_cap * 0.65 and vram_mib > 0:
        return "partial"
    if need <= ram_cap * 0.95:
        return "cpu"
    return "no"


# --------------------------------------------------------------------------
# found on this machine


SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "blobs", ".Trash", "proc", "sys"}


def default_scan_roots(extra: Iterable[str] = ()) -> List[Path]:
    home = Path.home()
    roots = [local_mod.DEFAULT_WEIGHTS, home / "Downloads", home / "models", home / "Models",
             home / ".cache" / "huggingface" / "hub", home / ".lmstudio" / "models",
             home / ".cache" / "lm-studio" / "models", home / "llama.cpp" / "models"]
    env = os.environ.get("FLAGTUNE_SCAN", "")
    roots += [Path(p) for p in env.split(os.pathsep) if p.strip()]
    roots += [Path(p) for p in extra if str(p).strip()]
    seen, out = set(), []
    for r in roots:
        r = Path(r).expanduser()
        if str(r) not in seen:
            seen.add(str(r))
            out.append(r)
    return out


def _label_for(path: Path) -> str:
    for part in path.parts:
        if part.startswith("models--"):
            return part[len("models--"):].replace("--", "/")
    return ""


def scan(roots: Iterable[Path], models_dir: Optional[Path] = None, max_depth: int = 6,
         limit: int = 200) -> List[dict]:
    """GGUF models under the usual folders, grouped by shard set, biggest first."""
    owned = set()
    if models_dir is not None:
        for m in installed_models(models_dir):
            for p in m["paths"]:
                try:
                    owned.add(str(Path(p).resolve()))
                except OSError:
                    pass
        try:
            skip_root = Path(models_dir).resolve()
        except OSError:
            skip_root = None
    else:
        skip_root = None
    groups: Dict[Tuple[str, str], dict] = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        base_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            d = Path(dirpath)
            if skip_root is not None and (d == skip_root or skip_root in d.parents):
                dirnames[:] = []
                continue
            if len(d.parts) - base_depth >= max_depth:
                dirnames[:] = []
            dirnames[:] = [n for n in dirnames if n not in SKIP_DIRS and not (n.startswith(".") and d != root)]
            for fn in filenames:
                if not fn.lower().endswith(".gguf") or "mmproj" in fn.lower():
                    continue
                p = d / fn
                m = SHARD.search(fn)
                if m and int(m.group(1)) != 1:
                    key = (str(d), fn[:m.start()])
                    g = groups.setdefault(key, {"files": []})
                    g["files"].append(p)
                    continue
                key = (str(d), fn[:m.start()] if m else fn)
                g = groups.setdefault(key, {"files": []})
                g["first"] = p
                g["files"].append(p)
    out = []
    for (_d, _k), g in groups.items():
        first = g.get("first")
        if first is None:
            continue
        size = sum(_size(p) for p in g["files"])
        if size < MIN_MODEL_BYTES:
            continue
        try:
            resolved = str(first.resolve())
        except OSError:
            continue
        stem = model_stem(first.name)
        out.append({
            "path": str(first),
            "name": pretty_name(stem),
            "file": first.name,
            "quant": guess_quant(first.name),
            "dir": str(first.parent),
            "label": _label_for(first),
            "bytes": size,
            "shards": len(g["files"]),
            "registered": resolved in owned,
            "mtime": int(_mtime(first)),
        })
    out.sort(key=lambda r: (r["registered"], -r["mtime"]))
    return out[:limit]


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


# --------------------------------------------------------------------------
# taking a model out


def _strip(argv: List[str]) -> List[str]:
    from . import serve as serve_mod

    args = list(argv)
    if args and Path(args[0]).name.startswith("llama-server"):
        args = args[1:]
    args = serve_mod._strip_server_flags(args)
    out, skip = [], False
    for a in args:  # drop the model and projector; they are added back with the right path
        if skip:
            skip = False
            continue
        if a in ("-m", "--model", "--mmproj", "--alias", "-a"):
            skip = True
            continue
        out.append(a)
    return out


def tuned_args(entry: dict) -> List[str]:
    """llama-server flags without binary, model, host or port."""
    profile = read_json(Path(entry["profile_path"])) if entry.get("profile_path") else None
    command = ((profile or {}).get("result") or {}).get("command") or []
    args = _strip(command)
    if not args:
        args = ["-c", str(entry.get("context") or DEFAULT_CONTEXT), "-ngl", "99", "-fa", "on",
                "-ctk", "q8_0", "-ctv", "q8_0"]
    return args


def _pairs(args: List[str]) -> List[List[str]]:
    out: List[List[str]] = []
    for a in args:
        if out and not a.startswith("-") or (out and re.fullmatch(r"-\d+(\.\d+)?", a) and len(out[-1]) == 1):
            out[-1].append(a)
        else:
            out.append([a])
    return out


def shell_command(entry: dict, server: str = "llama-server", host: str = "127.0.0.1", port: int = 8080) -> str:
    parts = [server, "-m", entry["model_path"]]
    if entry.get("mmproj"):
        parts += ["--mmproj", entry["mmproj"]]
    parts += tuned_args(entry) + ["--host", host, "--port", str(port)]
    return " ".join(shlex.quote(str(p)) for p in parts)


def _header(entry: dict) -> List[str]:
    lines = ["%s%s" % (entry.get("name") or entry["id"], (" · " + entry["quant"]) if entry.get("quant") else "")]
    if entry.get("tuned"):
        bits = []
        if entry.get("decode_tok_s"):
            bits.append("%.1f tok/s decode" % entry["decode_tok_s"])
        if entry.get("prefill_tok_s"):
            bits.append("%.0f tok/s prefill" % entry["prefill_tok_s"])
        if entry.get("context"):
            bits.append("context %d" % int(entry["context"]))
        lines.append("Tuned by flagtune on the machine that measured it: " + ", ".join(bits) + ".")
        lines.append("On other hardware these flags are a starting point; run `flagtune tune` there.")
    else:
        lines.append("Not tuned yet: conservative flags (all layers on the GPU, 8-bit KV).")
    return lines


def run_script(entry: dict, bundle: bool = False) -> str:
    """A POSIX sh launcher; in a bundle the paths are relative to the script."""
    def model_ref(p: str) -> str:
        return '"$DIR/%s"' % Path(p).name.replace('"', '\\"') if bundle else shlex.quote(p)

    lines = ["#!/bin/sh"] + ["# " + l for l in _header(entry)] + [
        "#",
        "# Serves an OpenAI-compatible API on http://$HOST:$PORT/v1 (default 127.0.0.1:8080).",
        "#   LLAMA_SERVER=/path/to/llama-server HOST=0.0.0.0 PORT=8080 ./run.sh [extra llama-server flags]",
        "set -e",
    ]
    if bundle:
        lines.append('DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)')
    body = ['exec "${LLAMA_SERVER:-llama-server}"', "-m " + model_ref(entry["model_path"])]
    if entry.get("mmproj"):
        body.append("--mmproj " + model_ref(entry["mmproj"]))
    body += [" ".join(shlex.quote(x) for x in pair) for pair in _pairs(tuned_args(entry))]
    body += ['--host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" "$@"']
    lines.append(" \\\n  ".join(body))
    return "\n".join(lines) + "\n"


def _flag(args: List[str], *names: str) -> Optional[str]:
    for i, a in enumerate(args):
        if a in names and i + 1 < len(args):
            return args[i + 1]
    return None


def modelfile(entry: dict, bundle: bool = False) -> str:
    args = tuned_args(entry)
    src = "./" + Path(entry["model_path"]).name if bundle else entry["model_path"]
    lines = ["# Ollama: ollama create %s -f Modelfile" % entry["id"]]
    if SHARD.search(Path(entry["model_path"]).name):
        lines.append("# Split GGUF: merge it first (llama-gguf-split --merge first-shard.gguf out.gguf)")
        lines.append("# and point FROM at the merged file.")
    lines.append("FROM %s" % src)
    ctx = _flag(args, "-c", "--ctx-size")
    if ctx:
        lines.append("PARAMETER num_ctx %s" % ctx)
    ngl = _flag(args, "-ngl", "--n-gpu-layers", "--gpu-layers")
    if ngl and ngl.isdigit():
        lines.append("PARAMETER num_gpu %s" % ngl)
    threads = _flag(args, "-t", "--threads")
    if threads and threads.isdigit():
        lines.append("PARAMETER num_thread %s" % threads)
    return "\n".join(lines) + "\n"


def llama_swap(entry: dict, server: str = "llama-server") -> str:
    parts = [server, "--port", "${PORT}", "-m", entry["model_path"]]
    if entry.get("mmproj"):
        parts += ["--mmproj", entry["mmproj"]]
    parts += tuned_args(entry)
    cmd = " ".join(shlex.quote(p) if p != "${PORT}" else p for p in parts)
    return 'models:\n  "%s":\n    cmd: |\n      %s\n' % (entry["id"], cmd)


def readme(entry: dict) -> str:
    files = [Path(p).name for p in entry["paths"]]
    return "\n".join(_header(entry) + [
        "",
        "Files:",
    ] + ["  " + f for f in files] + [
        "",
        "Run it with llama.cpp:     ./run.sh",
        "Use it from Ollama:        ollama create %s -f Modelfile" % entry["id"],
        "Bring it back to flagtune: flagtune import %s" % (files[0] if files else "MODEL.gguf"),
        "",
        "profile.json holds every measurement behind these flags.",
    ]) + "\n"


def export_info(entry: dict, server: str = "llama-server") -> dict:
    return {
        "id": entry["id"],
        "name": entry.get("name"),
        "linked": bool(entry.get("linked")),
        "paths": entry["paths"],
        "bytes": entry.get("bytes_total") or 0,
        "command": shell_command(entry, server),
        "run_sh": run_script(entry),
        "modelfile": modelfile(entry),
        "llama_swap": llama_swap(entry, server),
        "profile_path": entry.get("profile_path"),
        "dir": entry.get("dir"),
    }


def _bundle_texts(entry: dict) -> Dict[str, Tuple[str, int]]:
    texts = {
        "run.sh": (run_script(entry, bundle=True), 0o755),
        "Modelfile": (modelfile(entry, bundle=True), 0o644),
        "README.txt": (readme(entry), 0o644),
    }
    manifest = read_json(Path(entry["dir"]) / "model.json") or {}
    manifest = dict(manifest, files=[{"path": Path(p).name, "size": _size(Path(p)), "sha256": ""}
                                     for p in entry["paths"]])
    manifest.pop("origin", None)
    texts["model.json"] = (json.dumps(manifest, indent=2) + "\n", 0o644)
    if entry.get("profile_path"):
        prof = read_json(Path(entry["profile_path"]))
        if prof is not None:
            texts["profile.json"] = (json.dumps(prof, indent=2) + "\n", 0o644)
    return texts


def export_bundle(entry: dict, dest_root: Path, move: bool = False, models_dir: Optional[Path] = None,
                  progress: Optional[Callable[[int, int, str], None]] = None, cancel=None) -> Path:
    """Copy (or move) a model and its launch files into dest_root/<id>/.

    Moving only applies to weights flagtune owns; a linked model's files are
    always copied, never taken from where the owner keeps them. After a move
    the library entry is removed because its weights are gone.
    """
    if not entry.get("complete"):
        raise LibraryError("the download is not complete")
    dest_root = Path(dest_root).expanduser()
    if not dest_root.is_absolute():
        raise LibraryError("use an absolute destination folder")
    dest = dest_root / entry["id"]
    if dest.exists() and any(dest.iterdir()):
        raise LibraryError("%s already exists and is not empty" % dest)
    move = move and not entry.get("linked")
    srcs = [Path(p) for p in entry["paths"]]
    total = sum(_size(p) for p in srcs)
    dest.mkdir(parents=True, exist_ok=True)
    same_fs = False
    try:
        same_fs = os.stat(str(srcs[0])).st_dev == os.stat(str(dest)).st_dev
    except (OSError, IndexError):
        pass
    if not (move and same_fs):
        free = shutil.disk_usage(str(dest)).free
        if total + (256 << 20) > free:
            raise LibraryError("not enough disk at %s: need %.1f GB, %.1f GB free" % (dest, total / 1e9, free / 1e9))
    texts = _bundle_texts(entry)  # before moving: the profile path still resolves
    base = [0]
    for p in srcs:
        target = dest / p.name
        if move and same_fs:
            os.replace(p, target)
            base[0] += _size(target)
            if progress:
                progress(base[0], total, p.name)
            continue
        copy_file(p, target, (lambda n, p=p: progress(base[0] + n, total, p.name)) if progress else None, cancel)
        base[0] += _size(p)
        if move:
            p.unlink()
    for name, (text, mode) in texts.items():
        f = dest / name
        f.write_text(text, encoding="utf-8")
        os.chmod(f, mode)
    if move and models_dir is not None:
        reg = Path(entry["dir"])
        if reg.parent.resolve() == Path(models_dir).resolve():
            shutil.rmtree(reg, ignore_errors=True)
    return dest


def stream_tar(entry: dict, fileobj) -> None:
    """Write <id>/{weights, run.sh, Modelfile, profile.json, README.txt} as a tar stream."""
    root = entry["id"]
    with tarfile.open(fileobj=fileobj, mode="w|", format=tarfile.PAX_FORMAT, copybufsize=1 << 20) as tar:
        for name, (text, mode) in _bundle_texts(entry).items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo("%s/%s" % (root, name))
            info.size, info.mode, info.mtime = len(data), mode, int(time.time())
            tar.addfile(info, io.BytesIO(data))
        for p in entry["paths"]:
            p = Path(p)
            info = tar.gettarinfo(str(p), arcname="%s/%s" % (root, p.name))
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with open(p, "rb") as f:
                tar.addfile(info, f)


def remove(models_dir: Path, ident: str) -> dict:
    """Delete one library folder. Linked weights are outside it and stay."""
    entry = find(models_dir, ident)
    if entry is None:
        raise LookupError("not installed: %s" % ident)
    if Path(entry["id"]).name != entry["id"]:
        raise LibraryError("invalid model name")
    root = Path(models_dir).expanduser().resolve()
    dest = (root / entry["id"]).resolve()
    if dest.parent != root or dest.is_symlink() or not dest.is_dir():
        raise LibraryError("invalid model path")
    freed = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file() and not p.is_symlink())
    shutil.rmtree(dest)
    kept = [p for p in entry["paths"] if not Path(p).resolve().is_relative_to(dest)] if entry.get("linked") else []
    return {"ok": True, "id": entry["id"], "freed_bytes": freed, "kept": kept, "linked": bool(entry.get("linked"))}


# --------------------------------------------------------------------------
# plugging a harness in


def connect_snippets(base_url: str, models: List[dict], key_required: bool = False) -> List[dict]:
    """Copy-paste config for the usual OpenAI-compatible clients."""
    base = base_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    model = models[0]["id"] if models else "MODEL_ID"
    key = "$FLAGTUNE_API_KEY" if key_required else "flagtune"
    key_lit = "<your key>" if key_required else "flagtune"
    opencode_models = {m["id"]: {"name": m.get("name") or m["id"]} for m in models} or {model: {"name": model}}
    opencode = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "flagtune": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "flagtune (local)",
                "options": {"baseURL": base, "apiKey": "{env:FLAGTUNE_API_KEY}" if key_required else "flagtune"},
                "models": opencode_models,
            }
        },
    }
    auth = ' -H "Authorization: Bearer %s"' % key
    return [
        {"id": "env", "title": "Environment (OpenAI SDKs, most harnesses)", "lang": "sh", "text":
            "export OPENAI_BASE_URL=%s\nexport OPENAI_API_BASE=%s\nexport OPENAI_API_KEY=%s\nexport OPENAI_MODEL=%s\n"
            % (base, base, key, model)},
        {"id": "curl", "title": "curl", "lang": "sh", "text":
            "curl %s/chat/completions \\\n  -H \"Content-Type: application/json\"%s \\\n"
            "  -d '{\"model\": \"%s\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello\"}]}'\n"
            % (base, auth, model)},
        {"id": "python", "title": "Python (openai)", "lang": "python", "text":
            "from openai import OpenAI\n\nclient = OpenAI(base_url=\"%s\", api_key=\"%s\")\n"
            "reply = client.chat.completions.create(\n    model=\"%s\",\n"
            "    messages=[{\"role\": \"user\", \"content\": \"Hello\"}],\n)\nprint(reply.choices[0].message.content)\n"
            % (base, key_lit, model)},
        {"id": "opencode", "title": "OpenCode (opencode.json)", "lang": "json",
         "text": json.dumps(opencode, indent=2) + "\n"},
        {"id": "aider", "title": "aider", "lang": "sh", "text":
            "aider --model openai/%s --openai-api-base %s --openai-api-key %s\n" % (model, base, key)},
    ]
