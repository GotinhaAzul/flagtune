"""Download exactly one GGUF from a curated choice, then tune it.

The downloader is deliberately small: the Hugging Face tree API gives the
file list and sizes, `resolve/main` gives the bytes, and a `.part`-free
append/resume keeps a 30 GB shard from restarting after a dropped connection.
No huggingface_hub dependency, so the one-click path works on a bare Python.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

# HF_ENDPOINT is the standard Hugging Face mirror variable; it also lets tests
# and demos point the downloader at a local fake hub.
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
API = HF_ENDPOINT + "/api/models/%s/tree/main?recursive=true"
RESOLVE = HF_ENDPOINT + "/%s/resolve/main/%s"
DEFAULT_DIR = Path(os.environ.get("FLAGTUNE_MODELS", "~/.local/share/flagtune/models")).expanduser()
CHUNK = 1 << 20
SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)


class InstallError(Exception):
    pass


class InstallCancelled(InstallError):
    """Raised when a caller's cancel flag is set; the partial file is kept."""


@dataclass
class RemoteFile:
    path: str
    size: int
    sha256: str = ""


def _request(url: str, headers: Optional[dict] = None) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": "flagtune/0.2", **(headers or {})})


def fetch_tree(repo: str, timeout: int = 45) -> List[dict]:
    try:
        with urllib.request.urlopen(_request(API % repo), timeout=timeout) as r:
            data = json.load(r)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
        raise InstallError("cannot list %s: %s" % (repo, e))
    if not isinstance(data, list):
        raise InstallError("unexpected tree response for %s" % repo)
    return data


def _sha(entry: dict) -> str:
    lfs = entry.get("lfs") or {}
    oid = lfs.get("oid") or ""
    return oid if re.fullmatch(r"[0-9a-f]{64}", oid) else ""


def pick_files(
    tree: Iterable[dict],
    quant: Optional[str] = None,
    files: Optional[Iterable[str]] = None,
    vision: bool = False,
) -> List[RemoteFile]:
    entries = [e for e in tree if e.get("type", "file") == "file" or "size" in e]
    by_path = {e["path"]: e for e in entries}
    if files:
        wanted = list(files)
        missing = [p for p in wanted if p not in by_path]
        if missing:
            raise InstallError("not in repo: %s" % ", ".join(missing))
        chosen = [by_path[p] for p in wanted]
    else:
        if not quant:
            raise InstallError("a quant is required to choose files")
        q = quant.lower()
        chosen = [
            e for e in entries
            if e["path"].lower().endswith(".gguf")
            and q in Path(e["path"]).name.lower()
            and "mmproj" not in e["path"].lower()
        ]
        if "mtp" not in q:
            chosen = [e for e in chosen if "mtp" not in e["path"].lower()]
        if not chosen:
            quants = sorted({
                Path(e["path"]).name for e in entries
                if e["path"].lower().endswith(".gguf") and "mmproj" not in e["path"].lower()
            })
            raise InstallError("no .gguf matches %r; repo has: %s" % (
                quant, ", ".join(quants[:12]) or "no GGUF"))
    if vision:
        extra = [
            e for e in entries
            if e["path"].lower().endswith(".gguf") and "mmproj" in e["path"].lower()
        ]
        have = {e["path"] for e in chosen}
        chosen += [e for e in extra if e["path"] not in have]

    chosen.sort(key=lambda e: e["path"])
    groups: Dict[tuple, List[dict]] = {}
    for e in chosen:
        m = SHARD.search(e["path"])
        if m:
            groups.setdefault((m.group(2), e["path"][:m.start()]), []).append(e)
    for (total, prefix), rows in groups.items():
        if len(rows) != int(total):
            raise InstallError("incomplete shard set %s: %d of %s" % (
                prefix, len(rows), total))
    return [RemoteFile(e["path"], int(e.get("size") or 0), _sha(e)) for e in chosen]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK * 8), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(
    repo: str,
    remote: RemoteFile,
    dest: Path,
    progress: Optional[Callable[[RemoteFile, int, int], None]] = None,
    cancel=None,
) -> Path:
    """Download one file with resume. `cancel` is any object with is_set()
    (e.g. threading.Event); setting it stops between chunks and keeps the
    partial bytes on disk so the next call resumes with a Range request."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    if remote.size and have == remote.size:
        if remote.sha256 and sha256_file(dest) != remote.sha256:
            dest.unlink()
            have = 0
        else:
            if progress:
                progress(remote, have, remote.size)
            return dest
    if remote.size and have > remote.size:
        dest.unlink()
        have = 0

    url = RESOLVE % (repo, urllib.parse.quote(remote.path, safe="/"))
    headers = {"Range": "bytes=%d-" % have} if have else {}
    try:
        resp = urllib.request.urlopen(_request(url, headers), timeout=90)
    except (urllib.error.URLError, urllib.error.HTTPError) as e:
        raise InstallError("download failed for %s: %s" % (remote.path, e))

    append = have > 0 and getattr(resp, "status", 200) == 206
    if not append:
        have = 0
    total = remote.size or (have + int(resp.headers.get("Content-Length") or 0))
    mode = "ab" if append else "wb"
    last = 0.0
    with resp, dest.open(mode) as f:
        while True:
            if cancel is not None and cancel.is_set():
                f.flush()
                if progress:
                    progress(remote, have, total)
                raise InstallCancelled("cancelled at %d of %d bytes" % (have, total))
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            f.write(chunk)
            have += len(chunk)
            now = time.monotonic()
            if progress and now - last >= 1.0:
                progress(remote, have, total)
                last = now
    if progress:
        progress(remote, have, total)
    if remote.size and dest.stat().st_size != remote.size:
        raise InstallError("%s: expected %d bytes, got %d" % (
            remote.path, remote.size, dest.stat().st_size))
    if remote.sha256:
        got = sha256_file(dest)
        if got != remote.sha256:
            raise InstallError("%s: sha256 mismatch" % remote.path)
    return dest


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return "%.1f %s" % (n, unit)
        n /= 1000.0
    return "%.1f TB" % n


def install_files(
    repo: str,
    files: List[RemoteFile],
    dest_dir: Path,
    progress: Optional[Callable[[RemoteFile, int, int], None]] = None,
    cancel=None,
) -> List[Path]:
    out = []
    for remote in files:
        out.append(download_file(repo, remote, dest_dir / remote.path, progress, cancel))
    return out


def missing_bytes(files: List[RemoteFile], dest_dir: Path) -> int:
    """Bytes still to download, counting partial files already on disk."""
    left = 0
    for remote in files:
        path = Path(dest_dir) / remote.path
        have = path.stat().st_size if path.is_file() else 0
        if remote.size and have > remote.size:
            have = 0
        left += max(0, remote.size - have)
    return left


STATUS_LABELS = {"full": "full GPU", "partial": "offload", "cpu": "CPU", "no": "tight"}


@dataclass
class Plan:
    """What `install` will do: one model, one quant, a context and a file set."""

    model: object  # catalog.Model
    fit: object  # catalog.Fit
    quant: str
    context: int
    repo: str
    kind: Optional[str] = None
    rung: Optional[dict] = None

    @property
    def status(self) -> str:
        return STATUS_LABELS.get(getattr(self.fit, "status", ""), "tight")


def plan_install(
    models: list,
    vram_mib: int,
    ram_mib: int,
    unified: bool = False,
    model_id: Optional[str] = None,
    quant: Optional[str] = None,
    context: int = 0,
    repo: Optional[str] = None,
    preset: Optional[str] = None,
) -> Plan:
    """Choose model/quant/context exactly like `flagtune install` does."""
    from . import catalog as catalog_mod
    from .presets import get as get_preset

    preset_obj = get_preset(preset) if preset else None

    def target_context(model, fallback: int = 32768) -> int:
        if not preset_obj:
            return fallback
        if preset_obj.context is not None:
            return min(preset_obj.context, model.native_ctx)
        return model.practical_ctx or model.native_ctx

    kind = rung = None
    if model_id:
        model = next((m for m in models if m.id == model_id), None)
        if model is None:
            raise InstallError("unknown catalog model %s" % model_id)
        context = context or target_context(model)
        if quant and quant not in model.quants:
            raise InstallError("%s has quants: %s" % (model.id, ", ".join(sorted(model.quants))))
        if not quant:
            fit = catalog_mod.pick_quant(model, vram_mib, ram_mib, context, unified, "full")
            if fit is None:
                fit = catalog_mod.best_quant(model, vram_mib, ram_mib, context, unified)
            if fit is None:
                raise InstallError("%s does not fit this machine" % model.id)
            quant = fit.quant
        fit = catalog_mod.fit_model(model, quant, vram_mib, ram_mib, context, unified)
    else:
        fit, kind, rung = catalog_mod.pick_tier(models, vram_mib, ram_mib, unified)
        if fit is None:
            raise InstallError("nothing in the catalog fits this machine")
        model, quant = fit.model, fit.quant
        context = context or target_context(model, fit.context)
        fit = catalog_mod.fit_model(model, quant, vram_mib, ram_mib, context, unified)
    repo = repo or model.repo
    if not repo:
        raise InstallError("%s has no Hugging Face repo" % model.id)
    return Plan(model=model, fit=fit, quant=quant, context=context, repo=repo, kind=kind, rung=rung)


def write_manifest(dest: Path, plan: Plan, files: List[RemoteFile]) -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "model.json"
    path.write_text(json.dumps({
        "model": plan.model.id,
        "name": plan.model.name,
        "repo": plan.repo,
        "quant": plan.quant,
        "context": plan.context,
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in files],
    }, indent=2) + "\n", encoding="utf-8")
    return path
