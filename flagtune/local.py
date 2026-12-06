"""Find a model in a folder of weights, without downloading anything."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Union

DEFAULT_WEIGHTS = Path("~/Downloads").expanduser()
MIN_GROUP_BYTES = 50 * 1024 * 1024
SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)


class WeightsError(Exception):
    pass


def _groups(files: List[Path]) -> dict:
    groups = {}
    for f in files:
        m = SHARD.search(f.name)
        key = f.name[:m.start()] if m else f.name
        groups.setdefault(key, []).append(f)
    return groups


def resolve_model_path(path: Union[str, Path] = DEFAULT_WEIGHTS) -> str:
    """Return the first shard of the one model in `path`.

    A directory with a main file and an mmproj/MTP sibling resolves to the
    main file; a directory with more than one real model is ambiguous and
    must be narrowed by the caller.
    """
    p = Path(path).expanduser()
    if p.is_file():
        if "mmproj" in p.name.lower():
            raise WeightsError("%s is a vision projector, not a model" % p)
        return str(p)
    if not p.is_dir():
        raise WeightsError(
            "not a file or directory: %s (pass a .gguf or a folder of weights)" % p
        )

    files = [
        f for f in p.rglob("*.gguf")
        if f.is_file() and "mmproj" not in f.name.lower()
    ]
    if not files:
        raise WeightsError("no .gguf under %s (put one there, or pass the file)" % p)

    groups = _groups(files)
    ranked = sorted(
        groups.items(),
        key=lambda kv: sum(f.stat().st_size for f in kv[1]),
        reverse=True,
    )
    real = [
        (key, items) for key, items in ranked
        if sum(f.stat().st_size for f in items) >= MIN_GROUP_BYTES
    ]
    if len(real) > 1:
        top = ", ".join(
            "%s (%.1f GB)" % (key, sum(f.stat().st_size for f in items) / 1e9)
            for key, items in real[:4]
        )
        raise WeightsError(
            "more than one model under %s: %s; pass the .gguf (first shard) explicitly"
            % (p, top)
        )
    chosen = real[0][1] if real else ranked[0][1]
    first = next((f for f in chosen if re.search(r"-00001-of-", f.name, re.I)), None)
    return str(first or chosen[0])
