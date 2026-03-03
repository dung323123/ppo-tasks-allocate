from __future__ import annotations

from datetime import datetime
from pathlib import Path


def with_timestamp_suffix(path: str) -> str:
    p = Path(path)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return str(p.with_name(f"{p.stem}_{stamp}{p.suffix}"))


def resolve_non_overwrite_path(path: str, allow_overwrite: bool) -> str:
    if allow_overwrite:
        return path
    p = Path(path)
    if not p.exists():
        return path
    return with_timestamp_suffix(path)


def resolve_non_overwrite_model_base(path_base: str, allow_overwrite: bool) -> str:
    if allow_overwrite:
        return path_base
    zip_path = f"{path_base}.zip"
    p = Path(zip_path)
    if not p.exists():
        return path_base
    stamped = with_timestamp_suffix(zip_path)
    return stamped[:-4] if stamped.endswith(".zip") else stamped
