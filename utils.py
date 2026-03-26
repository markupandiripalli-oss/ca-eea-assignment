from __future__ import annotations

from pathlib import Path
from typing import Any


def project_root() -> Path:
    return Path(__file__).resolve().parent


def as_clean_str(x: Any) -> str:
    if x is None or (isinstance(x, float) and str(x) == "nan"):
        return ""
    s = str(x).strip()
    return s if s else ""


def string2any(value: str) -> Any:
    """Parse a simple string config value (used by optional BaseModel.build patterns)."""
    v = value.strip()
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        if "." in v:
            return float(v)
        return int(v)
    except ValueError:
        return v
