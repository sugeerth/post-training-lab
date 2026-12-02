"""YAML config loader with env interpolation and CLI overrides."""
import os
import re
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _interp(val: Any) -> Any:
    if isinstance(val, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), ""), val)
    if isinstance(val, dict):
        return {k: _interp(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_interp(v) for v in val]
    return val


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return _interp(raw or {})


def _coerce(s: str) -> Any:
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    if s.lower() in ("none", "null"):
        return None
    try:
        if "." in s or "e" in s.lower():
            return float(s)
        return int(s)
    except ValueError:
        return s


def _set_path(d: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def merge_cli_overrides(cfg: dict, args) -> dict:
    overrides = getattr(args, "set", None) or []
    for item in overrides:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        _set_path(cfg, k.strip(), _coerce(v.strip()))
    return cfg
