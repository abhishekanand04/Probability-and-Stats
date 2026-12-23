from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | None = None) -> dict[str, Any]:
    config_path = path or (ROOT / "config.yaml")
    with config_path.open() as handle:
        raw = yaml.safe_load(handle)
    return _expand_env(raw)


def _expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        body = value[2:-1]
        if ":-" in body:
            name, default = body.split(":-", 1)
            return os.environ.get(name, default)
        return os.environ.get(body, "")
    return value


def resolve_path(relative: str) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else ROOT / path
