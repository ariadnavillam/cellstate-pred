from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: Path) -> dict[str, Any]:
    """Load a YAML config file and return a plain dict.

    This is intentionally lightweight: validation and richer dataclasses
    live in other modules.
    """
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    return cfg


class ProjectPaths:
    root_dir = Path(__file__).resolve().parent.parent.parent
    src_dir = root_dir / "src"
    model_dir = root_dir / "model"
    config_dir = root_dir / "configs"
