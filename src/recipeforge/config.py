"""Centralized configuration and path resolution for RecipeForge."""

from pathlib import Path
from typing import Any, Dict

import yaml


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: Path | None = None) -> Dict[str, Any]:
    """Load experiment configuration from YAML."""
    root = get_project_root()
    path = config_path or (root / "configs" / "experiment_config.yaml")
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
