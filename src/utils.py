"""Shared utilities: configuration, logging, reproducibility, device selection."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

if TYPE_CHECKING:
    import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a logger using the project-wide format (root configured once)."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format=_LOG_FORMAT)
    return logging.getLogger(name)


def load_config(path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load the YAML config, resolving a relative path against the project root."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open() as f:
        return yaml.safe_load(f)


def resolve_path(path: str | Path, *, mkdir: bool = False) -> Path:
    """Resolve a config path against the project root.

    Args:
        path: Path from the config (relative to the project root) or absolute.
        mkdir: If True, create the directory (including parents).

    Returns:
        The absolute path.
    """
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    if mkdir:
        resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (CPU and CUDA) for reproducibility."""
    # torch imported lazily so the data pipeline has no torch dependency
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> "torch.device":
    """Return the best available device: CUDA, then Apple MPS, then CPU."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
