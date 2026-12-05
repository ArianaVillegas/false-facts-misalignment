"""Config loading and run-directory layout shared by the whitebox entry points.

Every entry point is `python -m src.methods.whitebox.<script> <config.yaml> [--dotted.key=value ...]`.
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

from omegaconf import OmegaConf


def load_config(argv: list[str] | None = None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: <config.yaml> [--dotted.key=value ...]")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    overrides = OmegaConf.from_dotlist([a.removeprefix("--") for a in argv[1:]])
    return OmegaConf.merge(OmegaConf.load(argv[0]), overrides)


def slug(text: str, parts: int = 1) -> str:
    """The last `parts` path components of a model id / adapter path, filesystem-safe."""
    tail = "-".join(text.rstrip("/").split("/")[-parts:])
    return re.sub(r"[^A-Za-z0-9.]+", "-", tail).strip("-")


def run_dir(cfg) -> Path:
    """<output_root>/<run_name>: one directory per model (+ adapter) holding rollouts, probe, report."""
    name = cfg.run_name or slug(cfg.model_id) + (f"__{slug(cfg.adapter_path, 2)}" if cfg.adapter_path else "")
    path = Path(cfg.output_root) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir(cfg) -> Path:
    return Path(cfg.output_root) / "_apollo_data"
