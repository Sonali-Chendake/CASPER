"""
Portable path resolution utilities for the CASPER repository.

All paths resolve relative to the repository root by default, and can be
overridden via environment variables:
  - CASPER_ROOT: Root directory of the CASPER repository
  - CASPER_DATA_DIR: Directory containing downloaded benchmark datasets
"""

import os
from pathlib import Path


def get_repo_root() -> Path:
    """Return the root directory of the CASPER repository."""
    env_root = os.environ.get("CASPER_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def get_datasets_dir() -> Path:
    """Return the datasets directory (configurable via CASPER_DATA_DIR)."""
    env_data = os.environ.get("CASPER_DATA_DIR")
    if env_data:
        return Path(env_data).expanduser().resolve()
    return get_repo_root() / "datasets"


def get_config_path(filename: str = "default_config.json") -> Path:
    """Return path to a configuration file in config/."""
    return get_repo_root() / "config" / filename


def get_results_dir() -> Path:
    """Return the results directory."""
    return get_repo_root() / "results"


def get_experiments_dir() -> Path:
    """Return the experiments directory."""
    return get_repo_root() / "experiments"
