"""Configuration loading helper preserving default CASPER paper settings."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

from .paths import get_config_path


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load JSON configuration from config_path or default_config.json."""
    path = Path(config_path) if config_path is not None else get_config_path()
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
