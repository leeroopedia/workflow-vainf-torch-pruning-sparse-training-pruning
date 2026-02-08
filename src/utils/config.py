"""Configuration loading from YAML files with CLI override support."""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    logger.info("Loaded config from %s", config_path)
    return config


def resolve_device(device_str: str) -> str:
    """Resolve 'auto' device to 'cuda' or 'cpu'.

    Args:
        device_str: Device string ('auto', 'cpu', or 'cuda').

    Returns:
        Resolved device string.
    """
    if device_str == "auto":
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_str
