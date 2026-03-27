import yaml
from dacite import from_dict
from pathlib import Path
from typing import Optional

from .models import AppConfig


_settings: Optional[AppConfig] = None


def initialize_settings(path: str | Path):
    global _settings
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    _settings = from_dict(data_class=AppConfig, data=data)


def get_settings() -> AppConfig:
    global _settings
    if _settings is None:
        # Fallback for safety
        _settings = AppConfig()
    return _settings
