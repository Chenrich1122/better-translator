from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

from platformdirs import user_config_dir

from .models import AppSettings, SettingsUpdate

APP_NAME = "BetterTranslator"
_LOCK = threading.RLock()
logger = logging.getLogger(__name__)


def config_dir() -> Path:
    override = os.environ.get("BETTERTRANSLATOR_CONFIG_DIR")
    if override:
        return Path(override)
    return Path(user_config_dir(APP_NAME, appauthor=False, roaming=True))


def config_path() -> Path:
    return config_dir() / "config.json"


def cache_path() -> Path:
    return config_dir() / "cache.db"


def log_dir() -> Path:
    return config_dir() / "logs"


def _write(settings: AppSettings) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(path)


def load_settings() -> AppSettings:
    path = config_path()
    with _LOCK:
        if not path.exists():
            settings = AppSettings()
            try:
                _write(settings)
            except OSError:
                logger.warning("无法创建默认配置文件", exc_info=True)
            return settings
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return AppSettings.model_validate(data)
        except (OSError, ValueError):
            logger.warning("配置文件损坏，使用默认设置", exc_info=True)
            return AppSettings()


def save_settings(settings: AppSettings) -> None:
    with _LOCK:
        _write(settings)


def apply_update(current: AppSettings, update: SettingsUpdate) -> AppSettings:
    data = current.model_dump()
    for key, value in update.model_dump(exclude_none=True).items():
        data[key] = value
    return AppSettings.model_validate(data)


def update_settings(update: SettingsUpdate) -> AppSettings:
    with _LOCK:
        current = load_settings()
        updated = apply_update(current, update)
        _write(updated)
        return updated
