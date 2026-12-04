import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError

import bettertranslator.config as config_module
from bettertranslator.config import (
    apply_update,
    config_path,
    load_settings,
    save_settings,
    update_settings,
)
from bettertranslator.models import (
    AppSettings,
    PageLines,
    Sense,
    SettingsUpdate,
    TokenGloss,
)


def test_defaults_and_first_run_file(monkeypatch, tmp_path):
    monkeypatch.setenv("BETTERTRANSLATOR_CONFIG_DIR", str(tmp_path))
    settings = load_settings()
    assert settings.model == "deepseek-chat"
    assert settings.granularity == "word"
    assert settings.sentence_translation is False
    assert settings.theme == "dark"
    assert settings.split_ratio == 0.5
    assert config_path() == tmp_path / "config.json"
    assert config_path().exists()


def test_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setenv("BETTERTRANSLATOR_CONFIG_DIR", str(tmp_path))
    save_settings(AppSettings(api_key="sk-test", granularity="phrase"))
    loaded = load_settings()
    assert loaded.api_key == "sk-test"
    assert loaded.granularity == "phrase"


def test_invalid_json_falls_back(monkeypatch, tmp_path):
    monkeypatch.setenv("BETTERTRANSLATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text("{not json", encoding="utf-8")
    assert load_settings() == AppSettings()


def test_invalid_schema_falls_back(monkeypatch, tmp_path):
    monkeypatch.setenv("BETTERTRANSLATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text('{"split_ratio": 0.95}', encoding="utf-8")
    assert load_settings() == AppSettings()


def test_read_oserror_falls_back(monkeypatch, tmp_path):
    monkeypatch.setenv("BETTERTRANSLATOR_CONFIG_DIR", str(tmp_path))
    save_settings(AppSettings(api_key="sk-keep"))

    def failing_read_text(self, *args, **kwargs):
        raise OSError("read failed")

    monkeypatch.setattr(Path, "read_text", failing_read_text)
    assert load_settings() == AppSettings()


def test_first_run_creates_config_with_single_write(monkeypatch, tmp_path):
    config_dir = tmp_path / "first-run"
    monkeypatch.setenv("BETTERTRANSLATOR_CONFIG_DIR", str(config_dir))
    real_write = config_module._write
    calls: list[AppSettings] = []
    calls_lock = threading.Lock()

    def slow_write(settings: AppSettings) -> None:
        with calls_lock:
            calls.append(settings)
        time.sleep(0.2)
        real_write(settings)

    monkeypatch.setattr(config_module, "_write", slow_write)
    barrier = threading.Barrier(2)
    results: list[AppSettings] = []

    def worker() -> None:
        barrier.wait()
        results.append(load_settings())

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(calls) == 1
    assert results == [AppSettings(), AppSettings()]
    assert config_path() == config_dir / "config.json"
    stored = json.loads(config_path().read_text(encoding="utf-8"))
    assert AppSettings.model_validate(stored) == AppSettings()


def test_apply_update_keeps_untouched_fields():
    current = AppSettings(api_key="sk-old", theme="dark")
    result = apply_update(current, SettingsUpdate(granularity="phrase"))
    assert result.api_key == "sk-old"
    assert result.theme == "dark"
    assert result.granularity == "phrase"


def test_concurrent_updates_do_not_lose_fields(monkeypatch, tmp_path):
    monkeypatch.setenv("BETTERTRANSLATOR_CONFIG_DIR", str(tmp_path))
    save_settings(AppSettings())
    barrier = threading.Barrier(2)

    def worker(update):
        barrier.wait()
        update_settings(update)

    t1 = threading.Thread(target=worker, args=(SettingsUpdate(theme="dark"),))
    t2 = threading.Thread(target=worker, args=(SettingsUpdate(granularity="phrase"),))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    loaded = load_settings()
    assert loaded.theme == "dark"
    assert loaded.granularity == "phrase"


def test_many_concurrent_updates_preserve_every_field(monkeypatch, tmp_path):
    monkeypatch.setenv("BETTERTRANSLATOR_CONFIG_DIR", str(tmp_path))
    save_settings(AppSettings())
    updates = [
        SettingsUpdate(api_key="sk-concurrent"),
        SettingsUpdate(base_url="https://concurrent.example"),
        SettingsUpdate(model="concurrent-model"),
        SettingsUpdate(granularity="phrase"),
        SettingsUpdate(sentence_translation=True),
        SettingsUpdate(theme="dark"),
        SettingsUpdate(split_ratio=0.7),
    ]
    barrier = threading.Barrier(len(updates))

    def worker(update: SettingsUpdate) -> None:
        barrier.wait()
        for _ in range(50):
            update_settings(update)

    with ThreadPoolExecutor(max_workers=len(updates)) as pool:
        futures = [pool.submit(worker, update) for update in updates]
        for future in futures:
            future.result()

    loaded = load_settings()
    assert loaded.api_key == "sk-concurrent"
    assert loaded.base_url == "https://concurrent.example"
    assert loaded.model == "concurrent-model"
    assert loaded.granularity == "phrase"
    assert loaded.sentence_translation is True
    assert loaded.theme == "dark"
    assert loaded.split_ratio == 0.7


def test_page_lines_accepts_mixed_source():
    page = PageLines(page=1, source="mixed", width=595.0, height=842.0, lines=[])
    assert page.source == "mixed"


def test_sense_conf_bounds():
    assert Sense(zh="义", conf=0).conf == 0
    assert Sense(zh="义", conf=100).conf == 100
    with pytest.raises(ValidationError):
        Sense(zh="义", conf=-1)
    with pytest.raises(ValidationError):
        Sense(zh="义", conf=101)


def test_token_gloss_senses_limit():
    senses = [{"zh": f"义{index}", "conf": 90 - index} for index in range(5)]
    gloss = TokenGloss(en="word", zh="义", pos="n. 名词", senses=senses)
    assert len(gloss.senses) == 5
    with pytest.raises(ValidationError):
        TokenGloss(
            en="word",
            zh="义",
            pos="n. 名词",
            senses=[*senses, {"zh": "义5", "conf": 80}],
        )


def test_token_gloss_start_end_default_none():
    gloss = TokenGloss(en="word", zh="义", pos="n. 名词")
    assert gloss.start is None
    assert gloss.end is None
    legacy = TokenGloss.model_validate({"en": "word", "zh": "义", "pos": "n. 名词"})
    assert legacy.start is None
    assert legacy.end is None


def test_token_gloss_start_end_optional_values():
    gloss = TokenGloss(en="cat", zh="猫", pos="n. 名词", start=2, end=5)
    assert (gloss.start, gloss.end) == (2, 5)
    assert gloss.model_dump()["start"] == 2
    assert gloss.model_dump()["end"] == 5
    assert TokenGloss(en="cat", zh="猫", pos="n. 名词").model_dump()["start"] is None


def test_app_settings_split_ratio_bounds_and_defaults():
    defaults = AppSettings()
    assert defaults.api_key == ""
    assert defaults.base_url == "https://api.deepseek.com"
    assert defaults.model == "deepseek-chat"
    assert defaults.granularity == "word"
    assert defaults.sentence_translation is False
    assert defaults.theme == "dark"
    assert defaults.split_ratio == 0.5
    assert AppSettings(split_ratio=0.2).split_ratio == 0.2
    assert AppSettings(split_ratio=0.8).split_ratio == 0.8
    with pytest.raises(ValidationError):
        AppSettings(split_ratio=0.19)
    with pytest.raises(ValidationError):
        AppSettings(split_ratio=0.81)
