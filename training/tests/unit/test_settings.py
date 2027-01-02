# Copyright (c) 2026 Jaroslav Tóth
"""Tests for loading the settings."""

from __future__ import annotations

import os
import tomllib
from typing import TYPE_CHECKING

import pytest
from pydantic import BaseModel, ValidationError
from pydantic_settings import SettingsConfigDict

from mnetcast_training.settings import (
    DEFAULTS_FILE,
    ENV_PREFIX,
    CalibrationSettings,
    LearningSettings,
    ModelSettings,
    RewardSettings,
    ScenarioSettings,
    Settings,
    load_settings,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.usefixtures("clean_environment")


@pytest.fixture
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hide the developer's own variables and ``.env`` file from the tests."""
    for name in os.environ:
        if name.upper().startswith(ENV_PREFIX):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


def test_defaults_file_is_complete() -> None:
    """Load every value from the committed file."""
    defaults = tomllib.loads(DEFAULTS_FILE.read_text(encoding="utf-8"))
    settings = load_settings()

    assert settings.device == defaults["device"]
    assert settings.scenarios == ScenarioSettings(**defaults["scenarios"])
    assert settings.reward == RewardSettings(**defaults["reward"])
    assert settings.calibration == CalibrationSettings(**defaults["calibration"])
    assert settings.model == ModelSettings(**defaults["model"])
    assert settings.learning == LearningSettings(**defaults["learning"])


def test_classes_have_no_defaults() -> None:
    """Keep every default in the file, where it can be found."""

    def check(model: type[BaseModel]) -> None:
        for name, field in model.model_fields.items():
            assert field.is_required(), f"{model.__name__}.{name} has a default"
            if isinstance(field.annotation, type) and issubclass(field.annotation, BaseModel):
                check(field.annotation)

    check(Settings)


def test_environment_wins_over_env_file_and_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Take each value from the most important place that has it."""
    (tmp_path / ".env").write_text(
        "MNETCAST_TRAINING_MODEL__HIDDEN_SIZE=96\nMNETCAST_TRAINING_MODEL__LAYERS=5\n", encoding="utf-8"
    )
    monkeypatch.setenv("MNETCAST_TRAINING_MODEL__HIDDEN_SIZE", "128")

    settings = load_settings()

    assert settings.model == ModelSettings(hidden_size=128, layers=5, attention_heads=4, score_unit=1.0)


@pytest.mark.parametrize(
    ("variable", "value", "reported"),
    [
        ("MODEL__HIDDEN_SIZE", "0", "model.hidden_size"),
        ("MODEL__HIDDEN_SIZE", "wide", "model.hidden_size"),
        ("MODEL__ATTENTION_HEADS", "7", "attention_heads"),
        ("LEARNING__UPDATES_PER_STEP", "0", "learning.updates_per_step"),
        ("LEARNING__UPDATES_PER_STEP", "inf", "learning.updates_per_step"),
        ("LEARNING__MAX_BATCH_ELEMENTS", "0", "learning.max_batch_elements"),
        ("LEARNING__DISCOUNT", "1", "learning.discount"),
        ("LEARNING__TARGET_RATE", "0", "learning.target_rate"),
        ("EXPLORATION__FIRST_RATE", "1.1", "exploration.first_rate"),
        ("CURRICULUM__GROWTH_STEPS", "0", "curriculum.growth_steps"),
        ("RUN__CHECKPOINTS_KEPT", "0", "run.checkpoints_kept"),
        ("DEVICE", "tpu", "device"),
        ("SIMULATOR__URL", "localhost", "simulator.url"),
        ("SCENARIOS__MEAN_INTERFACE_LOAD", "0", "scenarios.mean_interface_load"),
        ("SCENARIOS__STREAMS_PER_ROUTER", "0", "scenarios.streams_per_router"),
        ("SCENARIOS__MAX_ATTEMPTS", "0", "scenarios.max_attempts"),
        ("SCENARIOS__MEAN_REPLICATION_POINTS_PER_STREAM", "0.5", "scenarios.mean_replication_points_per_stream"),
        ("SCENARIOS__MIN_ROUTERS", "501", "min_routers"),
        ("REWARD__EFFICIENCY", "0", "reward.efficiency"),
        ("REWARD__LOSS", "inf", "reward.loss"),
        ("CALIBRATION__SHARES__LOSS", "0", "calibration.shares.loss"),
        ("CALIBRATION__GROUP_BOUNDARIES", "[64, 32]", "group_boundaries must ascend"),
        ("MODEL__HIDEN_SIZE", "128", "model.hiden_size"),
        ("MODLE__HIDDEN_SIZE", "128", "MNETCAST_TRAINING_MODLE__HIDDEN_SIZE"),
    ],
)
def test_invalid_or_unknown_variable_is_named(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str, reported: str
) -> None:
    """Refuse a bad value or a misspelled name, and say which one it is."""
    monkeypatch.setenv(ENV_PREFIX + variable, value)

    with pytest.raises(ValueError, match=reported):
        load_settings()


def test_updates_per_step_can_be_a_fraction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow fewer updates than simulator steps."""
    monkeypatch.setenv("MNETCAST_TRAINING_LEARNING__UPDATES_PER_STEP", "0.25")

    learning = load_settings().learning

    assert learning == learning.model_copy(update={"updates_per_step": 0.25})


def test_missing_default_is_named(tmp_path: Path) -> None:
    """Fail when the defaults file lacks a value."""
    defaults = tmp_path / "defaults.toml"
    text = DEFAULTS_FILE.read_text(encoding="utf-8")
    defaults.write_text(text.replace("hidden_size = 64\n", ""), encoding="utf-8")

    class IncompleteSettings(Settings):
        model_config = SettingsConfigDict(toml_file=defaults)

    with pytest.raises(ValidationError, match=r"model\.hidden_size\s+Field required"):
        load_settings(IncompleteSettings)


def test_settings_cannot_change() -> None:
    """Keep the values a run was started with."""
    settings = load_settings()

    with pytest.raises(ValidationError, match="frozen"):
        settings.model.layers = 9
