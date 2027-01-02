# Copyright (c) 2026 Jaroslav Tóth
"""Tests of what a checkpoint keeps, and of the files of a run."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from mnetcast_training.engine import TrainingState, ValidationProgress
from mnetcast_training.model import ModelFileError, load_model
from mnetcast_training.run import RunError
from mnetcast_training.run.directory import RunDirectory
from mnetcast_training.run.schedules import exploration_rate, largest_network
from mnetcast_training.settings import ModelSettings, load_settings
from tests.unit.memory_store import MemoryStore, random_episode
from tests.unit.random_network import random_network

if TYPE_CHECKING:
    from pathlib import Path

    from mnetcast_training.settings import Settings

pytestmark = pytest.mark.usefixtures("one_thread")

CPU = torch.device("cpu")


def _settings(**run: float) -> Settings:
    settings = load_settings()
    return settings.model_copy(
        update={
            "model": ModelSettings(hidden_size=16, layers=1, attention_heads=2, score_unit=1.0),
            "learning": settings.learning.model_copy(update={"batch_size": 4, "updates_per_step": 0.25}),
            "run": settings.run.model_copy(update={"warmup_steps": 2, **run}),
        }
    )


def _filled(settings: Settings, store: MemoryStore) -> TrainingState:
    """Begin with three episodes on two networks.

    Returns:
        The state.

    """
    state = TrainingState(settings, store, CPU)
    for routers, count in ((12, 2), (15, 1)):
        network = random_network(routers)
        episodes = (random_episode(network, [3, 20, 4], [1.0, -2.0, 3.0], seed=seed) for seed in range(count))
        for ids in store.put(network, *episodes):
            state.add_episode(*ids)
    return state


def test_a_resumed_training_equals_an_uninterrupted_one(tmp_path: Path) -> None:
    """Get the same weights, bit by bit, from ten updates and from five, a checkpoint, and five more."""
    settings, store = _settings(), MemoryStore()
    whole, first_half = _filled(settings, store), _filled(settings, MemoryStore())
    for state in (whole, first_half):
        for _ in range(5):
            state.update()
            state.count_step()
    run = RunDirectory.create(tmp_path, settings)
    run.save(first_half)

    loaded_settings, stored = RunDirectory.find(tmp_path, None).load()
    resumed = TrainingState(loaded_settings, store, CPU)
    resumed.load_state_dict(stored)

    assert loaded_settings == settings
    results = [[(state.update(), state.count_step()) for _ in range(5)] for state in (whole, resumed)]
    assert results[0] == results[1]
    assert (resumed.steps, resumed.episodes, resumed.updates) == (10, 3, 10)
    ours, theirs = resumed.state_dict()["learner"], whole.state_dict()["learner"]
    for part in ("network", "target"):
        assert ours[part].keys() == theirs[part].keys()
        assert all(torch.equal(tensor, theirs[part][name]) for name, tensor in ours[part].items())


def test_steps_of_the_warmup_earn_no_updates() -> None:
    """Start to count after two steps, and then ask for an update every fourth one."""
    state = _filled(_settings(steps=10), MemoryStore())

    assert [state.count_step() for _ in range(10)] == [0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    assert state.finished


def test_only_the_latest_checkpoints_are_kept(tmp_path: Path) -> None:
    """Load the last one, and leave no temporary files."""
    settings = _settings(checkpoints_kept=2)
    run, state = RunDirectory.create(tmp_path, settings), TrainingState(settings, MemoryStore(), CPU)
    for _ in range(4):
        state.count_step()
        run.save(state)

    files = sorted(path.name for path in (tmp_path / run.name / "checkpoints").iterdir())
    assert files == ["step-000000000003.pt", "step-000000000004.pt"]
    assert run.load()[1]["steps"] == state.steps


def test_the_model_can_be_used_without_the_run(tmp_path: Path) -> None:
    """Read the architecture and the weights from the model's own file."""
    settings = _settings()
    run, state = RunDirectory.create(tmp_path, settings), TrainingState(settings, MemoryStore(), CPU)
    run.save(state)
    path = tmp_path / run.name / "model.pt"

    network = load_model(path)

    weights = state.network.state_dict()
    assert all(torch.equal(tensor, weights[name]) for name, tensor in network.state_dict().items())

    document = torch.load(path, weights_only=True)
    del document["architecture"]["score_unit"]
    torch.save(document, path)
    one = torch.ones(1)
    assert torch.equal(load_model(path).expand(one), one.expm1())  # Models had this unit before it could be set.

    document["features"]["router"].reverse()
    torch.save(document, path)
    with pytest.raises(ModelFileError, match="router"):
        load_model(path)


def test_the_last_run_is_found_by_default(tmp_path: Path) -> None:
    """Ignore directories that are no runs, and name the choices."""
    settings = _settings()
    with pytest.raises(RunError, match="no run with a checkpoint"):
        RunDirectory.find(tmp_path, None)
    (tmp_path / "zzz").mkdir()
    runs = [RunDirectory.create(tmp_path, settings) for _ in range(3)]
    for run in runs[:2]:
        run.save(TrainingState(settings, MemoryStore(), CPU))

    assert RunDirectory.find(tmp_path, None).name == runs[1].name
    assert RunDirectory.find(tmp_path, runs[0].name).name == runs[0].name
    with pytest.raises(RunError, match=runs[1].name):
        RunDirectory.find(tmp_path, "zzz")


def test_the_best_evaluation_is_remembered(tmp_path: Path) -> None:
    """Keep the result and the network, whatever comes later; older checkpoints have no evaluations."""
    settings = _settings()
    run, state = RunDirectory.create(tmp_path, settings), TrainingState(settings, MemoryStore(), CPU)
    assert state.validation.note_evaluation(0.5, 100, 10)
    run.save_best(state)
    best = {name: weights.clone() for name, weights in state.network.state_dict().items()}
    for weights in state.network.parameters():
        weights.data += 1
    assert not state.validation.note_evaluation(0.5, 200, 20)
    run.save(state)

    resumed = TrainingState(settings, MemoryStore(), CPU)
    stored = run.load()[1]
    resumed.load_state_dict(stored)

    assert resumed.validation == ValidationProgress(
        steps=200, best=0.5, best_steps=100, best_updates=10, without_gain=1
    )
    for name, weights in load_model(run.best).state_dict().items():
        torch.testing.assert_close(weights, best[name])
    del stored["validation"]
    resumed.load_state_dict(stored)
    assert resumed.validation == ValidationProgress()


@pytest.mark.parametrize(
    ("every", "last", "steps", "due"),
    [
        (50, 0, 49, False),
        (50, 0, 52, True),
        (50, 52, 99, False),
        (50, 52, 103, True),
        (70, 70, 120, True),
        (70, 120, 120, False),
        (0, 0, 120, False),
    ],
)
def test_evaluations_are_due_at_intervals_and_at_the_end(every: int, last: int, steps: int, *, due: bool) -> None:
    """Allow for steps that arrive together, in a run of 120 steps."""
    settings = _settings(steps=120)
    evaluation = settings.evaluation.model_copy(update={"every_steps": every})
    state = TrainingState(settings.model_copy(update={"evaluation": evaluation}), MemoryStore(), CPU)
    state.steps, state.validation.steps = steps, last

    assert state.evaluation_due is due


def test_a_checkpoint_of_another_version_is_refused(tmp_path: Path) -> None:
    """Its scores may have another meaning, so it must not be continued."""
    settings = _settings()
    run = RunDirectory.create(tmp_path, settings)
    run.save(TrainingState(settings, MemoryStore(), CPU))
    (path,) = (tmp_path / run.name).glob("checkpoints/*.pt")
    document = torch.load(path, weights_only=True)
    torch.save({**document, "format": 1}, path)

    with pytest.raises(RunError, match="has format 1"):
        run.load()


def test_a_run_works_in_one_process_only(tmp_path: Path) -> None:
    """Refuse a run that is locked, and allow it afterwards."""
    run = RunDirectory.create(tmp_path, _settings())
    again = RunDirectory(tmp_path / run.name)

    with run.locked(), pytest.raises(RunError, match="still working"), again.locked():
        pytest.fail("The run is locked")
    with again.locked():
        pass


def test_exploration_falls_and_stays() -> None:
    """Move evenly between both rates."""
    settings = load_settings().exploration.model_copy(update={"first_rate": 0.9, "last_rate": 0.1, "decay_steps": 100})

    assert [exploration_rate(settings, steps) for steps in (0, 50, 100, 1000)] == pytest.approx([0.9, 0.5, 0.1, 0.1])


def test_networks_grow_within_the_limits_of_the_scenarios() -> None:
    """Grow by equal factors, and never ask for a size that the sampler refuses."""
    settings = load_settings()
    scenarios = settings.scenarios.model_copy(update={"min_routers": 10, "max_routers": 400})
    curriculum = settings.curriculum.model_copy(update={"first_max_routers": 100, "growth_steps": 100})

    assert [largest_network(curriculum, scenarios, steps) for steps in (0, 50, 100, 1000)] == [100, 200, 400, 400]
    for first, expected in ((1, 10), (1000, 400)):
        assert largest_network(curriculum.model_copy(update={"first_max_routers": first}), scenarios, 0) == expected
