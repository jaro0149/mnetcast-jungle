# Copyright (c) 2026 Jaroslav Tóth
"""Tests of comparing a run with the baseline policies."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, override

import numpy as np
import pytest
import torch

from mnetcast_training.cli import main
from mnetcast_training.graph import GraphBuilder, ModelInput
from mnetcast_training.model import ActionValueNetwork
from mnetcast_training.rl import ExploringAgent, ModelPolicy
from mnetcast_training.run import EvaluatedNetwork, Evaluation, RunError, compare, typical_improvement
from mnetcast_training.run.evaluation import EvaluationStoppedError, Validator
from mnetcast_training.settings import ModelSettings, load_settings
from mnetcast_training.store import StaticNetwork
from tests.unit.fake_scenarios import FakeScenarios
from tests.unit.fake_session import CompleteSession

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mnetcast_training.settings import Settings
    from mnetcast_training.simulator import Transition


def _network(seed: int, routers: int, model: float) -> EvaluatedNetwork:
    improvements = {"noop": 0.0, "random": -1.0, "greedy": 2.0, "model": model}
    return EvaluatedNetwork(seed=seed, routers=routers, improvements=improvements)


NETWORKS = (_network(0, 20, 3.0), _network(1, 25, 2.0 + 1e-12), _network(2, 300, 0.0), _network(3, 400, -4.0))


@pytest.mark.usefixtures("one_thread")
def test_the_model_policy_takes_the_best_action() -> None:
    """Choose like the agent of a run without exploration, also after a change of the session."""
    network = ActionValueNetwork(ModelSettings(hidden_size=16, layers=1, attention_heads=2, score_unit=1.0))
    policy = ModelPolicy(network, 1000, min_advantage=0.0)
    agent = ExploringAgent(network, np.random.default_rng(1), 1000)
    for fake in (CompleteSession(), CompleteSession()):
        session = fake.network_session
        for _ in range(3):
            builder = GraphBuilder(StaticNetwork.of(session))
            graph = builder.from_observation(session.observe())
            state = ModelInput(graph, builder.actions_in(graph, torch.tensor(session.mask().mask)))
            action = policy.choose(session, session.observe(), session.mask())
            assert [action] == agent.choose([state], 0.0)
            session.step(action)

    careful = ModelPolicy(network, 1000, min_advantage=1e9)
    session = CompleteSession().network_session
    action = careful.choose(session, session.observe(), session.mask())
    assert session.actions.actions[action].type == "NoOp"


@pytest.mark.usefixtures("one_thread")
def test_the_baselines_act_only_once() -> None:
    """Repeat an evaluation with the model alone, and get the same result."""
    sessions: list[_CountingSession] = []

    def session_for(_: int) -> CompleteSession:
        sessions.append(_CountingSession())
        return sessions[-1]

    settings = load_settings()
    chosen = settings.evaluation.model_copy(update={"networks": 3, "steps_per_episode": 2})
    scenarios = FakeScenarios(session_for)
    validator = Validator(settings.model_copy(update={"evaluation": chosen}), scenarios)
    network = ActionValueNetwork(ModelSettings(hidden_size=16, layers=1, attention_heads=2, score_unit=1.0))

    first, second = validator.evaluate(network), validator.evaluate(network)

    assert first == second
    assert [result.seed for result in first] == [0, 1, 2]
    assert list(first[0].improvements) == ["noop", "random", "greedy", "model"]
    assert [session.resets for session in sessions] == [4, 4, 4, 1, 1, 1]

    with pytest.raises(EvaluationStoppedError):
        validator.evaluate(network, stopped=lambda: True)
    assert scenarios.open_now == 0


class _CountingSession(CompleteSession):
    """Counts the episodes, and lets the greedy policy try actions."""

    resets = 0

    def try_action(self, action_index: int) -> Transition:
        """Go back after the step.

        Returns:
            What the action would do.

        """
        transition = self.step(action_index)
        self.version -= 1
        return transition

    @override
    def reset(self) -> None:
        super().reset()
        self.resets += 1


def test_the_typical_improvement_ignores_extremes() -> None:
    """Rate by the median, because a single network can change by hundreds."""
    networks = (_network(0, 20, -900.0), _network(1, 20, 0.5), _network(2, 20, 1.0))

    assert typical_improvement(networks) == pytest.approx(0.5)
    assert typical_improvement(networks, "greedy") == pytest.approx(2.0)


def test_equal_results_are_draws() -> None:
    """Do not take rounding for a win."""
    assert compare(NETWORKS, "greedy") == (0.25, 0.5)
    assert compare(NETWORKS, "noop") == (0.5, 0.25)


def test_evaluate_compares_by_size(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Print each network to stderr, and the averages of the size groups that have any to stdout."""

    def evaluate(
        _: Settings, name: str | None, *, best: bool, report: Callable[[EvaluatedNetwork], None]
    ) -> Evaluation:
        assert name == "today"
        assert best
        for network in NETWORKS:
            report(network)
        return Evaluation(time=datetime.now(tz=UTC), run=name, steps=50, updates=40, networks=NETWORKS)

    monkeypatch.setattr("mnetcast_training.cli.evaluate.evaluate_run", evaluate)

    main(["evaluate", "today", "--best"])

    output = capsys.readouterr()
    assert "seed 0: 20 routers, noop +0.00, random -1.00, greedy +2.00, model +3.00" in output.err
    assert "Run today after 50 steps" in output.out
    rows = {cells[0]: cells[1:] for line in output.out.splitlines() if (cells := re.split(r"\s*│\s*", line)[1:-1])}
    assert rows["12-31"] == [
        "2", "-1.00 (-1.00)", "+2.00 (+2.00)", "+2.50 (+2.50)", "100% / 0%", "100% / 0%", "50% / 0%"
    ]  # fmt: skip
    assert rows["All"][3:] == ["+0.25 (+1.00)", "50% / 25%", "75% / 25%", "25% / 50%"]
    assert "32-63" not in rows


@pytest.mark.parametrize(
    ("error", "message"), [(RunError("no such run"), "failed: no such run"), (KeyboardInterrupt(), "stopped")]
)
def test_evaluate_ends_without_a_traceback(monkeypatch: pytest.MonkeyPatch, error: BaseException, message: str) -> None:
    """Exit with the reason."""

    def fail(*_: object, **__: object) -> None:
        raise error

    monkeypatch.setattr("mnetcast_training.cli.evaluate.evaluate_run", fail)

    with pytest.raises(SystemExit, match=f"Evaluation {message}"):
        main(["evaluate"])


def test_evaluate_needs_a_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Say so before anything else is opened."""
    monkeypatch.setenv("MNETCAST_TRAINING_PATHS__RUNS", str(tmp_path))

    with pytest.raises(SystemExit, match="no run with a checkpoint"):
        main(["evaluate"])
