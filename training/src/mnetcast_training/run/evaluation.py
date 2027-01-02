# Copyright (c) 2026 Jaroslav Tóth
"""Compares the network of a run with policies that learned nothing, on networks that training never sees."""

from __future__ import annotations

from datetime import UTC, datetime
from statistics import median
from typing import TYPE_CHECKING

import torch
from pydantic import AwareDatetime, BaseModel, ConfigDict

from mnetcast_training.engine import TrainingEngine, ValidationProgress
from mnetcast_training.model import ActionValueNetwork, check_features, load_model
from mnetcast_training.rl import ModelPolicy, baseline_policies, improvement
from mnetcast_training.run.directory import RunDirectory, RunError
from mnetcast_training.simulator import ScenarioSplit
from mnetcast_training.utils.device import choose_device
from mnetcast_training.utils.parallel import work_in_parallel

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from mnetcast_training.rl import Policy
    from mnetcast_training.settings import Settings
    from mnetcast_training.simulator import NetworkSession, ScenarioProvider

_DRAW = 1e-6  # Adding up the same changes in another order gives slightly different sums.


class EvaluatedNetwork(BaseModel):
    """What every policy made of one network, each from the same initial state.

    Attributes:
        seed: the seed of the network among those for validation.
        routers: its size.
        improvements: by policy, what the actions of its episode earned together.

    """

    model_config = ConfigDict(frozen=True)

    seed: int
    routers: int
    improvements: dict[str, float]


class Evaluation(BaseModel):
    """The result for a run at one point; a field added later needs a default, or older ones cannot be read.

    Attributes:
        time: when it was finished.
        run: the name of the run.
        steps: the actions that the run had trained on.
        updates: the updates of its network.
        networks: in the order of the seeds.
        min_advantage: what the model had to expect from an action to take it.

    """

    model_config = ConfigDict(frozen=True)

    time: AwareDatetime
    run: str
    steps: int
    updates: int
    networks: tuple[EvaluatedNetwork, ...]
    min_advantage: float = 0.0


class EvaluationStoppedError(Exception):
    """An evaluation was given up before its end."""


class Validator:
    """Lets networks and the baselines act on the validation networks.

    These depend only on the settings of the scenarios, so that different runs and points of a run can be compared. The
    baselines do the same every time, so they act only in the first evaluation.
    """

    def __init__(self, settings: Settings, scenarios: ScenarioProvider) -> None:
        """Prepare; nothing is opened yet.

        Args:
            settings: say how many networks, and which.
            scenarios: where they come from.

        """
        self._settings = settings
        self._scenarios = scenarios
        self._baselines: dict[int, dict[str, float]] = {}

    def evaluate(
        self,
        network: ActionValueNetwork,
        *,
        report: Callable[[EvaluatedNetwork], None] = lambda _: None,
        stopped: Callable[[], bool] = lambda: False,
    ) -> tuple[EvaluatedNetwork, ...]:
        """Evaluate a network, which must not change in the meantime.

        If `stopped` says so, `EvaluationStoppedError` is raised after the current steps.

        Args:
            network: acts without random actions.
            report: called with each result, in the order of the seeds.
            stopped: whether to give up.

        Returns:
            The results, in the order of the seeds.

        """
        settings = self._settings

        def evaluate(seed: int, check: Callable[[], None]) -> EvaluatedNetwork:
            def check_both() -> None:
                check()
                if stopped():
                    raise EvaluationStoppedError

            check_both()
            policy = ModelPolicy(
                network, settings.learning.max_batch_elements, min_advantage=settings.evaluation.min_advantage
            )
            return self._evaluate(seed, policy, check_both)

        return work_in_parallel(
            evaluate,
            range(settings.evaluation.networks),
            workers=settings.simulator.parallel_sessions,
            report=report,
        )

    def _evaluate(self, seed: int, model: Policy, check: Callable[[], None]) -> EvaluatedNetwork:
        chosen = self._settings.evaluation
        with self._scenarios.open_same(seed, ScenarioSplit.VALIDATION) as sampled:
            session = sampled.session

            def improvement_of(policy: Policy) -> float:
                session.reset()
                return _play(session, policy, chosen.steps_per_episode, check)

            if seed not in self._baselines:
                baselines = baseline_policies(seed, greedy_tries=chosen.greedy_tries)
                self._baselines[seed] = {policy.name: improvement_of(policy) for policy in baselines}
            improvements = {**self._baselines[seed], model.name: improvement_of(model)}
            return EvaluatedNetwork(seed=seed, routers=session.info.routers, improvements=improvements)


def evaluate_run(
    settings: Settings,
    name: str | None,
    *,
    best: bool = False,
    report: Callable[[EvaluatedNetwork], None] = lambda _: None,
) -> Evaluation:
    """Compare the network of a run with the baselines on the validation networks.

    The networks depend on the current settings of the scenarios and not on those of the run. The result is also added
    to the files of the run, which may be working at the moment.

    Args:
        settings: of this process.
        name: the run, or None for the one started last.
        best: take the network with the best result so far instead of the one of the latest checkpoint.
        report: called with each network, in the order of the seeds.

    Returns:
        The result.

    """
    run = RunDirectory.find(settings.paths.runs, name)
    network, steps, updates = _best_network(run) if best else _latest_network(run)
    network.to(choose_device(settings.device))
    torch.set_num_threads(settings.run.cpu_threads)
    with TrainingEngine(settings) as engine:
        networks = Validator(settings, engine.sampler).evaluate(network, report=report)
    evaluation = Evaluation(
        time=datetime.now(tz=UTC),
        run=run.name,
        steps=steps,
        updates=updates,
        networks=networks,
        min_advantage=settings.evaluation.min_advantage,
    )
    add_evaluation(run.evaluations, evaluation)
    return evaluation


def add_evaluation(path: Path, evaluation: Evaluation) -> None:
    """Write an evaluation down, after the earlier ones."""
    with path.open("a", encoding="utf-8") as file:
        file.write(evaluation.model_dump_json() + "\n")


def read_evaluations(path: Path) -> tuple[Evaluation, ...]:
    """Read what `evaluate_run` has written.

    Returns:
        The evaluations, the oldest first; none if there is no file.

    """
    if not path.exists():
        return ()
    return tuple(map(Evaluation.model_validate_json, path.read_text(encoding="utf-8").split("\n")[:-1]))


def typical_improvement(networks: Sequence[EvaluatedNetwork], policy: str = ModelPolicy.NAME) -> float:
    """Rate a policy by the median, because a few networks can change by a thousand times as much as the others.

    Returns:
        The median improvement per episode.

    """
    return median(network.improvements[policy] for network in networks)


def compare(networks: Sequence[EvaluatedNetwork], baseline: str) -> tuple[float, float]:
    """Count on how many networks the model and a baseline differ.

    Returns:
        The share on which the model was better, and the share on which it was worse; the rest are draws.

    """
    leads = [network.improvements[ModelPolicy.NAME] - network.improvements[baseline] for network in networks]
    better, worse = sum(lead > _DRAW for lead in leads), sum(lead < -_DRAW for lead in leads)
    return better / len(leads), worse / len(leads)


def _play(session: NetworkSession, policy: Policy, steps: int, check: Callable[[], None]) -> float:
    """Act for an episode, without storing it: validation networks must not get into the training data.

    Returns:
        What the actions earned together.

    """
    reward = session.reward()
    earned = 0.0
    for _ in range(steps):
        check()
        following = session.step(policy.choose(session, session.observe(), session.mask())).reward
        earned += improvement(reward, following)
        reward = following
    return earned


def _latest_network(run: RunDirectory) -> tuple[ActionValueNetwork, int, int]:
    """Read the network of the latest checkpoint.

    Returns:
        The network, and the steps and updates it was trained with.

    """
    trained, stored = run.load()
    check_features(stored["features"])
    network = ActionValueNetwork(trained.model)
    network.load_state_dict(stored["learner"]["network"])
    return network, stored["steps"], stored["updates"]


def _best_network(run: RunDirectory) -> tuple[ActionValueNetwork, int, int]:
    """Read the network that had the best result.

    Returns:
        The network, and the steps and updates it was trained with.

    Raises:
        RunError: if the run was not evaluated on the way.

    """
    _, stored = run.load()
    progress = ValidationProgress(**stored.get("validation", {}))
    if progress.best is None:
        message = f"Run {run.name} has no best model yet; it gets one from its first evaluation while it trains"
        raise RunError(message)
    return load_model(run.best), progress.best_steps, progress.best_updates
