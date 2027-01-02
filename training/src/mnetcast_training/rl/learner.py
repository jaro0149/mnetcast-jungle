# Copyright (c) 2026 Jaroslav Tóth
"""Teach the network action values with Double DQN.

Each replay sample is one experience with several related fields—not separate
samples. The fields describe the action to score, what was earned after it,
and the later state from which future value is estimated:

```mermaid
flowchart TD
    R[Replay buffer: draw one experience] --> B[before: starting state + action taken]
    R --> G[gain: discounted rewards over the next steps]
    R --> A[after: later state + allowed actions]
    R --> D[discount: weight of the later value]
    B --> P[Online network predicts the taken action's score]
    A --> C[Online network selects the best allowed later action]
    C --> T[Target network scores that selected action]
    G --> Y[Learning target]
    D --> Y
    T --> Y
    P --> L[Huber loss: prediction compared with target]
    Y --> L
    L --> U[Accumulate gradients; update online network]
    U -. target slowly follows .-> T
```

For each experience, the target is `gain + discount * later_value`. The online
network selects the best allowed action in `after`; the target network
evaluates it. For example, with rewards `2`, `1`, and `-1`, a discount of
`0.95`, and a later value of `5`, the gain is
`2 + 0.95 * 1 + 0.95**2 * -1 = 2.0475`; the target is
`2.0475 + 0.95**3 * 5 = 6.334375`. These are illustrative values.

The network learns this number on a compressed scale, `sign(x) * log(1 + |x|)`,
here `1.99`. Most actions earn about 0.01 but a few earn hundreds, and without
it those few would decide nearly every update. Small numbers hardly change and
the order of actions stays the same. Before a later value is added to a gain,
it is converted back, and limited to what can still be gained: a network
without penalties is perfect, so later actions cannot earn more than the
penalties that are left. Without this limit, states that lead to each other
raise each other's scores forever, because on this scale a discount only
subtracts a constant from a large score instead of shrinking it.

The target is held fixed while an update compares it with the online
prediction. Recorded rewards anchor that comparison, while the future value
is an estimate that changes as the networks learn. A truly ended episode has
no future-value term; a truncated episode can still bootstrap from its later
state. Repeated updates can improve the estimates, but neither a target nor
each individual update is guaranteed to be correct or to improve monotonically.
"""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import nn

from mnetcast_training.graph import batches

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from mnetcast_training.model import ActionValueNetwork
    from mnetcast_training.rl.replay import Experience
    from mnetcast_training.settings import LearningSettings


class UpdateResult(NamedTuple):
    """Summary of one optimizer update.

    Attributes:
        loss: the mean Huber loss between online scores and learning targets, on the compressed scale.
        mean_score: the mean online score of the sampled actions before the update.
        mean_target: the mean estimated score used as the learning target.
        gradient_norm: the length of the gradient before it was clipped.

    """

    loss: float
    mean_score: float
    mean_target: float
    gradient_norm: float


class DqnLearner:
    """Train an action-value network from sampled replay experiences.

    The online network predicts the score of the action taken in each sample's
    `before` state. Its prediction is compared with the sample's learning
    target: the discounted `gain` plus the estimated value in `after`, weighted
    by `discount`. The target network evaluates the later action selected by
    the online network (Double DQN). It follows the online network gradually,
    so the reference target does not move along with every optimizer update.

    Both networks give compressed scores; `UpdateResult` has means in units of
    the reward.

    Targets are estimates, not known true values. The recorded rewards provide
    a learning signal from the first update, although both predictions and
    targets can be inaccurate and change over training.
    """

    def __init__(self, network: ActionValueNetwork, settings: LearningSettings) -> None:
        """Start with a target network that is the same.

        Args:
            network: the network to train, on the device to train it on; `update` changes it.
            settings: how to train it.

        """
        self._network = network
        self._target = deepcopy(network).requires_grad_(requires_grad=False)
        self._settings = settings
        self._optimizer: torch.optim.Optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)

    def update(self, samples: Sequence[Experience]) -> UpdateResult:
        """Compare sampled action scores with their targets and update the network.

        If the samples exceed the configured memory limit, they are evaluated
        in smaller batches. Their gradients accumulate and are clipped before
        a single optimizer step, so splitting the batches does not create
        multiple optimizer updates.

        Returns:
            The loss, mean prediction, mean target, and pre-clipping gradient
            norm for this update.

        """
        settings = self._settings
        targets = expected_scores(self._network, self._target, samples, settings.max_batch_elements)
        device = targets.device
        self._optimizer.zero_grad()
        first = 0
        losses: list[Tensor] = []
        scores: list[Tensor] = []
        for batch in batches((sample.before for sample in samples), settings.max_batch_elements):
            part: Tensor = self._network(*batch.to(device))
            wanted = targets[first : first + len(part)]
            loss = nn.functional.huber_loss(part, wanted, reduction="sum", delta=settings.huber_delta) / len(samples)
            torch.autograd.backward(loss)
            first += len(part)
            losses.append(loss.detach())
            scores.append(part.detach())
        norm = nn.utils.clip_grad_norm_(self._network.parameters(), settings.max_gradient_norm, error_if_nonfinite=True)
        self._optimizer.step()
        self._follow()
        return UpdateResult(
            loss=float(torch.stack(losses).sum()),
            mean_score=float(_expand(torch.cat(scores)).mean()),
            mean_target=float(_expand(targets).mean()),
            gradient_norm=float(norm),
        )

    def state_dict(self) -> dict[str, Any]:
        """Name everything that the next updates depend on, except for the samples.

        Returns:
            The weights of both networks and the state of the optimizer; they change with the next update.

        """
        return {
            "network": self._network.state_dict(),
            "target": self._target.state_dict(),
            "optimizer": self._optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Go on from what `state_dict` gave, on the device of this learner's network."""
        self._network.load_state_dict(state["network"])
        self._target.load_state_dict(state["target"])
        self._optimizer.load_state_dict(state["optimizer"])

    def _follow(self) -> None:
        with torch.no_grad():
            for ours, theirs in zip(self._target.parameters(), self._network.parameters(), strict=True):
                ours.lerp_(theirs, self._settings.target_rate)


def expected_scores(
    network: ActionValueNetwork, target: ActionValueNetwork, samples: Sequence[Experience], max_batch_elements: int
) -> Tensor:
    """Calculate one bootstrapped learning target per experience.

    For each sample, the online network selects the highest-scoring allowed
    action in its later state, and the target network evaluates that action.
    This split is Double DQN: using one network both to select and evaluate
    could favor actions it overestimates. The result is `gain + discount *
    later_value`; `gain` already contains the discounted rewards collected
    before the later state, and `discount` weights its bootstrap value. A zero
    discount removes that future term, as for a true episode end. A truncated
    episode can retain it. The later value is at most the `limit` of the
    sample. Targets are calculated without gradients and remain
    fixed during the corresponding online-network update.

    Args:
        network: the network that is trained.
        target: the one that follows it.
        samples: the actions and what they led to.
        max_batch_elements: how much the networks read at once.

    Returns:
        A compressed score per sample, on the device of the network.

    """
    device = next(network.parameters()).device
    later: list[Tensor] = []
    with torch.no_grad():
        for batch in batches((sample.after for sample in samples), max_batch_elements):
            graph, allowed = batch.to(device)
            later.append(target(graph, allowed.select(network.best_rows(graph, allowed))))
    gains = torch.tensor([sample.gain for sample in samples], dtype=torch.float32, device=device)
    discounts = torch.tensor([sample.discount for sample in samples], dtype=torch.float32, device=device)
    limits = torch.tensor([sample.limit for sample in samples], dtype=torch.float32, device=device)
    return _compress(gains + discounts * torch.minimum(_expand(torch.cat(later)), limits))


def _compress(values: Tensor) -> Tensor:
    return values.sign() * values.abs().log1p()


def _expand(scores: Tensor) -> Tensor:
    return scores.sign() * scores.abs().expm1()


class UpdateSchedule:
    """Count updates due across simulator actions without running those updates."""

    def __init__(self, updates_per_step: float, *, steps: int = 0) -> None:
        """Start counting.

        Args:
            updates_per_step: the ratio, which may be a fraction.
            steps: the actions so far, when a run is resumed.

        """
        # The decimal number that was written, so that ten times 0.1 is exactly 1.
        self._ratio = Fraction(str(updates_per_step))
        self._steps = steps

    @property
    def steps(self) -> int:
        """The actions so far."""
        return self._steps

    def updates_after(self, steps: int) -> int:
        """Count more actions.

        Args:
            steps: how many were carried out, in all sessions together.

        Returns:
            How many updates are due now; a fractional remainder carries into
            the next call. The caller is responsible for running them.

        """
        done = int(self._steps * self._ratio)
        self._steps += steps
        return int(self._steps * self._ratio) - done
