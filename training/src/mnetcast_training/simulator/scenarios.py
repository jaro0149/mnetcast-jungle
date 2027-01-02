# Copyright (c) 2026 Jaroslav Tóth
"""Reproducible, background-loaded scenarios for training and evaluation."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import random
from contextlib import contextmanager
from typing import TYPE_CHECKING, override

from pydantic import BaseModel, ConfigDict, JsonValue

from mnetcast_training.settings import RewardSettings
from mnetcast_training.simulator.api import (
    CatalogueEntry,
    CatalogueStatus,
    SampledScenario,
    ScenarioProvider,
    ScenarioSplit,
)
from mnetcast_training.simulator.errors import ScenarioSamplingError
from mnetcast_training.simulator.models import CreateSessionRequest, StateRequest, TopologyRequest

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable
    from pathlib import Path
    from typing import BinaryIO

    from mnetcast_training.settings import ScenarioSettings
    from mnetcast_training.simulator.api import SessionProvider

CATALOGUE_FILENAME = "scenario-catalogue.jsonl"
_REWARD_WEIGHTS = "rewardWeights"
_SEED_BITS = 46
_SEED_MASK = (1 << _SEED_BITS) - 1
_SIGNED_64 = 1 << 63


class ScenarioRequest(BaseModel):
    """A seeded create request and the size it was designed to target."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    target_routers: float
    split: ScenarioSplit
    seed: int
    attempt: int
    request: CreateSessionRequest


class ScenarioCatalogue:
    """A process-safe append-only catalogue of scenario requests and measured router counts."""

    def __init__(self, path: Path) -> None:
        """Use ``path`` as the persistent JSONL catalogue."""
        self._path = path

    @property
    def entries(self) -> tuple[CatalogueEntry, ...]:
        """All known candidate requests, including rejected and interrupted candidates."""
        with self._locked() as handle:
            return tuple(_read_entries(handle).values())

    def find(self, request_id: str) -> CatalogueEntry | None:
        """Look a request up.

        Returns:
            What is known about it, or None if it was never made.

        """
        with self._locked() as handle:
            return _read_entries(handle).get(request_id)

    def reserve(self, candidate: ScenarioRequest) -> bool:
        """Record a request before creating it.

        Returns:
            False if another run already recorded the request; otherwise true.

        """
        entry = CatalogueEntry(
            request_id=candidate.request_id,
            target_routers=candidate.target_routers,
            split=candidate.split,
            seed=candidate.seed,
            attempt=candidate.attempt,
            request=candidate.request,
            status=CatalogueStatus.PENDING,
        )
        with self._locked() as handle:
            entries = _read_entries(handle)
            if entry.request_id in entries:
                return False
            _append_entry(handle, entry)
            return True

    def update(self, entry: CatalogueEntry) -> CatalogueEntry:
        """Append a measured result for a previously reserved request.

        Returns:
            The recorded entry.

        Raises:
            KeyError: if the request has not been reserved.

        """
        with self._locked() as handle:
            if entry.request_id not in _read_entries(handle):
                message = f"Scenario {entry.request_id} was not reserved in the catalogue"
                raise KeyError(message)
            _append_entry(handle, entry)
        return entry

    @contextmanager
    def _locked(self) -> Generator[BinaryIO]:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield handle
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class ScenarioSampler(ScenarioProvider):
    """Generate bounded scenarios, open them, and retain every measured candidate."""

    def __init__(
        self,
        settings: ScenarioSettings,
        reward: RewardSettings,
        sessions: SessionProvider,
        catalogue: ScenarioCatalogue,
    ) -> None:
        """Prepare a sampler for one set of validated scenario settings and reward weights."""
        self._settings = settings
        self._reward = reward
        self._sessions = sessions
        self._catalogue = catalogue

    def _request_for_seed(
        self,
        seed: int,
        split: ScenarioSplit = ScenarioSplit.TRAINING,
        *,
        attempt: int = 0,
        max_routers: int | None = None,
    ) -> ScenarioRequest:
        """Build the same request for the same caller seed, split, ceiling and attempt.

        Returns:
            The deterministic request and its identity.

        Raises:
            ValueError: if the attempt is negative or not an integer.

        """
        _check_seed(seed)
        _check_split(split)
        if isinstance(attempt, bool) or attempt < 0:
            message = "attempt must be a non-negative integer"
            raise ValueError(message)
        ceiling = self._ceiling(max_routers)
        rng = random.Random(_partitioned_seed(seed, split, f"target:{attempt}"))
        lower = math.log(self._settings.min_routers)
        upper = math.log(ceiling)
        target = math.exp(lower + rng.random() * (upper - lower))
        cluster_count = max(1, round(2 * (target / self._settings.min_routers) ** 0.4))
        size_range = max(1, self._settings.max_routers - self._settings.min_routers)
        progress = (target - self._settings.min_routers) / size_range
        mean_cluster_size = 1.0 + 2.0 * progress
        mean_galaxy_size = target / (cluster_count * mean_cluster_size)
        topology_seed = _partitioned_seed(seed, split, f"topology:{attempt}")
        state_seed = _partitioned_seed(seed, split, f"state:{attempt}")
        request = CreateSessionRequest(
            topology=TopologyRequest(
                cluster_count=cluster_count,
                mean_galaxy_size=mean_galaxy_size,
                mean_cluster_size=mean_cluster_size,
                seed=topology_seed,
            ),
            state=StateRequest(
                mean_interface_load=self._settings.mean_interface_load,
                stream_count=max(1, round(target * self._settings.streams_per_router)),
                mean_stream_bandwidth=self._settings.mean_stream_bandwidth_bps,
                mean_subscribers_per_stream=self._settings.mean_subscribers_per_stream,
                mean_replication_points_per_stream=self._settings.mean_replication_points_per_stream,
                seed=state_seed,
            ),
            settings={
                "environment": {
                    "actionSpace": {"rpfOverrides": self._settings.rpf_overrides},
                    "actionMaskLookahead": self._settings.mask_lookahead,
                    "actionMaskOverridesBehindLoss": self._settings.rpf_overrides_behind_loss_only,
                    _REWARD_WEIGHTS: self._reward.model_dump(),
                }
            },
        )
        return ScenarioRequest(
            request_id=scenario_id_of(request),
            target_routers=target,
            split=split,
            seed=seed,
            attempt=attempt,
            request=request,
        )

    @override
    @contextmanager
    def open(
        self,
        seed: int,
        split: ScenarioSplit = ScenarioSplit.TRAINING,
        *,
        max_routers: int | None = None,
    ) -> Generator[SampledScenario]:
        """Open a sampled session, closing every rejected candidate before trying the next one.

        Yields:
            A measured, accepted scenario with its live session.

        Raises:
            ScenarioSamplingError: if no newly generated candidate fits after ``max_attempts`` tries.

        """
        _check_seed(seed)
        _check_split(split)
        ceiling = self._ceiling(max_routers)

        for attempt in range(self._settings.max_attempts):
            candidate = self._request_for_seed(seed, split, attempt=attempt, max_routers=ceiling)
            if not self._catalogue.reserve(candidate):
                continue
            with self._measured(candidate) as sampled:
                if self._fits(sampled.entry, ceiling):
                    yield sampled
                    return
        message = f"No new scenario fit {self._tried(ceiling)}"
        raise ScenarioSamplingError(message)

    @override
    @contextmanager
    def open_same(self, seed: int, split: ScenarioSplit) -> Generator[SampledScenario]:
        _check_seed(seed)
        _check_split(split)
        ceiling = self._settings.max_routers
        for attempt in range(self._settings.max_attempts):
            candidate = self._request_for_seed(seed, split, attempt=attempt)
            known = self._catalogue.find(candidate.request_id)
            if known is None:
                self._catalogue.reserve(candidate)
            elif known.actual_routers is not None and not self._fits(known, ceiling):
                continue  # Creating it again would only give the same size.
            with self._measured(candidate) as sampled:
                if self._fits(sampled.entry, ceiling):
                    yield sampled
                    return
        message = f"No scenario of seed {seed} fits {self._tried(ceiling)}"
        raise ScenarioSamplingError(message)

    @contextmanager
    def _measured(self, candidate: ScenarioRequest) -> Generator[SampledScenario]:
        """Open a reserved candidate, and record its size or that it failed.

        Yields:
            The candidate, whatever its size.

        """
        recorded = False
        try:
            with self._sessions.open(candidate.request) as session:
                entry = self._measure(candidate, session.info.routers)
                recorded = True
                yield SampledScenario(entry, session)
        except BaseException:
            if not recorded:
                self._record(candidate, CatalogueStatus.FAILED)
            raise

    def _fits(self, entry: CatalogueEntry, ceiling: int) -> bool:
        return entry.actual_routers is not None and self._settings.min_routers <= entry.actual_routers <= ceiling

    def _tried(self, ceiling: int) -> str:
        return f"{self._settings.min_routers}..{ceiling} routers in {self._settings.max_attempts} attempts"

    def _record(
        self, candidate: ScenarioRequest, status: CatalogueStatus, routers: int | None = None
    ) -> CatalogueEntry:
        return self._catalogue.update(
            CatalogueEntry(
                request_id=candidate.request_id,
                target_routers=candidate.target_routers,
                split=candidate.split,
                seed=candidate.seed,
                attempt=candidate.attempt,
                request=candidate.request,
                status=status,
                actual_routers=routers,
            )
        )

    def _measure(self, candidate: ScenarioRequest, routers: int) -> CatalogueEntry:
        accepted = self._settings.min_routers <= routers <= self._settings.max_routers
        status = CatalogueStatus.ACCEPTED if accepted else CatalogueStatus.REJECTED
        return self._record(candidate, status, routers)

    def _ceiling(self, max_routers: int | None) -> int:
        ceiling = self._settings.max_routers if max_routers is None else max_routers
        if isinstance(ceiling, bool) or not self._settings.min_routers <= ceiling <= self._settings.max_routers:
            message = f"max_routers must be between {self._settings.min_routers} and {self._settings.max_routers}"
            raise ValueError(message)
        return ceiling


def next_seed(entries: Iterable[CatalogueEntry]) -> int:
    """Continue after the training scenarios that are known already.

    Returns:
        The first seed that was not used, at least 0.

    """
    used = [entry.seed for entry in entries if entry.split == ScenarioSplit.TRAINING]
    return max([-1, *used]) + 1


def scenario_id_of(request: CreateSessionRequest) -> str:
    """Identify what a request generates; the reward weights do not count, because they only score it.

    Returns:
        A hash of the request.

    """
    content = request.model_copy(update={"settings": without_reward_weights(request.settings)})
    serialized = json.dumps(content.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def without_reward_weights(settings: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Leave the weights of the reward's terms out of simulator settings.

    What else is set with them stays, because it changes the terms themselves, such as the headroom threshold.

    Returns:
        The other settings.

    """
    weights = _reward_weights(settings)
    environment = settings.get("environment")
    if not weights or not isinstance(environment, dict):
        return dict(settings)
    others = {name: value for name, value in weights.items() if name not in RewardSettings.model_fields}
    remaining = {name: value for name, value in environment.items() if name != _REWARD_WEIGHTS}
    return {**settings, "environment": {**remaining, _REWARD_WEIGHTS: others} if others else remaining}


def session_reward_weights(settings: dict[str, JsonValue]) -> RewardSettings:
    """Read the weights of the reward's terms from the simulator settings of a session.

    A weight that is missing or 0 fails the validation, because its term could not be recovered from the reward.

    Returns:
        The weights.

    """
    weights = _reward_weights(settings)
    return RewardSettings.model_validate({
        name: value for name, value in weights.items() if name in RewardSettings.model_fields
    })


def _reward_weights(settings: dict[str, JsonValue]) -> dict[str, JsonValue]:
    environment = settings.get("environment")
    weights = environment.get(_REWARD_WEIGHTS) if isinstance(environment, dict) else None
    return weights if isinstance(weights, dict) else {}


def _check_seed(seed: int) -> None:
    if isinstance(seed, bool) or not -(1 << 63) <= seed < _SIGNED_64:
        message = "seed must be a signed 64-bit integer"
        raise ValueError(message)


def _check_split(split: object) -> None:
    if not isinstance(split, ScenarioSplit):
        message = "split must be a ScenarioSplit member"
        raise TypeError(message)


def _partitioned_seed(seed: int, split: ScenarioSplit, purpose: str) -> int:
    partition = tuple(ScenarioSplit).index(split)
    value = (
        int.from_bytes(hashlib.blake2b(f"{seed}:{split.value}:{purpose}".encode(), digest_size=8).digest(), "big")
        & _SEED_MASK
    )
    return value | (partition << _SEED_BITS)


def _read_entries(handle: BinaryIO) -> dict[str, CatalogueEntry]:
    handle.seek(0)
    content = handle.read()
    complete = content[: content.rfind(b"\n") + 1]
    if complete != content:
        os.ftruncate(handle.fileno(), len(complete))
    entries: dict[str, CatalogueEntry] = {}
    for line in complete.splitlines():
        entry = CatalogueEntry.model_validate_json(line)
        entries[entry.request_id] = entry
    return entries


def _append_entry(handle: BinaryIO, entry: CatalogueEntry) -> None:
    handle.seek(0, os.SEEK_END)
    handle.write((entry.model_dump_json() + "\n").encode())
    handle.flush()
    os.fsync(handle.fileno())
