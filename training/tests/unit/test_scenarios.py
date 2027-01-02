# Copyright (c) 2026 Jaroslav Tóth
"""Tests for seeded scenario generation, sampling and the persistent catalogue."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import pytest
from pydantic import ValidationError

from mnetcast_training.settings import load_settings
from mnetcast_training.simulator import (
    CatalogueEntry,
    CatalogueStatus,
    CreateSessionRequest,
    ScenarioSamplingError,
    ScenarioSplit,
)
from mnetcast_training.simulator.scenarios import ScenarioCatalogue, ScenarioRequest, ScenarioSampler
from tests.scenario_groups import size_group

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path


@dataclass(frozen=True)
class _Info:
    routers: int


@dataclass(frozen=True)
class _Session:
    info: _Info


class _Sessions:
    def __init__(self, outcomes: list[int | BaseException]) -> None:
        self.outcomes = outcomes
        self.requests: list[CreateSessionRequest] = []
        self.closed: list[CreateSessionRequest] = []

    @contextmanager
    def open(self, request: CreateSessionRequest) -> Generator[_Session]:
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        try:
            yield _Session(_Info(outcome))
        finally:
            self.closed.append(request)


def _sampler(
    path: Path,
    outcomes: list[int | BaseException],
    *,
    max_attempts: int = 4,
    catalogue_path: Path | None = None,
) -> tuple[ScenarioSampler, _Sessions, ScenarioCatalogue]:
    defaults = load_settings()
    settings = defaults.scenarios.model_copy(update={"max_attempts": max_attempts})
    sessions = _Sessions(outcomes)
    catalogue = ScenarioCatalogue(catalogue_path or path / "scenario-catalogue.jsonl")
    return ScenarioSampler(settings, defaults.reward, cast("Any", sessions), catalogue), sessions, catalogue


def _sample_entry(sampler: ScenarioSampler, seed: int, split: ScenarioSplit = ScenarioSplit.TRAINING) -> CatalogueEntry:
    with sampler.open(seed, split) as sampled:
        return sampled.entry


def _scenario_request(entry: CatalogueEntry) -> ScenarioRequest:
    return ScenarioRequest(
        request_id=entry.request_id,
        target_routers=entry.target_routers,
        split=entry.split,
        seed=entry.seed,
        attempt=entry.attempt,
        request=entry.request,
    )


def _open_scenario(sampler: ScenarioSampler, split: object) -> None:
    with sampler.open(1729, cast("ScenarioSplit", split)):
        pytest.fail("A string split must not open a session")


def test_request_is_reproducible_and_seed_sets_are_disjoint(tmp_path: Path) -> None:
    """Keep topology and state seeds stable while assigning each split its own signed-long range."""
    sampler, _, _ = _sampler(tmp_path, [40] * 303, max_attempts=1)
    by_split = {split: _sample_entry(sampler, 1729, split) for split in ScenarioSplit}
    reference, _, _ = _sampler(tmp_path, [40], max_attempts=1, catalogue_path=tmp_path / "reference-catalogue.jsonl")

    assert _scenario_request(by_split[ScenarioSplit.TRAINING]) == _scenario_request(
        _sample_entry(reference, 1729, ScenarioSplit.TRAINING)
    )
    sets: list[set[int]] = []
    for split in ScenarioSplit:
        seeds: set[int] = set()
        for seed in range(100):
            request = _sample_entry(sampler, seed, split).request
            seeds.update((request.topology.seed & ((1 << 48) - 1), request.state.seed & ((1 << 48) - 1)))
        sets.append(seeds)
    assert sets[0].isdisjoint(sets[1])
    assert sets[0].isdisjoint(sets[2])
    assert sets[1].isdisjoint(sets[2])


def test_split_requires_enum_member(tmp_path: Path) -> None:
    """Reject string values even though ScenarioSplit is a string enum."""
    sampler, sessions, catalogue = _sampler(tmp_path, [])
    with pytest.raises(TypeError, match="ScenarioSplit member"):
        _open_scenario(sampler, "training")

    assert sessions.requests == []
    assert catalogue.entries == ()


def test_max_routers_is_keyword_only(tmp_path: Path) -> None:
    """Keep the optional curriculum ceiling explicit at call sites."""
    sampler, _, _ = _sampler(tmp_path, [])
    open_scenario = cast("Callable[..., object]", sampler.open)

    with pytest.raises(TypeError, match="positional"):
        open_scenario(1729, ScenarioSplit.TRAINING, 128)


def test_traffic_scales_with_target_and_simulator_settings_are_explicit(tmp_path: Path) -> None:
    """Keep background load enabled and scale multicast streams by the sampled target size."""
    settings = load_settings()
    sampler, _, _ = _sampler(tmp_path, [40])
    candidate = _sample_entry(sampler, 51)
    state = candidate.request.state

    assert candidate.request.topology.seed != state.seed
    assert state.mean_interface_load == settings.scenarios.mean_interface_load > 0
    assert state.stream_count == max(1, round(candidate.target_routers * settings.scenarios.streams_per_router))
    assert state.mean_stream_bandwidth == settings.scenarios.mean_stream_bandwidth_bps
    assert candidate.request.settings == {
        "environment": {
            "actionSpace": {"rpfOverrides": settings.scenarios.rpf_overrides},
            "actionMaskLookahead": settings.scenarios.mask_lookahead,
            "actionMaskOverridesBehindLoss": settings.scenarios.rpf_overrides_behind_loss_only,
            "rewardWeights": settings.reward.model_dump(),
        }
    }


def test_actual_size_is_recorded_and_rejected_sessions_are_closed(tmp_path: Path) -> None:
    """Reject by measured routers, close the rejected session, and return a live accepted session."""
    expected = 40
    sampler, sessions, catalogue = _sampler(tmp_path, [11, expected])

    with sampler.open(23) as sampled:
        assert sampled.entry.actual_routers == sampled.session.info.routers == expected
        assert sampled.entry.accepted
        assert sessions.closed == sessions.requests[:1]

    assert sessions.closed == sessions.requests
    assert [entry.status for entry in catalogue.entries] == [CatalogueStatus.REJECTED, CatalogueStatus.ACCEPTED]
    assert [entry.actual_routers for entry in catalogue.entries] == [11, 40]


def test_curriculum_ceiling_keeps_larger_catalogue_entries(tmp_path: Path) -> None:
    """Retain globally valid larger scenarios but only yield candidates within the current ceiling."""
    expected = 50
    sampler, sessions, catalogue = _sampler(tmp_path, [300, expected])

    with sampler.open(24, max_routers=128) as sampled:
        assert sampled.entry.actual_routers == expected

    assert sessions.closed == sessions.requests
    assert [entry.actual_routers for entry in catalogue.entries] == [300, 50]
    assert all(entry.status == CatalogueStatus.ACCEPTED for entry in catalogue.entries)


def test_catalogue_persists_requests_and_prevents_recreating_them(tmp_path: Path) -> None:
    """A restarted sampler sees measured entries and does not create an identical request again."""
    path = tmp_path / "scenario-catalogue.jsonl"
    expected = 30
    sampler, sessions, catalogue = _sampler(tmp_path, [expected], max_attempts=1, catalogue_path=path)
    with sampler.open(91) as sampled:
        request_id = sampled.entry.request_id

    restarted, restarted_sessions, restarted_catalogue = _sampler(tmp_path, [], max_attempts=1, catalogue_path=path)
    with pytest.raises(ScenarioSamplingError, match="1 attempts"), restarted.open(91):
        pytest.fail("A previously sampled request must not be opened again")

    assert sessions.requests == sessions.closed
    assert restarted_sessions.requests == []
    (entry,) = restarted_catalogue.entries
    assert entry.request_id == request_id
    assert entry.actual_routers == expected
    assert entry.status == CatalogueStatus.ACCEPTED
    assert len(catalogue.entries) == 1


def test_the_network_of_a_seed_can_be_opened_again(tmp_path: Path) -> None:
    """Use the same request every time, without creating one again that is known to have the wrong size."""
    routers = 40
    sampler, sessions, catalogue = _sampler(tmp_path, [600, routers, routers])

    for _ in range(2):
        with sampler.open_same(7, ScenarioSplit.VALIDATION) as sampled:
            assert sampled.entry.actual_routers == routers

    rejected, first, second = sessions.requests
    assert first == second != rejected
    assert [entry.accepted for entry in catalogue.entries] == [False, True]

    sampler, _, _ = _sampler(tmp_path, [600], max_attempts=1, catalogue_path=tmp_path / "other.jsonl")
    with (
        pytest.raises(ScenarioSamplingError, match=r"seed 7 fits 12\.\.500 routers"),
        sampler.open_same(7, ScenarioSplit.VALIDATION),
    ):
        pytest.fail("No candidate fits")


def test_scenario_models_round_trip_nested_requests_and_enums(tmp_path: Path) -> None:
    """Use Pydantic JSON methods to preserve nested simulator models and enum values."""
    sampler, _, _ = _sampler(tmp_path, [40])
    candidate = _scenario_request(_sample_entry(sampler, 97))
    restored_candidate = ScenarioRequest.model_validate_json(candidate.model_dump_json())
    entry = CatalogueEntry(
        request_id=candidate.request_id,
        target_routers=candidate.target_routers,
        split=candidate.split,
        seed=candidate.seed,
        attempt=candidate.attempt,
        request=candidate.request,
        status=CatalogueStatus.ACCEPTED,
        actual_routers=40,
    )
    restored_entry = CatalogueEntry.model_validate_json(entry.model_dump_json())

    assert restored_candidate == candidate
    assert restored_entry == entry
    assert isinstance(restored_entry.request, CreateSessionRequest)
    assert restored_entry.split is ScenarioSplit.TRAINING
    assert restored_entry.status is CatalogueStatus.ACCEPTED


def test_legacy_catalogue_record_loads_and_pydantic_appends_same_schema(tmp_path: Path) -> None:
    """Load the previous JSONL representation and append model-serialized records compatibly."""
    sampler, _, _ = _sampler(tmp_path, [40])
    candidate = _scenario_request(_sample_entry(sampler, 98))
    legacy_payload = {
        "request_id": candidate.request_id,
        "target_routers": candidate.target_routers,
        "split": candidate.split.value,
        "seed": candidate.seed,
        "attempt": candidate.attempt,
        "request": candidate.request.model_dump(mode="json"),
        "status": CatalogueStatus.PENDING.value,
        "actual_routers": None,
    }
    path = tmp_path / "legacy.jsonl"
    catalogue = ScenarioCatalogue(path)
    path.write_text(json.dumps(legacy_payload, sort_keys=True, separators=(",", ":")) + "\n")

    (legacy_entry,) = catalogue.entries
    measured_entry = legacy_entry.model_copy(update={"status": CatalogueStatus.ACCEPTED, "actual_routers": 40})
    assert catalogue.update(measured_entry) == measured_entry
    written_records = [json.loads(line) for line in path.read_text().splitlines()]

    assert written_records[0] == legacy_payload
    assert set(written_records[1]) == set(legacy_payload)
    assert "cluster_count" in written_records[1]["request"]["topology"]
    assert "clusterCount" not in written_records[1]["request"]["topology"]
    assert ScenarioCatalogue(path).entries == (measured_entry,)


def test_malformed_complete_catalogue_record_fails_validation(tmp_path: Path) -> None:
    """Do not silently discard a complete but invalid catalogue record."""
    path = tmp_path / "malformed.jsonl"
    catalogue = ScenarioCatalogue(path)
    path.write_text('{"request_id":"incomplete"}\n')

    with pytest.raises(ValidationError):
        assert len(catalogue.entries) == 0


def test_exhaustion_is_bounded_and_records_rejected_candidates(tmp_path: Path) -> None:
    """Stop after the configured attempts and preserve every measured rejection."""
    out_of_range = 501
    sampler, sessions, catalogue = _sampler(tmp_path, [out_of_range], max_attempts=1)

    with pytest.raises(ScenarioSamplingError, match=r"12\.\.500 routers"), sampler.open(92):
        pytest.fail("An out-of-range candidate must not be yielded")

    assert sessions.closed == sessions.requests
    assert len(catalogue.entries) == 1
    assert catalogue.entries[0].actual_routers == out_of_range
    assert catalogue.entries[0].status == CatalogueStatus.REJECTED


def test_failed_create_is_recorded_without_repeating_the_request(tmp_path: Path) -> None:
    """Preserve a create failure in the catalogue so a later run will not repeat the expensive request."""
    sampler, sessions, catalogue = _sampler(tmp_path, [RuntimeError("create failed")], max_attempts=1)

    with pytest.raises(RuntimeError, match="create failed"), sampler.open(93):
        pytest.fail("The failed create must not yield a session")

    assert sessions.requests
    assert catalogue.entries[0].status == CatalogueStatus.FAILED


def test_session_closes_when_the_caller_raises(tmp_path: Path) -> None:
    """Close the live session on error without overwriting its measured catalogue entry."""
    sampler, sessions, catalogue = _sampler(tmp_path, [30])
    error = RuntimeError("episode failed")

    with pytest.raises(RuntimeError, match="episode failed"), sampler.open(96):
        raise error

    assert sessions.closed == sessions.requests
    assert catalogue.entries[0].status == CatalogueStatus.ACCEPTED


def test_catalogue_reservation_is_safe_for_concurrent_samplers(tmp_path: Path) -> None:
    """Only one process/thread can reserve a particular request id."""
    sampler, _, _ = _sampler(tmp_path, [40])
    candidate = _scenario_request(_sample_entry(sampler, 94))
    catalogue = ScenarioCatalogue(tmp_path / "concurrent-catalogue.jsonl")

    def reserve(_: int) -> bool:
        return catalogue.reserve(candidate)

    with ThreadPoolExecutor(max_workers=8) as workers:
        reservations = list(workers.map(reserve, range(8)))

    assert reservations.count(True) == 1
    assert len(catalogue.entries) == 1
    assert catalogue.entries[0].status == CatalogueStatus.PENDING


def test_partial_catalogue_tail_is_repaired_before_the_next_reservation(tmp_path: Path) -> None:
    """Repair the interrupted final line while preserving complete entries before it."""
    path = tmp_path / "interrupted.jsonl"
    sampler, _, catalogue = _sampler(tmp_path, [40, 40], catalogue_path=path)
    previous = _sample_entry(sampler, 94)
    with path.open("ab") as handle:
        handle.write(b'{"interrupted":')

    candidate = _sample_entry(sampler, 95)
    assert [entry.request_id for entry in catalogue.entries] == [previous.request_id, candidate.request_id]


@pytest.mark.parametrize(
    ("routers", "expected"),
    [
        (11, "below range"),
        (12, "12-31"),
        (31, "12-31"),
        (32, "32-63"),
        (63, "32-63"),
        (64, "64-127"),
        (127, "64-127"),
        (128, "128-255"),
        (255, "128-255"),
        (256, "256+"),
        (500, "256+"),
    ],
)
def test_size_groups(routers: int, expected: str) -> None:
    """Classify the full current router range into stable power-of-two groups."""
    if expected == "below range":
        with pytest.raises(ValueError, match="at least 12 routers"):
            size_group(routers)
    else:
        assert size_group(routers) == expected


@pytest.mark.parametrize(
    ("seed", "max_routers"),
    [(1 << 63, None), (1, 11), (1, 501)],
)
def test_invalid_seed_and_curriculum_bounds_are_rejected(tmp_path: Path, seed: int, max_routers: int | None) -> None:
    """Reject seeds outside signed 64-bit and curriculum limits outside the configured range."""
    sampler, _, _ = _sampler(tmp_path, [])

    if max_routers is None:
        with pytest.raises(ValueError, match="signed 64-bit"), sampler.open(seed):
            pytest.fail("An invalid seed must be rejected before creating a session")
    else:
        with pytest.raises(ValueError, match="max_routers"), sampler.open(seed, max_routers=max_routers):
            pytest.fail("An invalid curriculum ceiling must fail before creating a session")


def test_other_reward_weights_are_the_same_scenario(tmp_path: Path) -> None:
    """Know a network again after the weights changed, so that it is not sampled twice."""
    sampler, sessions, catalogue = _sampler(tmp_path, [40], max_attempts=1)
    entry = _sample_entry(sampler, 77)
    settings = load_settings()
    reward = settings.reward.model_copy(update={"loss": 2 * settings.reward.loss})
    reweighted = ScenarioSampler(
        settings.scenarios.model_copy(update={"max_attempts": 1}), reward, cast("Any", sessions), catalogue
    )

    with pytest.raises(ScenarioSamplingError), reweighted.open(77):
        pytest.fail("The network is in the catalogue already")

    assert [known.request_id for known in catalogue.entries] == [entry.request_id]
