# Copyright (c) 2026 Jaroslav Tóth
"""The files of a run."""

from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Self

import torch

from mnetcast_training.model import architecture_of, save_model
from mnetcast_training.settings import Settings
from mnetcast_training.utils.files import write_atomically

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from mnetcast_training.engine import TrainingState

_FORMAT = 2  # 2: the network gives compressed scores.
_CHECKPOINTS = "checkpoints"
_PATTERN = "step-*.pt"


class RunError(Exception):
    """A run cannot be started or continued."""


class RunDirectory:
    """The directory of one run, with its settings, its latest checkpoints and its model."""

    def __init__(self, path: Path) -> None:
        """Wrap a directory; use `create` or `find`."""
        self._path = path

    @classmethod
    def create(cls, runs: Path, settings: Settings) -> Self:
        """Begin a run, named after the current time (UTC), so that names sort by age.

        Args:
            runs: the directory of all runs.
            settings: of the run; they are written down to be read by people, and a checkpoint has them too.

        Returns:
            The directory.

        """
        name = datetime.now(tz=UTC).strftime("%Y%m%d-%H%M%S-%f")
        (runs / name / _CHECKPOINTS).mkdir(parents=True)
        text = settings.model_dump_json(indent=2) + "\n"
        write_atomically(runs / name / "settings.json", lambda file: file.write(text.encode()))
        return cls(runs / name)

    @classmethod
    def find(cls, runs: Path, name: str | None) -> Self:
        """Find a run that has a checkpoint.

        Args:
            runs: the directory of all runs.
            name: the run, or None for the one started last.

        Returns:
            Its directory.

        Raises:
            RunError: if there is none.

        """
        # Other directories may be there too.
        known = {path.parent.parent.name for path in runs.glob(f"*/{_CHECKPOINTS}/{_PATTERN}")}
        if not known:
            message = f"There is no run with a checkpoint in {runs}; start one with: uv run training train"
            raise RunError(message)
        if name is not None and name not in known:
            message = f"There is no run {name} with a checkpoint in {runs}; there are: {', '.join(sorted(known))}"
            raise RunError(message)
        return cls(runs / (name or max(known)))

    @property
    def name(self) -> str:
        """What the run is called on the command line."""
        return self._path.name

    @property
    def log(self) -> Path:
        """Where the command writes what it shows."""
        return self._path / "train.log"

    @property
    def metrics(self) -> Path:
        """Where the numbers of every episode are."""
        return self._path / "metrics.jsonl"

    @property
    def evaluations(self) -> Path:
        """Where the comparisons with the baselines are."""
        return self._path / "evaluations.jsonl"

    @property
    def best(self) -> Path:
        """The network that had the best result on the validation networks, if the run was evaluated on the way."""
        return self._path / "best.pt"

    @property
    def plots(self) -> Path:
        """The directory for drawings of the metrics."""
        return self._path / "plots"

    @contextmanager
    def locked(self) -> Generator[None]:
        """Keep other processes from continuing the run during a ``with`` block.

        Yields:
            Nothing.

        Raises:
            RunError: if another process has it.

        """
        with (self._path / ".lock").open("w") as file:  # The lock ends with the process, however it ends.
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                message = f"Run {self.name} is still working in another process"
                raise RunError(message) from error
            yield

    def save(self, state: TrainingState) -> None:
        """Write a checkpoint and the model, and delete the oldest checkpoints."""
        settings = state.settings
        document = {"format": _FORMAT, "settings": settings.model_dump_json(), "state": state.state_dict()}
        path = self._path / _CHECKPOINTS / f"step-{state.steps:012d}.pt"
        write_atomically(path, lambda file: torch.save(document, file))
        save_model(self._path / "model.pt", state.network, settings.model)
        for old in self._checkpoints()[: -settings.run.checkpoints_kept]:
            old.unlink()

    def save_best(self, state: TrainingState) -> None:
        """Keep the current network apart from the checkpoints, which are deleted after a while."""
        save_model(self.best, state.network, state.settings.model)

    def load(self) -> tuple[Settings, dict[str, Any]]:
        """Read the latest checkpoint.

        Returns:
            The settings of the run, and what `TrainingState.load_state_dict` needs.

        Raises:
            RunError: if another version of the code wrote it.

        """
        path = self._checkpoints()[-1]
        document: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
        if document["format"] != _FORMAT:
            message = f"{path} has format {document['format']}, but this code reads format {_FORMAT}"
            raise RunError(message)
        settings = json.loads(document["settings"])
        settings["model"] = architecture_of(settings["model"])
        # Any other setting that is newer than the checkpoint takes its current value.
        return Settings.model_validate(settings), document["state"]

    def _checkpoints(self) -> list[Path]:
        return sorted((self._path / _CHECKPOINTS).glob(_PATTERN))
