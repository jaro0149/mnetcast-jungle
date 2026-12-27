# Copyright (c) 2026 Jaroslav Tóth
"""Files that remember which simulator sessions a run has open, so that they can be deleted if it crashes."""

from __future__ import annotations

import fcntl
import json
import os
import time
import uuid
from threading import Lock
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_SUFFIX = ".jsonl"


class SessionLedger:
    """The names of one run's open sessions, one JSON object per line.

    The run holds a lock on its file. The operating system releases it when the process ends, however it ends, so a file
    that can be locked belongs to a run that is gone. Lines are only added, so a crash can at most cut the last one.
    """

    def __init__(self, path: Path, descriptor: int, simulator: str, names: set[str]) -> None:
        """Wrap a locked file; use `create` or `abandoned`."""
        self.simulator = simulator
        self._path = path
        self._descriptor = descriptor
        self._names = names
        self._lock = Lock()

    @classmethod
    def create(cls, directory: Path, simulator: str) -> Self:
        """Start a file for this run.

        Args:
            directory: where the files of all runs are.
            simulator: the address of the simulator the sessions are on.

        Returns:
            The empty ledger.

        """
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{uuid.uuid4()}{_SUFFIX}"
        # Locked under another name first, so that no other run finds it unlocked.
        hidden = path.with_suffix(".new")
        descriptor = os.open(hidden, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_APPEND, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        ledger = cls(path, descriptor, simulator, set())
        ledger._write("simulator", simulator)
        hidden.rename(path)
        return ledger

    @classmethod
    def abandoned(cls, directory: Path) -> Iterator[Self]:
        """Find the files of runs that are gone, and lock them.

        Yields:
            Each ledger; the caller closes it.

        """
        for path in sorted(directory.glob(f"*{_SUFFIX}")):
            try:
                descriptor = os.open(path, os.O_RDWR | os.O_APPEND)
            except FileNotFoundError:
                continue  # Another run has just dealt with it.
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(descriptor)
                continue
            simulator, names = _read(descriptor)
            yield cls(path, descriptor, simulator, names)

    @property
    def names(self) -> frozenset[str]:
        """The sessions that may exist."""
        with self._lock:
            return frozenset(self._names)

    @property
    def age_seconds(self) -> float:
        """The time since the last change."""
        return time.time() - os.fstat(self._descriptor).st_mtime

    def add(self, name: str) -> None:
        """Remember a session; call it before creating the session."""
        with self._lock:
            self._write("opened", name)
            self._names.add(name)

    def remove(self, name: str) -> None:
        """Forget a session that does not exist any more."""
        with self._lock:
            self._write("closed", name)
            self._names.discard(name)

    def close(self, *, keep: bool) -> None:
        """Release the file, and delete it unless its sessions still have to be deleted."""
        if not keep:
            self._path.unlink(missing_ok=True)
        os.close(self._descriptor)

    def _write(self, key: str, value: str) -> None:
        os.write(self._descriptor, (json.dumps({key: value}) + "\n").encode())


def _read(descriptor: int) -> tuple[str, set[str]]:
    """Read a ledger, and cut off a last line that a crash left incomplete.

    Returns:
        The simulator's address and the names of the open sessions.

    """
    # Read through the descriptor, because another run may have deleted the file in the meantime.
    content = os.pread(descriptor, os.fstat(descriptor).st_size, 0)
    complete = content[: content.rfind(b"\n") + 1]
    if complete != content:
        os.ftruncate(descriptor, len(complete))
    simulator = ""
    names: set[str] = set()
    for line in complete.splitlines():
        for key, value in json.loads(line).items():
            if key == "simulator":
                simulator = value
            elif key == "opened":
                names.add(value)
            else:
                names.discard(value)
    return simulator, names
