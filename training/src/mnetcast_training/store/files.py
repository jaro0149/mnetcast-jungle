# Copyright (c) 2026 Jaroslav Tóth
"""Directories that appear only when they are complete, and tables whose columns have names."""

from __future__ import annotations

import os
import shutil
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

SCHEMA_VERSION = 1


class StoreError(RuntimeError):
    """Stored data is missing, does not fit, or cannot be read by this version."""


class MissingColumnError(StoreError):
    """Stored data lacks a column that is needed."""


@dataclass(frozen=True, eq=False)
class Table:
    """Numbers whose last axis has a name per column."""

    names: tuple[str, ...]
    values: NDArray[np.floating[Any]]

    def select(self, names: Sequence[str]) -> NDArray[np.floating[Any]]:
        """Take columns by name, so that neither their stored order nor additional ones matter.

        Returns:
            The values with the given columns, in the given order.

        Raises:
            MissingColumnError: if a column is not stored.

        """
        missing = [name for name in names if name not in self.names]
        if missing:
            message = f"The stored data has no {', '.join(missing)}; it has {', '.join(self.names)}"
            raise MissingColumnError(message)
        return self.values[..., [self.names.index(name) for name in names]]


@dataclass(frozen=True)
class JsonFile:
    """A JSON file to write: its name and its text."""

    name: str
    text: str


@dataclass(frozen=True, eq=False)
class ArrayFile:
    """An ``.npz`` file to write: its name and its arrays by name."""

    name: str
    arrays: Mapping[str, NDArray[Any]]


def check_schema(version: int, path: Path) -> None:
    """Refuse data that another version of the layout wrote.

    Raises:
        StoreError: if the version is not the current one.

    """
    if version != SCHEMA_VERSION:
        message = f"{path} has schema version {version}, but this code reads version {SCHEMA_VERSION}"
        raise StoreError(message)


def read_arrays(path: Path) -> dict[str, NDArray[Any]]:
    """Read every array of an ``.npz`` file.

    Returns:
        The arrays by name.

    """
    with np.load(path, allow_pickle=False) as stored:
        return {name: stored[name] for name in stored.files}


def write_directory(target: Path, incomplete: Path, document: JsonFile, arrays: ArrayFile) -> bool:
    """Write a JSON and an ``.npz`` file into a new directory that appears in one step.

    Args:
        target: the directory to create.
        incomplete: where it is written first, on the same file system. A killed process leaves its files there.
        document: the JSON file.
        arrays: the ``.npz`` file.

    Returns:
        False if the directory exists already, which leaves it as it is.

    Raises:
        OSError: if the files cannot be written.

    """
    temporary = incomplete / str(uuid.uuid4())
    temporary.mkdir(parents=True)
    try:
        with (temporary / document.name).open("w", encoding="utf-8") as text:
            text.write(document.text + "\n")
            text.flush()
            os.fsync(text.fileno())
        with (temporary / arrays.name).open("wb") as binary:
            np.savez_compressed(binary, allow_pickle=False, **arrays.arrays)
            binary.flush()
            os.fsync(binary.fileno())
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            temporary.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            return False
        _sync_directory(target.parent)
        return True
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
