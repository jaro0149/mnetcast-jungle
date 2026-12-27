# Copyright (c) 2026 Jaroslav Tóth
"""The only place that chooses how data is stored."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mnetcast_training.store.directory import DirectoryStore

if TYPE_CHECKING:
    from pathlib import Path

    from mnetcast_training.store.api import DataStore


def open_store(path: Path) -> DataStore:
    """Use the store in a directory, which is created with the first write.

    Returns:
        The store.

    """
    return DirectoryStore(path)
