# Copyright (c) 2026 Jaroslav Tóth
"""Files that appear only when they are complete."""

from __future__ import annotations

import os
import uuid
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def write_atomically(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Create or replace a file in one step, so that a crash leaves the old one or the new one.

    Args:
        path: the file; its directory must exist.
        write: writes the content.

    """
    temporary = path.with_name(f".{path.name}.{uuid.uuid4()}")
    try:
        with temporary.open("wb") as file:
            write(file)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
