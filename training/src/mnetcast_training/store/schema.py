# Copyright (c) 2026 Jaroslav Tóth
"""What stored data has in common, wherever it is stored: its version, its tables and its errors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    from numpy.typing import NDArray

SCHEMA_VERSION = 2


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
