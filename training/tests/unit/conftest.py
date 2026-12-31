# Copyright (c) 2026 Jaroslav Tóth
"""What several unit tests use."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def one_thread() -> Iterator[None]:
    """Calculate in one thread, because sharing out such small networks takes longer than calculating them.

    Yields:
        Nothing.

    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
