# Copyright (c) 2026 Jaroslav Tóth
"""Test helpers for reporting sampled router-size coverage."""

_SIZE_GROUPS = (
    (12, "12-31"),
    (32, "32-63"),
    (64, "64-127"),
    (128, "128-255"),
    (256, "256+"),
)


def size_group(routers: int) -> str:
    """Return the power-of-two router group used to report sample coverage.

    Returns:
        The group's inclusive range, with an open upper bound on the final group.

    Raises:
        ValueError: if fewer than 12 routers are given.

    """
    if routers < _SIZE_GROUPS[0][0]:
        message = f"A training scenario must have at least 12 routers, got {routers}"
        raise ValueError(message)
    return next(label for lower, label in reversed(_SIZE_GROUPS) if routers >= lower)
