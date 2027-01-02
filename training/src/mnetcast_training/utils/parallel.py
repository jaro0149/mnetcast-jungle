# Copyright (c) 2026 Jaroslav Tóth
"""Work in several threads that ends early when something fails."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


class _StoppedError(Exception):
    """The work ends early, so what is unfinished is given up."""


def work_in_parallel[Item, Result](
    work: Callable[[Item, Callable[[], None]], Result],
    items: Iterable[Item],
    *,
    workers: int,
    report: Callable[[Result], None],
) -> tuple[Result, ...]:
    """Do the same with several items at a time.

    If one fails or the caller is interrupted, no other item is begun, and this waits until those in work have ended.

    Args:
        work: gets an item, and a function to call between its steps, which raises an error when the work has to end.
        items: taken only when a worker is about to be free.
        workers: how many items at the same time.
        report: called in the caller's thread with each result, in the order of the items.

    Returns:
        The results, in the order of the items.

    """
    stopped = Event()

    def check() -> None:
        if stopped.is_set():
            raise _StoppedError

    def start(item: Item) -> Result:
        check()
        return work(item, check)

    results: list[Result] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        try:
            for result in executor.map(start, items, buffersize=workers):
                results.append(result)
                report(result)
        finally:
            stopped.set()  # Before the executor waits for its threads.
    return tuple(results)
