"""Order-preserving parallel execution of independent scientific runs.

Every run is independent and fully determined by its task (seed, instance,
configuration), so executing tasks concurrently in worker processes cannot
change the results: tasks are submitted in order and their outcomes are
returned in the same order as the input.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")

DEFAULT_WORKERS = 0


def available_workers() -> int:
    """Return the usable CPU count, accounting for affinity masks."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def resolve_workers(workers: int) -> int:
    """Normalize a requested worker count: 0 means all available CPUs."""
    if type(workers) is not int or workers < 0:
        raise ValueError("workers must be a non-negative integer")
    return available_workers() if workers == 0 else min(workers, available_workers())


def parallel_map(
    function: Callable[[T], R],
    tasks: Sequence[T],
    *,
    workers: int = DEFAULT_WORKERS,
    executor: Executor | None = None,
    threads: bool = False,
) -> tuple[R, ...]:
    """Apply ``function`` to every task and return results in task order.

    Process workers require picklable tasks; ``threads`` selects a thread
    pool instead, suited to I/O-bound work with closures.
    """
    values = tuple(tasks)
    if not values:
        return ()
    resolved = resolve_workers(workers)
    if executor is not None:
        return tuple(executor.map(function, values))
    if resolved == 1:
        return tuple(function(task) for task in values)
    if threads:
        with ThreadPoolExecutor(max_workers=resolved) as pool:
            return tuple(pool.map(function, values))
    with ProcessPoolExecutor(max_workers=resolved) as pool:
        return tuple(pool.map(function, values))
