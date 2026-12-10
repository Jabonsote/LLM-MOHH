"""Order-preserving parallel execution of independent scientific runs.

Every run is independent and fully determined by its task (seed, instance,
configuration), so executing tasks concurrently cannot change the results:
tasks are submitted in order and their outcomes are returned in the same
order as the input.

Worker count resolution mirrors cluster execution: an explicit ``workers``
value wins, then ``MOHH_WORKERS``, then the SLURM allocation
(``SLURM_CPUS_PER_TASK`` / ``SLURM_CPUS_ON_NODE``), then the CPU count.

References:
- Slurm workload manager, ``sbatch --cpus-per-task`` semantics
  (https://slurm.schedmd.com/sbatch.html).
- Is there a map? Python's ``concurrent.futures.Executor.map`` preserves
  input order (https://docs.python.org/3/library/concurrent.futures.html).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from typing import Literal, TypeVar, overload

T = TypeVar("T")
R = TypeVar("R")

DEFAULT_WORKERS = 0


def available_workers() -> int:
    """Return the usable worker count from the environment and CPU affinity."""
    for variable in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        digits = ""
        for character in os.environ.get(variable, "").strip():
            if character.isdigit():
                digits += character
            elif digits:
                break
        if digits and int(digits) >= 1:
            return int(digits)
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def resolve_workers(workers: int) -> int:
    """Normalize a requested worker count: 0 means the environment default."""
    if type(workers) is not int or workers < 0:
        raise ValueError("workers must be a non-negative integer")
    if workers:
        return min(workers, available_workers())
    override = os.environ.get("MOHH_WORKERS", "").strip()
    if override.isdigit() and int(override) >= 1:
        return min(int(override), available_workers())
    return available_workers()


@overload
def parallel_map(
    function: Callable[[T], R],
    tasks: Sequence[T],
    *,
    workers: int = ...,
    executor: Executor | None = ...,
    threads: bool = ...,
    on_error: Literal["raise"] = ...,
) -> tuple[R, ...]: ...


@overload
def parallel_map(
    function: Callable[[T], R],
    tasks: Sequence[T],
    *,
    workers: int = ...,
    executor: Executor | None = ...,
    threads: bool = ...,
    on_error: Literal["record"],
) -> tuple[R | dict[str, object], ...]: ...


def parallel_map(
    function: Callable[[T], R],
    tasks: Sequence[T],
    *,
    workers: int = DEFAULT_WORKERS,
    executor: Executor | None = None,
    threads: bool = False,
    on_error: str = "raise",
) -> tuple[R | dict[str, object], ...]:
    """Apply ``function`` to every task and return results in task order.

    Process workers require picklable tasks; ``threads`` selects a thread
    pool instead, suited to work with closures. ``on_error="record"`` turns a
    failed task into ``{"error", "task", "index"}`` instead of aborting.
    """
    values = tuple(tasks)
    if on_error not in ("raise", "record"):
        raise ValueError("on_error must be 'raise' or 'record'")
    if not values:
        return ()
    resolved = resolve_workers(workers)
    if executor is not None:
        return _submit(executor, function, values, on_error)
    if resolved == 1:
        return _sequential(function, values, on_error)
    if threads:
        with ThreadPoolExecutor(max_workers=resolved) as pool:
            return _submit(pool, function, values, on_error)
    with ProcessPoolExecutor(max_workers=resolved) as pool:
        return _submit(pool, function, values, on_error)


def _sequential(
    function: Callable[[T], R],
    values: tuple[T, ...],
    on_error: str,
) -> tuple[R | dict[str, object], ...]:
    results: list[R | dict[str, object]] = []
    for index, task in enumerate(values):
        try:
            results.append(function(task))
        except Exception as error:  # noqa: BLE001 - decided by on_error
            if on_error == "raise":
                raise
            results.append(_failure(error, task, index))
    return tuple(results)


def _submit(
    executor: Executor,
    function: Callable[[T], R],
    values: tuple[T, ...],
    on_error: str,
) -> tuple[R | dict[str, object], ...]:
    futures = [executor.submit(function, task) for task in values]
    results: list[R | dict[str, object]] = []
    for index, (future, task) in enumerate(zip(futures, values, strict=True)):
        try:
            results.append(future.result())
        except Exception as error:  # noqa: BLE001 - decided by on_error
            if on_error == "raise":
                raise
            results.append(_failure(error, task, index))
    return tuple(results)


def _failure(error: BaseException, task: object, index: int) -> dict[str, object]:
    return {
        "error": f"{type(error).__name__}: {error}",
        "task": task,
        "index": index,
    }
