"""Order-preserving parallel execution of independent scientific runs.

Every run is independent and fully determined by its task (seed, instance,
configuration), so executing tasks concurrently cannot change the results:
tasks are submitted in order and their outcomes are returned in the same
order as the input.

Worker count resolution (explicit value, ``MOHH_WORKERS``, SLURM allocation,
CPU affinity) and the BLAS thread defaulting live in
:mod:`mohh.core._worker_pool`.

References:
- Slurm workload manager, ``sbatch --cpus-per-task`` semantics
  (https://slurm.schedmd.com/sbatch.html).
- Is there a map? Python's ``concurrent.futures.Executor.map`` preserves
  input order (https://docs.python.org/3/library/concurrent.futures.html).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import (
    ALL_COMPLETED,
    FIRST_EXCEPTION,
    Executor,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from typing import Literal, TypeVar, overload

from mohh.core._worker_pool import (  # noqa: F401
    available_workers,
    limit_blas_threads,
    resolve_workers,
)

T = TypeVar("T")
R = TypeVar("R")

DEFAULT_WORKERS = 0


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
    resolved = min(resolve_workers(workers), len(values))
    if executor is not None:
        return _submit(executor, function, values, on_error)
    if resolved == 1:
        return _sequential(function, values, on_error)
    limit_blas_threads()
    with _pool(resolved, threads) as pool:
        return _submit(pool, function, values, on_error)


def _pool(resolved: int, threads: bool) -> ProcessPoolExecutor | ThreadPoolExecutor:
    """Executor for *resolved* workers, threads or processes."""
    if threads:
        return ThreadPoolExecutor(max_workers=resolved)
    return ProcessPoolExecutor(max_workers=resolved)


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
    try:
        done, _ = wait(
            futures,
            return_when=FIRST_EXCEPTION if on_error == "raise" else ALL_COMPLETED,
        )
    except AttributeError:
        # Small executor doubles need only implement submit/result/cancel.
        done = ()
        if on_error == "raise":
            for future in futures:
                try:
                    future.result()
                except Exception:
                    for pending in futures:
                        pending.cancel()
                    raise
        for future in futures:
            if future in done and future.exception() is not None:
                for pending in futures:
                    pending.cancel()
                raise future.exception()
    results: list[R | dict[str, object]] = []
    for index, (future, task) in enumerate(zip(futures, values, strict=True)):
        try:
            results.append(future.result())
        except Exception as error:  # noqa: BLE001 - decided by on_error
            if on_error == "raise":
                for pending in futures:
                    pending.cancel()
                raise
            results.append(_failure(error, task, index))
    return tuple(results)


def _failure(error: BaseException, task: object, index: int) -> dict[str, object]:
    return {
        "error": f"{type(error).__name__}: {error}",
        "task": task,
        "index": index,
    }


__all__ = ["available_workers", "parallel_map", "resolve_workers"]
