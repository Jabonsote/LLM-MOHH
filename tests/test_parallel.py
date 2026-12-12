"""Tests for order-preserving parallel execution of independent runs."""

import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from mohh.core import parallel
from mohh.core.parallel import available_workers, parallel_map, resolve_workers

_BLAS_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _square(value: int) -> int:
    return value * value


def test_parallel_map_preserves_input_order_in_processes():
    tasks = tuple(range(12))

    assert parallel_map(_square, tasks, workers=2) == tuple(task**2 for task in tasks)


def test_parallel_map_uses_the_single_process_path():
    assert parallel_map(_square, (1, 2, 3), workers=1) == (1, 4, 9)


def test_parallel_map_accepts_an_injected_executor():
    with ThreadPoolExecutor(max_workers=2) as executor:
        result = parallel_map(_square, (4, 5), executor=executor)
    assert result == (16, 25)


def test_parallel_map_returns_empty_for_no_tasks():
    assert parallel_map(_square, (), workers=2) == ()


def _fail_on_two(value: int) -> int:
    if value == 2:
        raise ValueError("boom")
    return value


def test_parallel_map_propagates_task_errors():
    with pytest.raises(ValueError, match="boom"):
        parallel_map(_fail_on_two, (1, 2, 3), workers=2)


def test_resolve_workers_normalizes_counts():
    assert resolve_workers(0) == available_workers()
    assert resolve_workers(1) == 1
    assert 1 <= resolve_workers(1000) <= available_workers()
    with pytest.raises(ValueError, match="workers"):
        resolve_workers(-1)


def test_resolve_workers_honors_environment_override(monkeypatch):
    monkeypatch.setenv("MOHH_WORKERS", "2")
    assert resolve_workers(0) == min(2, available_workers())


def test_record_error_mode_keeps_order_and_reports_failures():
    results = parallel_map(_fail_on_two, (1, 2, 3), workers=2, on_error="record")

    assert results[0] == 1
    assert results[1]["error"] == "ValueError: boom"
    assert results[1]["index"] == 1
    assert results[2] == 3


def test_parallel_map_rejects_unknown_error_policy():
    with pytest.raises(ValueError, match="on_error"):
        parallel_map(_square, (1,), on_error="ignore")


def _record_process_pools(monkeypatch) -> list[int | None]:
    sizes: list[int | None] = []

    class RecordingPool:
        def __init__(self, max_workers=None, **kwargs):
            sizes.append(max_workers)
            self._pool = ThreadPoolExecutor(max_workers=max_workers)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            self._pool.shutdown()
            return False

        def submit(self, function, *args, **kwargs):
            return self._pool.submit(function, *args, **kwargs)

    monkeypatch.setattr(parallel, "available_workers", lambda: 16)
    monkeypatch.setattr(parallel, "ProcessPoolExecutor", RecordingPool)
    return sizes


def test_process_pool_size_is_capped_at_the_task_count(monkeypatch):
    sizes = _record_process_pools(monkeypatch)

    assert parallel_map(_square, (1, 2), workers=8) == (1, 4)

    assert sizes == [2]


def test_single_task_does_not_create_a_pool(monkeypatch):
    sizes = _record_process_pools(monkeypatch)

    assert parallel_map(_square, (3,), workers=8) == (9,)

    assert sizes == []


def test_invalid_workers_still_raise_with_few_tasks():
    with pytest.raises(ValueError, match="workers"):
        parallel_map(_square, (1, 2), workers=-1)


def test_results_are_identical_for_one_and_many_workers():
    tasks = tuple(range(8))
    expected = tuple(task**2 for task in tasks)

    assert parallel_map(_square, tasks, workers=1) == expected
    assert parallel_map(_square, tasks, workers=2) == expected


def _clear_blas_variables(monkeypatch) -> None:
    for variable in _BLAS_VARIABLES:
        monkeypatch.delenv(variable, raising=False)


def test_blas_thread_defaults_are_set_when_unset(monkeypatch):
    _record_process_pools(monkeypatch)
    _clear_blas_variables(monkeypatch)

    parallel_map(_square, (1, 2), workers=2)

    assert {variable: os.environ[variable] for variable in _BLAS_VARIABLES} == {
        variable: "1" for variable in _BLAS_VARIABLES
    }


def test_blas_thread_defaults_keep_existing_values(monkeypatch):
    _record_process_pools(monkeypatch)
    for variable in _BLAS_VARIABLES:
        monkeypatch.setenv(variable, "4")

    parallel_map(_square, (1, 2), workers=2)

    assert {variable: os.environ[variable] for variable in _BLAS_VARIABLES} == {
        variable: "4" for variable in _BLAS_VARIABLES
    }


def test_blas_thread_defaults_skip_an_injected_executor(monkeypatch):
    _clear_blas_variables(monkeypatch)

    with ThreadPoolExecutor(max_workers=2) as executor:
        parallel_map(_square, (4, 5), executor=executor)

    assert not any(variable in os.environ for variable in _BLAS_VARIABLES)


class _Boom(RuntimeError):
    pass


def _raise_boom(value: int) -> int:
    raise _Boom(f"boom {value}")


def test_error_path_reraises_the_original_exception():
    with pytest.raises(_Boom, match="boom 1"):
        parallel_map(_raise_boom, (1, 2, 3), workers=2)


class _FakeFuture:
    def __init__(self, error: Exception | None = None) -> None:
        self._error = error
        self.cancel_calls = 0

    def result(self) -> str:
        if self._error is not None:
            raise self._error
        return "ok"

    def cancel(self) -> bool:
        self.cancel_calls += 1
        return True


def test_error_path_cancels_pending_futures_before_raising():
    futures = [_FakeFuture(ValueError("boom")), _FakeFuture(), _FakeFuture()]
    pending = iter(futures)

    class FakeExecutor:
        def submit(self, function, task):
            return next(pending)

    with pytest.raises(ValueError, match="boom"):
        parallel_map(_square, (1, 2, 3), executor=FakeExecutor())

    assert [future.cancel_calls for future in futures] == [1, 1, 1]
