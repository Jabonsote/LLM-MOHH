"""Tests for order-preserving parallel execution of independent runs."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from mohh.core.parallel import available_workers, parallel_map, resolve_workers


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
