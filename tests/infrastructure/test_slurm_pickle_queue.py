"""Concurrency contract for the SLURM shared-filesystem evaluation queue."""

import pickle
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import sleep

import pytest

from mohh.cluster.experimental.distributed.pickle_queue import (
    WorkerFailure,
    consume,
    create,
    wait,
)


def test_pickle_queue_claims_each_task_once(tmp_path):
    """Several workers finish every task without duplicate claims."""
    queue = tmp_path / "queue"
    tasks = list(range(20))
    create(queue, tasks)
    executions: list[int] = []
    lock = Lock()

    def handler(value: int) -> int:
        # Keep claims overlapping so this exercises the mkdir-based race.
        sleep(0.001)
        with lock:
            executions.append(value)
        return value * value

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: consume(queue, handler), range(4)))

    results = wait(queue, len(tasks), timeout=2.0)
    assert sorted(results) == [value * value for value in tasks]
    assert sorted(executions) == tasks


def test_pickle_queue_aborts_remaining_tasks_after_first_failure(tmp_path):
    """One invalid generated operator stops the proposal queue immediately."""
    queue = tmp_path / "queue"
    create(queue, ["bad", "good"])

    def handler(value: str) -> str:
        if value == "bad":
            raise RuntimeError("invalid generated operator")
        return value.upper()

    consume(queue, handler)

    assert sorted(path.name for path in (queue / "failed").glob("*.pkl")) == [
        "000000.pkl"
    ]
    assert not list((queue / "done").glob("*.pkl"))
    assert (queue / "ABORT").exists()


def test_pickle_queue_keeps_first_worker_error_for_diagnosis(tmp_path):
    queue = tmp_path / "queue"
    create(queue, ["bad", "good"])

    def handler(value: str) -> str:
        if value == "bad":
            raise OSError("shared filesystem unavailable")
        return value

    consume(queue, handler)

    with pytest.raises(WorkerFailure) as captured:
        wait(queue, 2, timeout=0.1)

    assert captured.value.cause_type == "OSError"
    assert captured.value.task_index == 0
    failure = pickle.loads((queue / "failed" / "000000.pkl").read_bytes())
    assert failure["error_type"] == "OSError"
    assert failure["message"] == "shared filesystem unavailable"
    assert isinstance(failure["worker_host"], str)
    assert isinstance(failure["worker_pid"], int)
    assert not (queue / "failed" / "000001.pkl").exists()
    assert not (queue / "pending" / "000001.pkl").exists()


def test_idle_timeout_stops_abandoned_queue(tmp_path):
    queue = tmp_path / "queue"
    create(queue, [1])
    with pytest.raises(TimeoutError):
        wait(queue, 1, idle_timeout=0)
    assert consume(queue, lambda item: item) == 0
