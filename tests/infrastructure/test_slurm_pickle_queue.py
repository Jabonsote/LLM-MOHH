"""Concurrency contract for the SLURM shared-filesystem evaluation queue."""

import pickle
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import sleep

from mohh.cluster.experimental.distributed.pickle_queue import consume, create, wait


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


def test_pickle_queue_isolates_a_failed_task_and_finishes_the_queue(tmp_path):
    """One invalid generated operator must not terminate other workers."""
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
    done = sorted((path.read_bytes() for path in (queue / "done").glob("*.pkl")))
    assert [pickle.loads(value) for value in done] == ["GOOD"]
