"""Distributed GE evaluation equals the local path, on one machine.

Two workers are simulated as sequential worker loops over the same queue
directory (and, in one test, as two real processes), which is exactly what
separate SLURM nodes do: they only share the queue directory.
"""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mohh.cluster.experimental.distributed import (
    MoeaTask,
    QueueDir,
    assemble_result,
    build_tasks,
    collect_results,
    evaluate_population_distributed,
    result_from_payload,
    run_worker,
    task_from_payload,
    write_json,
)
from mohh.configuration.models import ComponentConfig
from mohh.configuration.moea_strategy import MoeaStrategyConfig
from mohh.evaluation import EvaluationContext
from mohh.experiments.moea_runner import build_configured_moea_runner
from mohh.grammar import map_genome, parse_bnf
from mohh.moea.composition import default_moea_registry
from mohh.problems.mqap import MQAP
from mohh.search.ge import Individual
from mohh.search.ge._evaluator_candidates import pending_results
from mohh.search.ge.random_block_runner import RandomBlockMoeaRunner

GRAMMAR = parse_bnf("<start> ::= <op>\n<op> ::= cx | ox")
MOEA = ComponentConfig("moead", {"partitions": 1, "neighbors": 2, "generations": 1})


def _population() -> tuple[Individual, ...]:
    return (
        Individual((0, 0), map_genome(GRAMMAR, (0, 0)), candidate_id="candidate-a"),
        Individual((1, 1), map_genome(GRAMMAR, (1, 1)), candidate_id="candidate-b"),
    )


def _instances() -> dict[str, MQAP]:
    return {
        "a": MQAP(
            np.array([[0, 1], [1, 0]]),
            np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
        ),
        "b": MQAP(
            np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]]),
            np.array(
                [
                    [[0, 1, 2], [1, 0, 1], [2, 1, 0]],
                    [[0, 2, 1], [2, 0, 2], [1, 2, 0]],
                ]
            ),
        ),
    }


def _context() -> EvaluationContext:
    return EvaluationContext("distributed", ("a", "b"), "moead", 7, "tiny")


def _local() -> list:
    runner = build_configured_moea_runner(MOEA)
    results, _ = pending_results(
        _population(), {}, _instances(), _context(), runner, None, workers=1
    )
    return results


def _assert_same_results(distributed, local) -> None:
    assert len(distributed) == len(local)
    for got, want in zip(distributed, local, strict=True):
        assert got.candidate_id == want.candidate_id
        assert got.context == want.context
        assert got.evaluations == want.evaluations
        assert list(got.fronts) == list(want.fronts)
        for instance, front in want.fronts.items():
            assert np.array_equal(got.fronts[instance], front)
            got_item = got.instance_results[instance]
            want_item = want.instance_results[instance]
            assert np.array_equal(got_item.solutions, want_item.solutions)
            assert got_item.strong_non_dominated == want_item.strong_non_dominated


def test_distributed_results_equal_local_sequential_results(tmp_path: Path) -> None:
    distributed = evaluate_population_distributed(
        _population(), _instances(), _context(), MOEA, tmp_path / "queue"
    )

    _assert_same_results(distributed, _local())


def test_random_moea_blocks_use_the_distributed_queue(tmp_path: Path) -> None:
    strategy = MoeaStrategyConfig.from_mapping(
        {
            "name": "random_moea_blocks_robust",
            "block_generations": 1,
            "cycle": [{"name": "moead"}, {"name": "nsga3"}],
        }
    )
    runner = RandomBlockMoeaRunner(
        strategy, registry=default_moea_registry(), experiment_seed=7
    )
    distributed = evaluate_population_distributed(
        _population()[:1],
        _instances(),
        _context(),
        MOEA,
        tmp_path / "queue",
        runner=runner,
    )
    assert len(distributed) == 1
    assert set(distributed[0].fronts) == set(_instances())


def test_two_workers_share_one_queue_and_preserve_order(tmp_path: Path) -> None:
    queue = QueueDir(tmp_path / "queue")
    tasks = build_tasks(_population(), _instances(), _context(), MOEA)
    queue.create({"instances": _meta_instances()}, tasks)

    # Two sequential worker passes over the same directory simulate two nodes.
    first = run_worker(queue.root)
    second = run_worker(queue.root)

    assert first + second == len(tasks)
    assert first == len(tasks) and second == 0
    _assert_same_results(
        collect_results(queue.root, _population(), _context()), _local()
    )


def test_two_real_worker_processes_do_not_duplicate_results(tmp_path: Path) -> None:
    queue = QueueDir(tmp_path / "queue")
    tasks = build_tasks(_population(), _instances(), _context(), MOEA)
    queue.create({"instances": _meta_instances()}, tasks)
    command = [sys.executable, "-c", _WORKER_SNIPPET, str(queue.root)]
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[2] / "src")}
    processes = [
        subprocess.Popen(  # noqa: S603 - fixed interpreter and arguments
            command, env=environment, stderr=subprocess.PIPE, text=True
        )
        for _ in range(2)
    ]
    for process in processes:
        _, errors = process.communicate(timeout=300)
        assert process.returncode == 0, errors

    results = collect_results(queue.root, _population(), _context())
    assert len(queue.done_ids()) == len(tasks)
    _assert_same_results(results, _local())


_WORKER_SNIPPET = """
import sys
from mohh.cluster.experimental.distributed import run_worker

run_worker(sys.argv[1])
"""


def _meta_instances() -> dict:
    from mohh.cluster.experimental.distributed import describe_instance

    return {key: describe_instance(value) for key, value in _instances().items()}


def test_stale_claim_is_reclaimed_after_a_worker_crash(tmp_path: Path) -> None:
    queue = QueueDir(tmp_path / "queue")
    tasks = build_tasks(_population(), _instances(), _context(), MOEA)
    queue.create({"instances": _meta_instances()}, tasks)

    claimed = queue.claim_next(stale_after=3600)
    assert claimed is not None
    assert queue.claim_next(stale_after=3600) != claimed

    claim = queue.claims / claimed.task_id
    stale = claim.stat().st_mtime - 7200
    os.utime(claim, (stale, stale))
    reclaimed = queue.claim_next(stale_after=3600)

    assert reclaimed is not None
    assert reclaimed.task_id != claimed.task_id
    # ``reclaimed`` represents a worker that crashed after claiming the task;
    # make the second worker's stale-claim policy explicit in the test.
    assert run_worker(queue.root, stale_after=0) == len(tasks)
    assert len(queue.done_ids()) == len(tasks)


def test_queue_cursor_advances_after_each_claim(tmp_path: Path) -> None:
    queue = QueueDir(tmp_path / "queue")
    tasks = build_tasks(_population(), _instances(), _context(), MOEA)
    queue.create({"instances": _meta_instances()}, tasks)

    first = queue.claim_next(stale_after=3600)
    second = queue.claim_next(stale_after=3600)

    assert first is not None and second is not None
    assert second.task_id != first.task_id


def test_result_from_payload_rejects_a_mismatched_task(tmp_path: Path) -> None:
    queue = QueueDir(tmp_path / "queue")
    tasks = build_tasks(_population(), _instances(), _context(), MOEA)
    queue.create({"instances": _meta_instances()}, tasks)
    run_worker(queue.root)
    first, second = tasks[0], tasks[1]
    with pytest.raises(ValueError, match="identity"):
        result_from_payload(second, queue.read_done(first.task_id))


def test_duplicate_result_is_ignored_by_a_late_completion(tmp_path: Path) -> None:
    queue = QueueDir(tmp_path / "queue")
    tasks = build_tasks(_population(), _instances(), _context(), MOEA)
    queue.create({"instances": _meta_instances()}, tasks)
    task = tasks[0]
    payload = {
        "schema": "mohh-distributed-task-1",
        "task_id": task.task_id,
        "candidate_id": task.candidate_id,
        "instance_id": task.instance_id,
        "result": {},
    }
    queue.complete(task.task_id, payload)

    assert queue.claim_next(stale_after=3600) != task
    assert task.task_id in queue.done_ids()
    with pytest.raises((KeyError, ValueError)):
        result_from_payload(task, queue.read_done(task.task_id))


def test_task_documents_round_trip_without_parent_objects(tmp_path: Path) -> None:
    task = build_tasks(_population(), _instances(), _context(), MOEA)[0]
    payload = json.loads(json.dumps(task.payload()))

    assert task_from_payload(payload) == task
    # Workers reconstruct the domain object through the schema-aware adapter;
    # the wire document intentionally is not the dataclass constructor shape.
    assert task_from_payload(payload).payload() == payload


def test_queue_rejects_reinitialization(tmp_path: Path) -> None:
    queue = QueueDir(tmp_path / "queue")
    queue.create({"instances": {}}, ())

    with pytest.raises(FileExistsError):
        queue.create({"instances": {}}, ())


def test_coordinator_fails_fast_on_a_worker_error(tmp_path: Path) -> None:
    from mohh.cluster.experimental.distributed import run_coordinator

    queue = QueueDir(tmp_path / "queue")
    tasks = build_tasks(_population(), _instances(), _context(), MOEA)
    queue.create({"instances": _meta_instances()}, tasks)
    write_json(queue.failed / "broken.json", {"task_id": "broken", "error": "boom"})

    with pytest.raises(RuntimeError, match="boom"):
        run_coordinator(queue.root, expected=len(tasks), timeout=5)


def test_worker_records_a_failure_and_stops(tmp_path: Path) -> None:
    queue = QueueDir(tmp_path / "queue")
    queue.create({"instances": {"a": {"name": "unknown", "parameters": {}}}}, ())
    task_id = "000000-broken"
    broken = MoeaTask(task_id, "c", "a", ("cx",), 1, "moead", {"partitions": 1})
    write_json(queue.pending / f"{task_id}.json", broken.payload())

    with pytest.raises(ValueError, match="unknown problem"):
        run_worker(queue.root, stale_after=1)
    assert queue.failure()["task_id"] == task_id


def test_assemble_result_rejects_a_failed_instance() -> None:
    context = _context()
    results = _local()
    failed = replace(
        _instance_result(results[0]),
        seed=context.seed_for_instance("a"),
        status="failed",
    )
    parts = [("a", failed), ("b", _instance_result(results[0]))]

    with pytest.raises(RuntimeError, match="status"):
        assemble_result("candidate-a", parts, context)


def _instance_result(result):
    from mohh.cluster.experimental.distributed import result_from_payload

    task = build_tasks(_population(), _instances(), _context(), MOEA)[0]
    queue_payload = task.result_payload(_local_moea_result(task))
    return result_from_payload(task, json.loads(json.dumps(queue_payload)))


def _local_moea_result(task):
    from mohh.cluster.experimental.distributed.backend import execute_task

    return execute_task(task, _instances())
