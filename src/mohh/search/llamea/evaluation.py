"""Adapt LLaMEA candidates to shared historical cohort evaluation."""

import multiprocessing
import os
import pickle
import time
import uuid
from collections.abc import Mapping
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic

import numpy as np
from numpy.typing import NDArray

from mohh.core.parallel import parallel_map, resolve_workers
from mohh.evaluation import (
    CandidateInstanceResult,
    EvaluationContext,
    EvaluationResult,
    EvaluationSubject,
    HistoricalRankingLedger,
    InitialPopulationSnapshot,
)
from mohh.evaluation.permutation import MoeaRunner
from mohh.evaluation.ranking_indicator import ranking_indicator as _ranking_indicator
from mohh.moea.contracts import MoeaResult
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem
from mohh.ranking import RankingSnapshot
from mohh.search.llamea._evaluation_caches import CohortCaches, snapshot_cohort_state
from mohh.search.llamea._evaluation_checkpoint import (
    restore_validated_state,
    validate_cohort_population_plan,
    validate_search_checkpoint_state,
)
from mohh.search.llamea._evaluation_cohort_validation import validated_candidate_ids
from mohh.search.llamea._evaluation_publish import publish_cohort
from mohh.search.llamea._evaluation_runner import evaluate_subject
from mohh.search.llamea._evaluation_types import Candidate, OperatorParser
from mohh.search.llamea.errors import (
    LLaMEAEvaluationError,
    classify_operator_failure,
)
from mohh.search.llamea.evaluation_cache import (
    EvaluationCacheConfig,
    PersistentEvaluationCache,
)
from mohh.search.llamea.evaluation_progress import (
    record_progress_event,
    record_progress_events,
)

__all__ = ["PermutationCohortEvaluator", "permutation_cohort_evaluator"]


@dataclass(frozen=True)
class _RunnerSpec:
    """Picklable recipe that rebuilds the configured MOEA runner in a worker."""

    name: str
    parameters: dict[str, object]
    registry: MoeaRegistry

    def __call__(
        self, operator: PairOperator, problem: Problem, seed: int
    ) -> MoeaResult:
        """Run one MOEA exactly as the configured runner does in this process."""
        from mohh.configuration.models import ComponentConfig
        from mohh.experiments.moea_execution import execute_moea

        return execute_moea(
            ComponentConfig(self.name, self.parameters),
            self.registry,
            None,
            operator,
            problem,
            seed,
        )


@dataclass(frozen=True)
class _WorkerSpec:
    """Evaluation inputs a worker process needs to run one cohort subject."""

    parse: OperatorParser[Any]
    instances: Mapping[str, Problem]
    context: EvaluationContext
    runner: _RunnerSpec
    progress_path: str | None


@dataclass(frozen=True)
class _ResultPayload:
    """Picklable transport for one evaluation result across process boundaries.

    ``EvaluationResult`` freezes its mappings as ``MappingProxyType`` values,
    which cannot be pickled, so workers return the underlying data and the
    parent rebuilds the validated result.
    """

    candidate_id: str
    context: EvaluationContext
    fronts: dict[str, NDArray[np.float64]]
    evaluations: int
    instance_results: dict[str, CandidateInstanceResult] | None
    initial_populations: dict[str, InitialPopulationSnapshot] | None

    @classmethod
    def capture(cls, result: EvaluationResult) -> "_ResultPayload":
        """Copy one result into plain, picklable containers."""
        return cls(
            result.candidate_id,
            result.context,
            dict(result.fronts),
            result.evaluations,
            None if result.instance_results is None else dict(result.instance_results),
            None
            if result.initial_populations is None
            else dict(result.initial_populations),
        )

    def restore(self) -> EvaluationResult:
        """Rebuild the validated result inside the parent process."""
        return EvaluationResult(
            self.candidate_id,
            self.context,
            self.fronts,
            self.evaluations,
            instance_results=self.instance_results,
            initial_populations=self.initial_populations,
        )


_WORKER_STATE: _WorkerSpec | None = None


def _initialize_worker(spec: _WorkerSpec | None) -> None:
    """Install or clear the recipe forked workers inherit from this process."""
    global _WORKER_STATE
    _WORKER_STATE = spec


def _evaluate_with(
    spec: _WorkerSpec, subject: EvaluationSubject[Any]
) -> _ResultPayload:
    return _ResultPayload.capture(
        evaluate_subject(
            subject,
            spec.parse,
            spec.instances,
            spec.context,
            spec.runner,
            progress_path=spec.progress_path,
        )
    )


def _evaluate_task(
    task: tuple[EvaluationSubject[Any], _WorkerSpec],
) -> _ResultPayload:
    """Evaluate one subject from a fully pickled task."""
    subject, spec = task
    return _evaluate_with(spec, subject)


def _evaluate_inherited(subject: EvaluationSubject[Any]) -> _ResultPayload:
    """Evaluate one subject with the recipe inherited through ``fork``."""
    spec = _WORKER_STATE
    if spec is None:
        raise RuntimeError("worker evaluation state was not initialized")
    return _evaluate_with(spec, subject)


def _evaluate_instance_with(
    spec: _WorkerSpec,
    subject: EvaluationSubject[Any],
    instance_id: str,
) -> tuple[str, str, MoeaResult]:
    """Run one candidate on one instance for local instance-level sharding."""
    operator = spec.parse(subject.candidate)
    result = spec.runner(
        operator,
        spec.instances[instance_id],
        spec.context.seed_for_instance(instance_id),
    )
    return subject.candidate_id, instance_id, result


def _evaluate_instance_task(
    task: tuple[EvaluationSubject[Any], str, _WorkerSpec],
) -> tuple[str, str, MoeaResult]:
    subject, instance_id, spec = task
    return _evaluate_instance_with(spec, subject, instance_id)


def _evaluate_instance_inherited(
    task: tuple[EvaluationSubject[Any], str],
) -> tuple[str, str, MoeaResult]:
    spec = _WORKER_STATE
    if spec is None:
        raise RuntimeError("worker evaluation state was not initialized")
    subject, instance_id = task
    return _evaluate_instance_with(spec, subject, instance_id)


def _runner_spec(run_moea: MoeaRunner) -> _RunnerSpec | None:
    """Rebuild recipe of the standard configured runner, else ``None``.

    Runners with a bound population plan or a custom sampling strategy cannot
    be reconstructed faithfully, so callers keep the thread path for them.
    """
    config = getattr(run_moea, "_config", None)
    registry = getattr(run_moea, "_registry", None)
    if config is None or registry is None:
        return None
    if getattr(run_moea, "_population_plan", None) is not None:
        return None
    if getattr(run_moea, "_sampling", None) is not None:
        return None
    return _RunnerSpec(config.name, dict(config.parameters or {}), registry)


def _is_picklable(value: object) -> bool:
    """Report whether a value can cross a process boundary."""
    try:
        pickle.dumps(value)
    except Exception:  # noqa: BLE001 - any failure keeps the thread path
        return False
    return True


def _workers_inherit_state() -> bool:
    """Whether new workers inherit this process's memory (``fork`` start)."""
    try:
        return multiprocessing.get_start_method() == "fork"
    except ValueError:
        return False


class PermutationCohortEvaluator(Generic[Candidate]):
    """Evaluate pending operators and rank each supplied active cohort."""

    def __init__(
        self,
        parse: OperatorParser[Candidate],
        instances: Mapping[str, Problem],
        context: EvaluationContext,
        run_moea: MoeaRunner,
        workers: int = 0,
        evaluation_cache: EvaluationCacheConfig | None = None,
        progress_path: str | Path | None = None,
    ) -> None:
        if not instances or set(instances) != set(context.instance_ids):
            raise ValueError("instances must match the evaluation context")
        if type(workers) is not int or workers < 0:
            raise ValueError("workers must be a non-negative integer")
        self._parse = parse
        self._instances = dict(instances)
        self._context = context
        self._run_moea = run_moea
        self._workers = workers
        from mohh.search.llamea.evaluation_progress import ProgressProjection

        self._projection = ProgressProjection()
        self._progress_path = None if progress_path is None else str(progress_path)
        self._population_plan = getattr(run_moea, "population_plan", None)
        validate_cohort_population_plan(self._population_plan, run_moea, context)
        self._ledger = HistoricalRankingLedger(context, _ranking_indicator(run_moea))
        self._caches = CohortCaches()
        self._persistent_cache = PersistentEvaluationCache(
            evaluation_cache or EvaluationCacheConfig(enabled=False),
            context,
            self._instances,
            run_moea,
        )
        self._ranking_snapshot: RankingSnapshot | None = None
        self._worker_spec: _WorkerSpec | None = None
        self._worker_spec_checked = False
        self._executor: Executor | None = None
        self._executor_spec: _WorkerSpec | None = None
        self._distributed_partial: dict[tuple[str, str], MoeaResult] = {}

    def __call__(
        self, cohort: tuple[EvaluationSubject[Candidate], ...]
    ) -> tuple[float, ...]:
        candidate_ids = validated_candidate_ids(cohort)
        self._caches.validate_fingerprints(cohort)
        pending = tuple(
            subject
            for subject in cohort
            if not self._ledger.contains(subject.candidate_id)
        )
        snapshot = publish_cohort(
            self._ledger,
            cohort,
            self._evaluate_pending(pending),
            candidate_ids,
            self._context,
            self._population_plan,
            self._caches,
        )
        self._ranking_snapshot = snapshot
        return tuple(snapshot.fitness[candidate_id] for candidate_id in candidate_ids)

    def _evaluate_pending(
        self, pending: tuple[EvaluationSubject[Candidate], ...]
    ) -> tuple[EvaluationResult, ...]:
        """Evaluate pending subjects in processes when possible, else threads.

        Process workers keep the same subjects, order, and per-instance seeds,
        so only the execution medium changes.
        """
        cached, pending_uncached = self._split_cached(pending)
        evaluated = self._evaluate_uncached(pending_uncached)
        self._cache_results(pending_uncached, evaluated)
        by_id = {**cached, **{result.candidate_id: result for result in evaluated}}
        return tuple(by_id[subject.candidate_id] for subject in pending)

    def _split_cached(
        self, pending: tuple[EvaluationSubject[Candidate], ...]
    ) -> tuple[dict[str, EvaluationResult], tuple[EvaluationSubject[Candidate], ...]]:
        cached: dict[str, EvaluationResult] = {}
        uncached: list[EvaluationSubject[Candidate]] = []
        for subject in pending:
            result = self._persistent_cache.get(
                subject.candidate_fingerprint, subject.candidate_id
            )
            if result is None or result.context != self._context:
                uncached.append(subject)
            else:
                cached[subject.candidate_id] = result
                record_progress_events(
                    self._progress_path,
                    (
                        {
                            "candidate_id": subject.candidate_id,
                            "instance_id": instance_id,
                            "status": "cache_hit",
                            "cache_hit": True,
                        }
                        for instance_id in self._context.instance_ids
                    ),
                )
        return cached, tuple(uncached)

    def _evaluate_uncached(
        self, pending: tuple[EvaluationSubject[Candidate], ...]
    ) -> tuple[EvaluationResult, ...]:
        evaluated: tuple[EvaluationResult, ...] = ()
        if os.environ.get("MOHH_SLURM_QUEUE_ROOT") and pending:
            distributed = self._distributed_map(pending)
            if distributed is not None:
                evaluated = distributed
        if not evaluated and pending:
            instance_sharded = self._local_instance_map(pending)
            if instance_sharded is not None:
                evaluated = instance_sharded
        if (
            not evaluated
            and pending
            and len(pending) > 1
            and resolve_workers(self._workers) > 1
            and _is_picklable(pending)
        ):
            spec = self._worker_spec_inputs()
            if spec is not None:
                payloads = self._process_map(pending, spec)
                if payloads is not None:
                    evaluated = tuple(payload.restore() for payload in payloads)
        if not evaluated and pending:
            evaluated = tuple(
                parallel_map(
                    self._evaluate,
                    pending,
                    workers=self._workers,
                    threads=True,
                )
            )
        return evaluated

    def _cache_results(
        self,
        pending: tuple[EvaluationSubject[Candidate], ...],
        evaluated: tuple[EvaluationResult, ...],
    ) -> None:
        fingerprints = {
            subject.candidate_id: subject.candidate_fingerprint
            for subject in pending
        }
        for result in evaluated:
            self._persistent_cache.put(fingerprints[result.candidate_id], result)

    def _local_instance_map(
        self,
        pending: tuple[EvaluationSubject[Candidate], ...],
    ) -> tuple[EvaluationResult, ...] | None:
        """Shard local LLaMEA evaluation by candidate and instance.

        GE already schedules one task per candidate/instance pair. Applying
        the same layout here is especially useful for a local `(1+1)` MOEA:
        one generated operator can use all available CPU workers across its
        training instances. The assembled candidate is cached only after all
        its instances finish, so ranking and prior reuse remain unchanged.
        """
        spec = self._worker_spec_inputs()
        if (
            spec is None
            or resolve_workers(self._workers) <= 1
            or not _is_picklable(pending)
            or (not _workers_inherit_state() and not _is_picklable(spec))
        ):
            return None
        tasks = tuple(
            (subject, instance_id)
            for subject in pending
            for instance_id in self._context.instance_ids
        )
        record_progress_events(
            self._progress_path,
            (
                {
                    "candidate_id": subject.candidate_id,
                    "instance_id": instance_id,
                    "status": "started",
                }
                for subject in pending
                for instance_id in self._context.instance_ids
            ),
        )
        try:
            executor = self._process_executor(spec)
            if _workers_inherit_state():
                outcomes = parallel_map(
                    _evaluate_instance_inherited,
                    tasks,
                    executor=executor,
                    threads=False,
                )
            else:
                task_values: tuple[
                    tuple[EvaluationSubject[Candidate], str, _WorkerSpec], ...
                ] = tuple(
                    (subject, instance_id, spec) for subject, instance_id in tasks
                )
                outcomes = parallel_map(
                    _evaluate_instance_task,
                    task_values,
                    executor=executor,
                    threads=False,
                )
        except Exception as error:
            self._discard_executor()
            record_progress_events(
                self._progress_path,
                (
                    {
                        "candidate_id": subject.candidate_id,
                        "instance_id": instance_id,
                        "status": "failed",
                        "error": type(error).__name__,
                    }
                    for subject in pending
                    for instance_id in self._context.instance_ids
                ),
            )
            raise
        grouped: dict[str, list[tuple[str, MoeaResult]]] = {
            subject.candidate_id: [] for subject in pending
        }
        record_progress_events(
            self._progress_path,
            (
                {
                    "candidate_id": candidate_id,
                    "instance_id": instance_id,
                    "status": "completed",
                    "objective_evaluations": result.evaluations,
                }
                for candidate_id, instance_id, result in outcomes
            ),
        )
        for candidate_id, instance_id, result in outcomes:
            grouped[candidate_id].append((instance_id, result))
        return tuple(
            _assemble_instance_results(
                subject.candidate_id,
                grouped[subject.candidate_id],
                self._context,
            )
            for subject in pending
        )

    def _distributed_map(  # noqa: C901
        self, pending: tuple[EvaluationSubject[Candidate], ...]
    ) -> tuple[EvaluationResult, ...] | None:
        """Shard one LLaMEA cohort by instance, keeping one search owner."""
        from mohh.cluster.experimental.distributed.llm_tasks import problem_payload
        from mohh.cluster.experimental.distributed.pickle_queue import (
            cleanup_completed,
            create,
            wait,
        )
        from mohh.infrastructure.permutation_source_artifact import (
            PermutationSourceArtifact,
        )
        from mohh.infrastructure.sandbox import SandboxPolicy

        spec = _runner_spec(self._run_moea)
        if spec is None or not all(
            isinstance(item.candidate, PermutationSourceArtifact) for item in pending
        ):
            return None
        if not _is_picklable(spec.registry):
            return None
        policy = SandboxPolicy()
        for cell in getattr(self._parse, "__closure__", None) or ():
            value = cell.cell_contents
            if isinstance(value, SandboxPolicy):
                policy = value
                break
            configured_policy = getattr(value, "sandbox", None)
            if isinstance(configured_policy, SandboxPolicy):
                policy = configured_policy
                break
        tasks: list[dict[str, Any]] = []
        for subject in pending:
            candidate = subject.candidate
            if not isinstance(candidate, PermutationSourceArtifact):
                raise TypeError("candidate must be a source artifact")
            artifact = candidate.to_payload()
            for instance_id in self._context.instance_ids:
                if (subject.candidate_id, instance_id) in self._distributed_partial:
                    continue
                tasks.append(
                    {
                        "candidate_id": subject.candidate_id,
                        "artifact": artifact,
                        "instance_id": instance_id,
                        "problem": problem_payload(self._instances[instance_id]),
                        "seed": self._context.seed_for_instance(instance_id),
                        "moea_name": spec.name,
                        "moea_parameters": spec.parameters,
                        "moea_registry": spec.registry,
                        "sandbox_policy": policy,
                        "progress_path": self._progress_path,
                    }
                )
        if not tasks:
            return self._assemble_distributed(pending)
        queue = Path(os.environ["MOHH_SLURM_QUEUE_ROOT"]) / f"llm-{uuid.uuid4().hex}"
        queue_started = time.perf_counter()
        create(queue, tasks)
        try:
            outcomes: list[tuple[str, str, MoeaResult]] = wait(
                queue, len(tasks), idle_timeout=max(180.0, 2 * policy.max_seconds)
            )
            worker_count = os.environ.get("MOHH_WORKERS", "")
            expected_consumers = int(worker_count) if worker_count.isdecimal() else None
            cleanup_completed(queue, expected_consumers=expected_consumers)
        except Exception as error:  # noqa: BLE001 - preserve retry semantics
            done = {path.name for path in (queue / "done").glob("*.pkl")}
            self._remember_distributed_done(queue)
            cause_type = getattr(error, "cause_type", type(error).__name__)
            if cause_type == "ValueError":
                cause_type = classify_operator_failure(error)
            failed_task = getattr(error, "task_index", None)
            record_progress_events(
                self._progress_path,
                (
                    {
                        "candidate_id": task["candidate_id"],
                        "instance_id": task["instance_id"],
                        "status": "failed",
                        "error": (
                            cause_type
                            if failed_task is None or index == failed_task
                            else "CircuitBreaker:" + cause_type
                        ),
                        "error_detail": (
                            str(error)[:500]
                            if failed_task is None or index == failed_task
                            else (
                                f"aborted after worker task {failed_task} failed: "
                                f"{cause_type}"
                            )
                        ),
                        "elapsed_seconds": time.perf_counter() - queue_started,
                        "elapsed_scope": "queue_batch",
                        "evaluator_id": task["moea_name"],
                        "seed": task["seed"],
                        "worker_task_index": index,
                        "failure_origin_task_index": failed_task,
                        "failure_worker_host": getattr(error, "worker_host", None),
                        "failure_worker_pid": getattr(error, "worker_pid", None),
                    }
                    for index, task in enumerate(tasks)
                    if f"{index:06d}.pkl" not in done
                ),
            )
            raise LLaMEAEvaluationError(
                tuple(item.candidate_id for item in pending),
                cause_type,
                retryable=cause_type
                in {
                    "OSError",
                    "TimeoutError",
                    "ConnectionError",
                    "BrokenPipeError",
                    "ConnectionResetError",
                    "ConnectionRefusedError",
                },
            ) from error
        self._remember_distributed_outcomes(outcomes)
        return self._assemble_distributed(pending)

    def _remember_distributed_done(self, queue: Path) -> None:
        for path in (queue / "done").glob("*.pkl"):
            try:
                payload = pickle.loads(path.read_bytes())
            except (OSError, pickle.PickleError, EOFError):
                continue
            if (
                isinstance(payload, tuple)
                and len(payload) == 3
                and isinstance(payload[0], str)
                and isinstance(payload[1], str)
                and isinstance(payload[2], MoeaResult)
            ):
                self._distributed_partial[(payload[0], payload[1])] = payload[2]

    def _remember_distributed_outcomes(
        self, outcomes: list[tuple[str, str, MoeaResult]]
    ) -> None:
        for candidate_id, instance_id, result in outcomes:
            self._distributed_partial[(candidate_id, instance_id)] = result

    def _assemble_distributed(
        self, pending: tuple[EvaluationSubject[Candidate], ...]
    ) -> tuple[EvaluationResult, ...]:
        grouped: dict[str, list[tuple[str, MoeaResult]]] = {
            item.candidate_id: [] for item in pending
        }
        for item in pending:
            for instance_id in self._context.instance_ids:
                result = self._distributed_partial.get((item.candidate_id, instance_id))
                if result is None:
                    raise RuntimeError(
                        "distributed evaluation missing "
                        f"{item.candidate_id}/{instance_id}"
                    )
                grouped[item.candidate_id].append((instance_id, result))
        assembled = tuple(
            _assemble_instance_results(
                item.candidate_id, grouped[item.candidate_id], self._context
            )
            for item in pending
        )
        for item in pending:
            for instance_id in self._context.instance_ids:
                self._distributed_partial.pop((item.candidate_id, instance_id), None)
        return assembled

    def _process_map(
        self,
        pending: tuple[EvaluationSubject[Candidate], ...],
        spec: _WorkerSpec,
    ) -> tuple[_ResultPayload, ...] | None:
        """Run pending subjects in worker processes, or ``None`` if unavailable."""
        executor = self._process_executor(spec)
        if executor is None:
            return None
        try:
            if _workers_inherit_state():
                return parallel_map(_evaluate_inherited, pending, executor=executor)
            task_values = tuple((subject, spec) for subject in pending)
            return parallel_map(_evaluate_task, task_values, executor=executor)
        except Exception:
            self._discard_executor()
            raise

    def _process_executor(self, spec: _WorkerSpec) -> Executor | None:
        """Reuse one process pool for all cohorts in this search."""
        workers = resolve_workers(self._workers)
        if workers <= 1 or (not _workers_inherit_state() and not _is_picklable(spec)):
            return None
        if self._executor is not None and self._executor_spec == spec:
            return self._executor
        self.close()
        self._executor = ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_worker,
            initargs=(spec if _workers_inherit_state() else None,),
        )
        self._executor_spec = spec
        return self._executor

    def close(self) -> None:
        """Close the search-owned worker pool without changing evaluator state."""
        executor, self._executor = self._executor, None
        self._executor_spec = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)

    def _discard_executor(self) -> None:
        """Drop a broken pool before the next cohort reuses it."""
        executor, self._executor = self._executor, None
        self._executor_spec = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def _worker_spec_inputs(self) -> _WorkerSpec | None:
        """Worker inputs when the runner can be rebuilt from its configuration."""
        if not self._worker_spec_checked:
            self._worker_spec_checked = True
            runner = _runner_spec(self._run_moea)
            if runner is not None:
                self._worker_spec = _WorkerSpec(
                    self._parse,
                    self._instances,
                    self._context,
                    runner,
                    self._progress_path,
                )
        return self._worker_spec

    def _evaluate(self, subject: EvaluationSubject[Candidate]) -> EvaluationResult:
        return evaluate_subject(
            subject,
            self._parse,
            self._instances,
            self._context,
            self._run_moea,
            progress_path=self._progress_path,
        )

    @property
    def progress_path(self) -> Path | None:
        """Append-only operator/instance progress log used by this evaluator."""
        return None if self._progress_path is None else Path(self._progress_path)

    @property
    def progress_totals(self) -> Mapping[str, int]:
        """Return the coordinator's current low-cost progress counters."""
        return dict(self._projection.totals)

    def operator_progress(self, candidate_id: str) -> str:
        """Return current progress from the in-memory projection."""
        done, total = self._projection.operator_progress(candidate_id)
        remaining = max(total - done, 0)
        percent = 100.0 * done / total if total else 0.0
        return f"{done}/{total} ({percent:.1f}%) remaining={remaining}"

    def refresh_progress_snapshot(self, *, final: bool = False) -> Path | None:
        """Materialize the current matrix without changing ranking state."""
        if self._progress_path is None:
            return None
        path = Path(self._progress_path)
        return self._projection.refresh(path, final=final) if path.exists() else None

    def record_evaluation_retry(
        self, candidate_ids: tuple[str, ...], retry_number: int, cause_type: str
    ) -> None:
        """Persist one cohort-level infrastructure retry in the progress log."""
        record_progress_event(
            self._progress_path,
            candidate_id="",
            instance_id="",
            status="retry",
            error=cause_type,
            retry_number=retry_number,
            candidate_ids=candidate_ids,
            retry_stage="evaluation",
        )
        self.refresh_progress_snapshot()

    @property
    def ranking_snapshot(self) -> RankingSnapshot | None:
        """Expose the last published active-cohort ranking."""
        return self._ranking_snapshot

    def rank_candidates(self, candidate_ids: tuple[str, ...]) -> RankingSnapshot:
        """Re-rank cached fronts under one common final cohort reference."""
        if not candidate_ids:
            raise ValueError("finalist candidate IDs must be nonempty")
        known = set(self._caches.fingerprints)
        missing = set(candidate_ids) - known
        if missing:
            raise ValueError("finalist candidates were not evaluated by this evaluator")
        return self._ledger.rank(candidate_ids)

    @property
    def objective_evaluations(self) -> int:
        """Number of objective evaluations reported by all completed MOEAs."""
        return sum(self._caches.evaluations.values())

    @property
    def evaluation_cache_stats(self) -> Mapping[str, int]:
        """Return cache counters without exposing implementation details."""
        return {
            "hits": self._persistent_cache.hits,
            "misses": self._persistent_cache.misses,
        }

    @property
    def initial_populations(self) -> Mapping[str, InitialPopulationSnapshot]:
        """Return immutable snapshots known for each evaluation instance."""
        return self._caches.initial_views()

    def transition_snapshot(self) -> Mapping[str, object]:
        return snapshot_cohort_state(
            self._context,
            self._ledger,
            self._caches,
            getattr(self._run_moea, "population_plan_id", None),
            incremental=True,
        )

    def snapshot_state(self) -> Mapping[str, object]:
        """Return archive fronts for checkpoint/replay without executable objects."""
        return snapshot_cohort_state(
            self._context,
            self._ledger,
            self._caches,
            getattr(self._run_moea, "population_plan_id", None),
        )

    def restore_state(self, state: Mapping[str, object]) -> None:
        """Restore archives only when their context and schema are exact."""
        restored = restore_validated_state(
            self._context, state, self._run_moea, self._population_plan
        )
        self._ledger = restored.ledger
        self._caches.apply_restored(restored)
        self._ranking_snapshot = restored.ranking_snapshot

    def validate_search_checkpoint(
        self,
        state: Mapping[str, object],
        candidate_fingerprints: Mapping[str, str],
        active_cohort: tuple[str, ...],
        incumbent_id: str,
        incumbent_score: float,
    ) -> None:
        """Validate cross-component checkpoint invariants without mutation."""
        validate_search_checkpoint_state(
            self._context,
            self._run_moea,
            self._population_plan,
            state,
            candidate_fingerprints,
            active_cohort,
            incumbent_id,
            incumbent_score,
        )


def permutation_cohort_evaluator(
    parse: OperatorParser[Candidate],
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    run_moea: MoeaRunner,
    workers: int = 0,
    evaluation_cache: EvaluationCacheConfig | None = None,
    progress_path: str | Path | None = None,
) -> PermutationCohortEvaluator[Candidate]:
    """Build the stateful evaluator used by LLaMEA and other cohort searches."""
    return PermutationCohortEvaluator(
        parse,
        instances,
        context,
        run_moea,
        workers,
        evaluation_cache=evaluation_cache,
        progress_path=progress_path,
    )


def _assemble_instance_results(
    candidate_id: str,
    parts: list[tuple[str, MoeaResult]],
    context: EvaluationContext,
) -> EvaluationResult:
    """Reassemble one LLaMEA candidate after instance-level sharding."""
    ordered = dict(parts)
    fronts: dict[str, Any] = {}
    details: dict[str, CandidateInstanceResult] = {}
    initial: dict[str, InitialPopulationSnapshot] = {}
    evaluations = 0
    for instance_id in context.instance_ids:
        result = ordered[instance_id]
        if result.status != "completed" or result.seed != context.seed_for_instance(
            instance_id
        ):
            raise ValueError(f"invalid distributed MOEA result for {instance_id!r}")
        fronts[instance_id] = result.front
        details[instance_id] = CandidateInstanceResult(
            result.solutions,
            len(result.solutions),
            len(np.unique(result.solutions, axis=0)),
            len(np.unique(result.front, axis=0)),
        )
        if (
            result.initial_population is not None
            and result.initial_objectives is not None
        ):
            initial[instance_id] = InitialPopulationSnapshot(
                result.initial_population, result.initial_objectives
            )
        evaluations += result.evaluations
    return EvaluationResult(
        candidate_id,
        context,
        fronts,
        evaluations,
        instance_results=details,
        initial_populations=initial,
    )
