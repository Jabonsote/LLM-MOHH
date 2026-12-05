"""Typed data exchanged between candidate generation and scientific evaluation."""

import hashlib
from dataclasses import dataclass
from types import MappingProxyType
from typing import Generic, Mapping, TypeVar

import numpy as np
from numpy.typing import NDArray

from mohh.arrays import immutable_copy
from mohh.identity import config_id

Candidate = TypeVar("Candidate")


@dataclass(frozen=True)
class InitialPopulationSnapshot:
    """Immutable initial MOEA decisions and objectives for one instance."""

    population: NDArray[np.generic]
    objectives: NDArray[np.float64]
    content_sha256: str = ""

    def __post_init__(self) -> None:
        population = immutable_copy(self.population)
        objectives = immutable_copy(self.objectives, dtype=np.float64)
        if (
            population.ndim != 2
            or not len(population)
            or objectives.ndim != 2
            or objectives.shape[0] != population.shape[0]
            or not objectives.shape[1]
            or not np.issubdtype(population.dtype, np.number)
            or not np.isfinite(population).all()
            or not np.isfinite(objectives).all()
        ):
            raise ValueError(
                "initial population and objectives must be finite matrices"
            )
        digest = _initial_population_digest(population, objectives)
        if self.content_sha256 and self.content_sha256 != digest:
            raise ValueError("initial population content identity does not match")
        object.__setattr__(self, "population", population)
        object.__setattr__(self, "objectives", objectives)
        object.__setattr__(self, "content_sha256", digest)


def _initial_population_digest(
    population: NDArray[np.generic], objectives: NDArray[np.float64]
) -> str:
    digest = hashlib.sha256()
    for array in (population, objectives):
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(repr(array.shape).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class CandidateInstanceResult:
    """Unrounded decision set and reference counts for one candidate/instance."""

    solutions: NDArray[np.generic]
    weak_non_dominated: int
    unique_solutions: int
    strong_non_dominated: int

    def __post_init__(self) -> None:
        solutions = np.array(self.solutions, copy=True)
        if solutions.ndim != 2 or not len(solutions):
            raise ValueError("candidate solutions must be a nonempty matrix")
        if (
            not np.issubdtype(solutions.dtype, np.number)
            or not np.isfinite(solutions).all()
        ):
            raise ValueError("candidate solutions must contain finite numeric values")
        counts = (
            self.weak_non_dominated,
            self.unique_solutions,
            self.strong_non_dominated,
        )
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("candidate solution counts must be positive integers")
        if self.weak_non_dominated != len(solutions):
            raise ValueError("weak count must match the stored decision set")
        if self.unique_solutions != len(np.unique(solutions, axis=0)):
            raise ValueError("unique count must match the stored decision set")
        solutions.setflags(write=False)
        object.__setattr__(self, "solutions", solutions)


@dataclass(frozen=True)
class EvaluationSubject(Generic[Candidate]):
    """Stable occurrence identity bound to a candidate content fingerprint."""

    candidate_id: str
    candidate: Candidate
    candidate_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("evaluation subject identity is required")
        if (
            not isinstance(self.candidate_fingerprint, str)
            or not self.candidate_fingerprint.strip()
        ):
            raise ValueError("evaluation subject fingerprint is required")


@dataclass(frozen=True)
class EvaluationContext:
    """Identity of the conditions under which candidates were evaluated."""

    context_id: str
    instance_ids: tuple[str, ...]
    moea_id: str
    seed: int
    budget_id: str

    def __post_init__(self) -> None:
        identities = (self.context_id, self.moea_id, self.budget_id)
        if any(not isinstance(value, str) or not value.strip() for value in identities):
            raise ValueError("context identities are required")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("context seed must be an integer")
        if self.seed < 0:
            raise ValueError("context seed must be non-negative")
        if not isinstance(self.instance_ids, tuple) or not self.instance_ids:
            raise ValueError("instance identities must be a nonempty tuple")
        if any(
            not isinstance(instance_id, str) or not instance_id.strip()
            for instance_id in self.instance_ids
        ):
            raise ValueError("instance identities must be nonempty")
        if len(set(self.instance_ids)) != len(self.instance_ids):
            raise ValueError("instance identities must be unique and nonempty")

    def seed_for_instance(self, instance_id: str) -> int:
        """Return the deterministic seed assigned by the declared instance order."""
        try:
            offset = self.instance_ids.index(instance_id)
        except ValueError as error:
            raise ValueError(
                "instance_id must belong to the evaluation context"
            ) from error
        return self.seed + offset

    def archive_id(self, instance_id: str) -> str:
        """Identify an archive by every evaluation condition and its instance."""
        if instance_id not in self.instance_ids:
            raise ValueError("archive instance must belong to the evaluation context")
        identity = {
            "context": self.context_id,
            "instances": list(self.instance_ids),
            "instance": instance_id,
            "moea": self.moea_id,
            "seed": self.seed,
            "budget": self.budget_id,
        }
        return "evaluation-archive-v2:" + config_id(identity)


@dataclass(frozen=True)
class EvaluationResult:
    """Raw candidate result before ranking or fitness transformation."""

    candidate_id: str
    context: EvaluationContext
    fronts: Mapping[str, NDArray[np.float64]]
    evaluations: int
    status: str = "completed"
    instance_results: Mapping[str, CandidateInstanceResult] | None = None
    initial_populations: Mapping[str, InitialPopulationSnapshot] | None = None

    @property
    def instance_seeds(self) -> Mapping[str, int]:
        """Effective per-instance seeds derived from the immutable context."""
        return MappingProxyType(
            {
                instance_id: self.context.seed_for_instance(instance_id)
                for instance_id in self.context.instance_ids
            }
        )

    def __post_init__(self) -> None:
        """Freeze copied fronts so published results remain trustworthy."""
        if not isinstance(self.context, EvaluationContext):
            raise ValueError("evaluation context is invalid")
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate identity is required")
        if type(self.evaluations) is not int or self.evaluations < 0:
            raise ValueError("evaluations must be a non-negative integer")
        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("evaluation status is required")
        fronts = _freeze_fronts(self.fronts)
        object.__setattr__(self, "fronts", fronts)
        details = _freeze_instance_results(self.instance_results, fronts)
        object.__setattr__(self, "instance_results", details)
        initial = _freeze_initial_populations(self.initial_populations, fronts)
        object.__setattr__(self, "initial_populations", initial)


def _freeze_fronts(
    fronts: Mapping[str, NDArray[np.float64]],
) -> Mapping[str, NDArray[np.float64]]:
    if not isinstance(fronts, Mapping):
        raise ValueError("evaluation fronts must be a mapping")
    return MappingProxyType(
        {instance_id: _readonly_front(front) for instance_id, front in fronts.items()}
    )


def _freeze_instance_results(
    values: Mapping[str, CandidateInstanceResult] | None,
    fronts: Mapping[str, NDArray[np.float64]],
) -> Mapping[str, CandidateInstanceResult] | None:
    if values is None:
        return None
    if not isinstance(values, Mapping) or set(values) != set(fronts):
        raise ValueError("instance results must match evaluated fronts")
    for instance, value in values.items():
        if not isinstance(value, CandidateInstanceResult):
            raise ValueError("instance result has an invalid type")
        if value.strong_non_dominated != len(np.unique(fronts[instance], axis=0)):
            raise ValueError("strong count must match the objective front")
    return MappingProxyType(dict(values))


def _readonly_front(front: NDArray[np.float64]) -> NDArray[np.float64]:
    array = np.array(front, dtype=np.float64, copy=True)
    array.setflags(write=False)
    return array


def _freeze_initial_populations(
    values: Mapping[str, InitialPopulationSnapshot] | None,
    fronts: Mapping[str, NDArray[np.float64]],
) -> Mapping[str, InitialPopulationSnapshot] | None:
    if values is None:
        return None
    if not isinstance(values, Mapping) or not set(values).issubset(fronts):
        raise ValueError("initial populations must belong to evaluated instances")
    if any(
        not isinstance(value, InitialPopulationSnapshot) for value in values.values()
    ):
        raise ValueError("initial population snapshot has an invalid type")
    return MappingProxyType(dict(values))


def validate_result(result: EvaluationResult) -> None:
    """Reject incomplete or dimensionally inconsistent scientific results."""
    if not isinstance(result.candidate_id, str) or not result.candidate_id:
        raise ValueError("candidate identity is required")
    if not result.context.context_id:
        raise ValueError("candidate and context identities are required")
    if not result.fronts or set(result.fronts) != set(result.context.instance_ids):
        raise ValueError("results must contain exactly the declared instances")
    if type(result.evaluations) is not int or result.evaluations < 0:
        raise ValueError("evaluations cannot be negative")
    if not isinstance(result.status, str) or result.status != "completed":
        raise ValueError("only completed candidates can be ranked")
    dimensions = set()
    for front in result.fronts.values():
        array = np.asarray(front, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] == 0 or not np.isfinite(array).all():
            raise ValueError("fronts must be nonempty finite matrices")
        dimensions.add(array.shape[1])
    if len(dimensions) != 1:
        raise ValueError("all instance fronts must have the same objective count")
    if result.evaluations <= 0:
        raise ValueError("completed results require positive evaluations")
