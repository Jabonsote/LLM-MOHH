"""Small evaluation contracts shared by the GE loop and recovery path."""

from collections.abc import Callable, Mapping
from typing import Protocol, runtime_checkable

from mohh.search.ge.core import Individual
from mohh.search.ge.models import GEGenerationSnapshot

Evaluator = Callable[[tuple[Individual, ...]], tuple[float, ...]]
GenerationObserver = Callable[[GEGenerationSnapshot], None]
CohortObserver = Callable[[int, tuple[Individual, ...]], None]


@runtime_checkable
class RefreshableEvaluator(Protocol):
    """Evaluator that can refresh cached fitness after archive updates."""

    def __call__(self, population: tuple[Individual, ...]) -> tuple[float, ...]: ...

    def refresh(self, population: tuple[Individual, ...]) -> tuple[float, ...]: ...


@runtime_checkable
class CheckpointableEvaluator(Protocol):
    """Evaluator that can persist and restore its scientific history."""

    def snapshot_state(self) -> Mapping[str, object]: ...

    def restore_state(self, state: Mapping[str, object]) -> None: ...
