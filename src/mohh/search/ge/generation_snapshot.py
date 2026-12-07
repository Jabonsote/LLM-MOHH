"""Generation snapshots for observing the GE search loop."""

from collections.abc import Mapping

import numpy as np

from mohh.search.ge.contracts import Evaluator
from mohh.search.ge.core import Individual
from mohh.search.ge.models import (
    GEGenerationSnapshot,
    GESearchConfig,
    GEVariationEvent,
)

__all__ = ["_generation_snapshot"]


def _snapshot_evaluator(evaluate: Evaluator) -> Mapping[str, object] | None:
    snapshot = getattr(evaluate, "snapshot_state", None)
    return snapshot() if callable(snapshot) else None


def _generation_snapshot(
    *,
    generation: int,
    population: tuple[Individual, ...],
    evaluations: int,
    rng: np.random.Generator,
    events: tuple[GEVariationEvent, ...],
    seed: int,
    config: GESearchConfig,
    grammar_fingerprint: str,
    evaluate: Evaluator,
) -> GEGenerationSnapshot:
    return GEGenerationSnapshot(
        generation,
        population,
        evaluations,
        rng.bit_generator.state,
        events,
        seed,
        config.codon_values,
        config,
        grammar_fingerprint,
        _snapshot_evaluator(evaluate),
    )
