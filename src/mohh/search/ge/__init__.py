"""Minimal, trusted GE building blocks."""

from mohh.search.ge._evaluator_checkpoint_resolvers import (
    resolve_candidate_instance_result,
    resolve_initial_population,
)
from mohh.search.ge.contracts import CheckpointableEvaluator, RefreshableEvaluator
from mohh.search.ge.core import (
    Individual,
    initialize,
    replace,
    tournament,
    tournament_pair,
)
from mohh.search.ge.evaluation import evaluate_population
from mohh.search.ge.historical_evaluator import HistoricalPermutationEvaluator
from mohh.search.ge.models import (
    GEGenerationSnapshot,
    GESearchConfig,
    GESearchResult,
    GEVariationEvent,
)
from mohh.search.ge.resume import resume_ge
from mohh.search.ge.search import run_ge

__all__ = [
    "GESearchConfig",
    "GEGenerationSnapshot",
    "GESearchResult",
    "GEVariationEvent",
    "resume_ge",
    "Individual",
    "initialize",
    "replace",
    "run_ge",
    "tournament",
    "tournament_pair",
    "evaluate_population",
    "HistoricalPermutationEvaluator",
    "resolve_candidate_instance_result",
    "resolve_initial_population",
    "RefreshableEvaluator",
    "CheckpointableEvaluator",
]
