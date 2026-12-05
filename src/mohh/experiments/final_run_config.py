"""Configuration entry point for a final-evaluation run."""

from mohh.experiments.final_run_config_validation import parse_final_run_config
from mohh.experiments.final_run_contracts import (
    FinalRunBudget,
    FinalRunCandidate,
    FinalRunConfig,
    FinalRunEvaluator,
    FinalRunRepetition,
    FrozenJson,
    JsonScalar,
)

__all__ = [
    "FinalRunBudget",
    "FinalRunCandidate",
    "FinalRunConfig",
    "FinalRunEvaluator",
    "FinalRunRepetition",
    "FrozenJson",
    "JsonScalar",
    "parse_final_run_config",
]
