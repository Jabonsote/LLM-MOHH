"""Shared evaluation contracts for search strategies."""

from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    EvaluationContext,
    EvaluationResult,
    EvaluationSubject,
    InitialPopulationSnapshot,
    validate_result,
)
from mohh.evaluation.cooperative import CooperativeEvaluation, evaluate_cooperative
from mohh.evaluation.final import (
    FINAL_FRAME_SPECS,
    FRAME_METHODS,
    FinalFrameResult,
    FinalFrameSpec,
    FinalMedianFront,
    FinalObservation,
    FinalScore,
    buildable_frame_ids,
    evaluate_final_budget_series,
    evaluate_final_frame,
    evaluate_final_frames,
    final_frame,
)
from mohh.evaluation.final_plan import (
    FinalEvaluationCell,
    FinalEvaluationPlan,
    PlannedEvaluator,
)
from mohh.evaluation.history import HistoricalRankingLedger
from mohh.evaluation.initial_population_plan import (
    InitialPopulationCohort,
    InitialPopulationPlan,
)
from mohh.evaluation.pending import evaluate_pending
from mohh.evaluation.permutation import (
    evaluate_permutation_cohort,
    evaluate_permutation_operator,
)

__all__ = [
    "CandidateInstanceResult",
    "EvaluationContext",
    "EvaluationResult",
    "EvaluationSubject",
    "InitialPopulationSnapshot",
    "InitialPopulationCohort",
    "InitialPopulationPlan",
    "FRAME_METHODS",
    "FINAL_FRAME_SPECS",
    "FinalFrameResult",
    "FinalFrameSpec",
    "FinalMedianFront",
    "FinalObservation",
    "FinalScore",
    "FinalEvaluationPlan",
    "FinalEvaluationCell",
    "PlannedEvaluator",
    "final_frame",
    "validate_result",
    "HistoricalRankingLedger",
    "evaluate_pending",
    "evaluate_permutation_operator",
    "evaluate_permutation_cohort",
    "CooperativeEvaluation",
    "evaluate_cooperative",
    "evaluate_final_frames",
    "evaluate_final_budget_series",
    "evaluate_final_frame",
    "buildable_frame_ids",
]
