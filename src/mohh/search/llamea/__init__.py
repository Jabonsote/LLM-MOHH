"""Provider-independent LLaMEA search contracts."""

from mohh.search.llamea.composition import build_proposal_generator
from mohh.search.llamea.errors import InvalidProposalError, LLaMEAEvaluationError
from mohh.search.llamea.evaluation import permutation_cohort_evaluator
from mohh.search.llamea.feedback import FeedbackArtifact, build_feedback
from mohh.search.llamea.generation_config import LlmGenerationConfig
from mohh.search.llamea.models import LLaMEAConfig, LLaMEAResult
from mohh.search.llamea.provider import LlmProposalGenerator
from mohh.search.llamea.search import run_llamea
from mohh.search.llamea.state import LLaMEASearchState
from mohh.search.llamea.strategy import ProposalStrategy, ProposalStrategyContext

__all__ = [
    "FeedbackArtifact",
    "InvalidProposalError",
    "LLaMEAConfig",
    "LLaMEAEvaluationError",
    "LLaMEAResult",
    "LlmGenerationConfig",
    "LLaMEASearchState",
    "LlmProposalGenerator",
    "ProposalStrategy",
    "ProposalStrategyContext",
    "build_feedback",
    "build_proposal_generator",
    "permutation_cohort_evaluator",
    "run_llamea",
]
