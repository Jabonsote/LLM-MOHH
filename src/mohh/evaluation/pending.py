"""Evaluation scheduling that never repeats an accepted candidate/context."""

from collections.abc import Callable, Iterable

from mohh.evaluation.contracts import (
    EvaluationContext,
    EvaluationResult,
    validate_result,
)


def evaluate_pending(
    candidate_ids: Iterable[str],
    known: dict[tuple[str, str], EvaluationResult],
    context: EvaluationContext,
    evaluate: Callable[[str, EvaluationContext], EvaluationResult],
) -> tuple[EvaluationResult, ...]:
    """Evaluate only candidates absent from the supplied context-aware cache."""
    candidates = tuple(candidate_ids)
    if any(not isinstance(candidate, str) or not candidate for candidate in candidates):
        raise ValueError("candidate identities must be nonempty strings")
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidate identities must be unique")
    results = []
    for candidate_id in candidates:
        key = (context.context_id, candidate_id)
        if key in known:
            cached = known[key]
            validate_result(cached)
            if cached.context != context or cached.candidate_id != candidate_id:
                raise ValueError("cached evaluator result is incompatible")
            results.append(cached)
            continue
        result = evaluate(candidate_id, context)
        validate_result(result)
        if result.context != context or result.candidate_id != candidate_id:
            raise ValueError("evaluator returned an incompatible result")
        known[key] = result
        results.append(result)
    return tuple(results)
