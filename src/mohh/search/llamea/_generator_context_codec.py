"""Persistence codec for proposal strategy contexts."""

from collections.abc import Mapping
from types import MappingProxyType

from mohh.search.llamea.history_trace import Trace, append_trace
from mohh.search.llamea.strategy import ProposalStrategyContext

_CONTEXT_KEYS = frozenset(
    {
        "iteration",
        "strategy",
        "prompt_source_candidate_id",
        "prompt_source_fingerprint",
        "compared_incumbent_id",
        "compared_incumbent_fingerprint",
    }
)
_STRATEGIES = frozenset({"create", "refine", "refine_prior", "combine"})


def record_context(
    contexts: Trace[Mapping[str, object]],
    context: ProposalStrategyContext,
) -> Trace[Mapping[str, object]]:
    """Append one contiguous strategy context, tolerating an identical retry."""
    if contexts:
        previous = _decode_context(contexts[-1])
        if context.iteration == previous.iteration:
            if context != previous:
                raise ValueError("proposal retry changed its strategy context")
            return contexts
        if context.iteration != previous.iteration + 1:
            raise ValueError("proposal strategy history is not contiguous")
    elif context.iteration != 0:
        raise ValueError("proposal strategy history must start at iteration zero")
    return append_trace(contexts, MappingProxyType(context.to_payload()))


def read_contexts(value: object) -> tuple[ProposalStrategyContext, ...]:
    """Decode persisted proposal contexts and require a contiguous sequence."""
    if not isinstance(value, (tuple, list, Trace)):
        raise ValueError("LLM generator proposal contexts must be a sequence")
    contexts = [_decode_context(item) for item in value]
    if any(item.iteration != index for index, item in enumerate(contexts)):
        raise ValueError("LLM generator proposal contexts are not contiguous")
    return tuple(contexts)


def _decode_context(item: object) -> ProposalStrategyContext:
    if (
        not isinstance(item, Mapping)
        or not _CONTEXT_KEYS <= set(item)
        or set(item) - _CONTEXT_KEYS - {"targeting_family", "prior_source"}
    ):
        raise ValueError("LLM generator proposal context is invalid")
    strategy = item["strategy"]
    if strategy not in _STRATEGIES:
        raise ValueError("LLM generator proposal strategy is invalid")
    return ProposalStrategyContext(
        item["iteration"],
        strategy,
        item["prompt_source_candidate_id"],
        item["prompt_source_fingerprint"],
        item["compared_incumbent_id"],
        item["compared_incumbent_fingerprint"],
        item.get("targeting_family"),
        item.get("prior_source"),
    )
