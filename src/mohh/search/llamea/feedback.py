"""Explicit, auditable feedback artifacts for LLaMEA prompts."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping

from mohh.ranking.original import RankingSnapshot

FeedbackPolicy = Literal["disabled", "ranking"]


@dataclass(frozen=True)
class FeedbackArtifact:
    policy: FeedbackPolicy
    context_id: str | None
    values: Mapping[str, float]


def build_feedback(
    policy: FeedbackPolicy,
    snapshot: RankingSnapshot | None = None,
) -> FeedbackArtifact:
    """Build feedback without silently exposing performance when disabled."""
    if policy == "disabled":
        return FeedbackArtifact(policy, None, MappingProxyType({}))
    if snapshot is None:
        raise ValueError("ranking feedback requires a snapshot")
    return FeedbackArtifact(
        policy,
        snapshot.protocol_version,
        MappingProxyType(dict(snapshot.fitness)),
    )
