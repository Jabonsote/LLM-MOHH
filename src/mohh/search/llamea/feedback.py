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

    def __post_init__(self) -> None:
        if self.policy == "ranking" and not self.context_id:
            raise ValueError("ranking feedback requires a context identity")
        if self.policy == "disabled" and self.context_id is not None:
            raise ValueError("disabled feedback cannot expose a context")
        if any(not key for key in self.values):
            raise ValueError("feedback candidate identities must be nonempty")
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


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
