"""Explicit, auditable feedback artifacts for LLaMEA prompts."""

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Literal, Mapping

from mohh.ranking.models import RankingSnapshot

FeedbackPolicy = Literal["disabled", "ranking"]


@dataclass(frozen=True)
class FeedbackArtifact:
    policy: FeedbackPolicy
    context_id: str | None
    values: Mapping[str, float]
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.policy not in ("disabled", "ranking"):
            raise ValueError("unsupported feedback policy")
        if self.context_id is not None and (
            not isinstance(self.context_id, str) or not self.context_id.strip()
        ):
            raise ValueError("feedback context identity must be non-empty")
        if not isinstance(self.values, Mapping):
            raise ValueError("feedback values must be a mapping")
        if self.policy == "ranking" and not self.context_id:
            raise ValueError("ranking feedback requires a context identity")
        if self.policy == "disabled" and self.context_id is not None:
            raise ValueError("disabled feedback cannot expose a context")
        if self.policy == "disabled" and self.values:
            raise ValueError("disabled feedback cannot expose performance values")
        if self.reason is not None and (
            self.policy != "disabled"
            or not isinstance(self.reason, str)
            or not self.reason.strip()
        ):
            raise ValueError("feedback reason requires a nonempty disabled artifact")
        if any(not isinstance(key, str) or not key.strip() for key in self.values):
            raise ValueError("feedback candidate identities must be nonempty")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(float(value))
            for value in self.values.values()
        ):
            raise ValueError("feedback values must be finite numbers")
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


def build_feedback(
    policy: FeedbackPolicy,
    snapshot: RankingSnapshot | None = None,
    *,
    reason: str | None = None,
) -> FeedbackArtifact:
    """Build feedback without silently exposing performance when disabled."""
    if policy == "disabled":
        return FeedbackArtifact(policy, None, MappingProxyType({}), reason)
    if snapshot is None:
        raise ValueError("ranking feedback requires a snapshot")
    return FeedbackArtifact(
        policy,
        snapshot.snapshot_id,
        MappingProxyType(dict(snapshot.fitness)),
    )
