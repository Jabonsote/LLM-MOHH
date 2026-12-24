"""Explicit, auditable feedback artifacts for LLaMEA prompts."""

from dataclasses import dataclass, replace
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
    repair_stage: str | None = None
    repair_cause_type: str | None = None
    history: tuple[str, ...] = ()
    last_error: str | None = None
    incumbent_id: str | None = None
    proposal_id: str | None = None
    accepted: bool | None = None
    mechanisms: tuple[str, ...] = ()
    truncated: bool = False
    truncation_retries: int = 0
    incumbent_change: str = ""
    rejected_decisions: tuple[str, ...] = ()
    competitive_change: str = ""

    def __post_init__(self) -> None:  # noqa: C901 - validates one immutable artifact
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
        _validate_repair_context(self.repair_stage, self.repair_cause_type)
        _validate_prompt_history(self.history, self.last_error)
        for name in ("incumbent_id", "proposal_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"feedback {name} must be nonempty when present")
        if self.accepted is not None and type(self.accepted) is not bool:
            raise ValueError("feedback accepted must be a boolean when present")
        if type(self.truncation_retries) is not int or self.truncation_retries < 0:
            raise ValueError("feedback truncation retries must be non-negative")
        _validate_prompt_history(self.rejected_decisions, None)
        if self.competitive_change and (
            "\n" in self.competitive_change or "\r" in self.competitive_change
        ):
            raise ValueError("feedback competitive change must be single-line")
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


def _validate_repair_context(stage: str | None, cause_type: str | None) -> None:
    if (stage is None) != (cause_type is None):
        raise ValueError("repair feedback requires both stage and cause type")
    if stage is not None and stage not in ("validation", "parsing"):
        raise ValueError("repair feedback stage is unsupported")
    if cause_type is not None and (
        not isinstance(cause_type, str)
        or len(cause_type) > 64
        or not cause_type.isascii()
        or not cause_type.isidentifier()
    ):
        raise ValueError("repair feedback cause type must be a short identifier")


def _validate_prompt_history(history: object, last_error: object) -> None:
    if not isinstance(history, tuple) or any(
        not isinstance(item, str) or not item.strip() or "\n" in item or "\r" in item
        for item in history
    ):
        raise ValueError("feedback history must contain single-line entries")
    if last_error is not None and (
        not isinstance(last_error, str)
        or not last_error.strip()
        or len(last_error) > 512
        or "\n" in last_error
        or "\r" in last_error
    ):
        raise ValueError("feedback last error must be a short single-line string")


def build_feedback(
    policy: FeedbackPolicy,
    snapshot: RankingSnapshot | None = None,
    *,
    reason: str | None = None,
    history: tuple[str, ...] = (),
    last_error: str | None = None,
) -> FeedbackArtifact:
    """Never expose performance silently when feedback is disabled."""
    if policy == "disabled":
        return FeedbackArtifact(
            policy,
            None,
            MappingProxyType({}),
            reason,
            history=history,
            last_error=last_error,
        )
    if snapshot is None:
        raise ValueError("ranking feedback requires a snapshot")
    return FeedbackArtifact(
        policy,
        snapshot.snapshot_id,
        MappingProxyType(dict(snapshot.fitness)),
        history=history,
        last_error=last_error,
    )


def add_repair_context(
    feedback: FeedbackArtifact,
    stage: str,
    cause_type: str,
    *,
    response_received: bool,
) -> FeedbackArtifact:
    """Add only response-backed parsing or validation failures to a retry."""
    if cause_type == "LLM_TRUNCATED" and stage == "provider":
        return replace(
            feedback,
            truncated=True,
            truncation_retries=feedback.truncation_retries + 1,
        )
    if not response_received or stage not in ("validation", "parsing"):
        return feedback
    return replace(
        feedback,
        repair_stage=stage,
        repair_cause_type=cause_type,
    )
