"""Identity of evaluation subjects and the conditions under which they run."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Generic, TypeVar

from mohh.core.identity import config_id

Candidate = TypeVar("Candidate")

__all__ = ["EvaluationContext", "EvaluationSubject"]


@dataclass(frozen=True)
class EvaluationSubject(Generic[Candidate]):
    """Stable occurrence identity bound to a candidate content fingerprint."""

    candidate_id: str
    candidate: Candidate
    candidate_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("evaluation subject identity is required")
        if (
            not isinstance(self.candidate_fingerprint, str)
            or not self.candidate_fingerprint.strip()
        ):
            raise ValueError("evaluation subject fingerprint is required")


@dataclass(frozen=True)
class EvaluationContext:
    """Identity of the conditions under which candidates were evaluated."""

    context_id: str
    instance_ids: tuple[str, ...]
    moea_id: str
    seed: int
    budget_id: str

    def __post_init__(self) -> None:
        identities = (self.context_id, self.moea_id, self.budget_id)
        if any(not isinstance(value, str) or not value.strip() for value in identities):
            raise ValueError("context identities are required")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("context seed must be an integer")
        if self.seed < 0:
            raise ValueError("context seed must be non-negative")
        if not isinstance(self.instance_ids, tuple) or not self.instance_ids:
            raise ValueError("instance identities must be a nonempty tuple")
        if any(
            not isinstance(instance_id, str) or not instance_id.strip()
            for instance_id in self.instance_ids
        ):
            raise ValueError("instance identities must be nonempty")
        if len(set(self.instance_ids)) != len(self.instance_ids):
            raise ValueError("instance identities must be unique and nonempty")

    def seed_for_instance(self, instance_id: str) -> int:
        """Return the deterministic seed assigned by the declared instance order."""
        offsets = _instance_offsets(self.instance_ids)
        try:
            offset = offsets[instance_id]
        except KeyError as error:
            raise ValueError(
                "instance_id must belong to the evaluation context"
            ) from error
        return self.seed + offset

    def archive_id(self, instance_id: str) -> str:
        """Identify an archive by every evaluation condition and its instance."""
        if instance_id not in _instance_offsets(self.instance_ids):
            raise ValueError("archive instance must belong to the evaluation context")
        identity = {
            "context": self.context_id,
            "instances": list(self.instance_ids),
            "instance": instance_id,
            "moea": self.moea_id,
            "seed": self.seed,
            "budget": self.budget_id,
        }
        return "evaluation-archive-v2:" + config_id(identity)


@lru_cache(maxsize=128)
def _instance_offsets(instance_ids: tuple[str, ...]) -> dict[str, int]:
    """Cache the stable instance-order index used by repeated seed lookups."""
    return {instance_id: offset for offset, instance_id in enumerate(instance_ids)}
