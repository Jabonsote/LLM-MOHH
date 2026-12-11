"""Immutable coordinates and evaluator settings for final evaluation plans."""

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

import rfc8785

from mohh.core.identity import config_id


@dataclass(frozen=True)
class FinalEvaluationCell:
    """Declare the exact coordinates and provenance of one final-evaluation run.

    A cell is hashable and comparable, so plans can treat it as a set member:
    it names the candidate, method, evaluator configuration, instance,
    repetition, and budget, plus optional generator and operator provenance.
    Optional fields default to ``None`` and are only meaningful when the
    producing method recorded them.
    """

    candidate_id: str
    method: str
    evaluator_moea_id: str
    evaluation_configuration_id: str
    instance_id: str
    repetition_id: int
    budget_id: str
    operator_artifact_id: str | None = None
    generator_moea_id: str | None = None
    generator_model_id: str | None = None
    representative: str | None = None
    mutation_id: str | None = None
    crossover_probability: float | None = None
    mutation_probability: float | None = None


@dataclass(frozen=True, init=False)
class PlannedEvaluator:
    """Evaluator settings retained as immutable canonical JSON bytes."""

    evaluator_moea_id: str
    evaluation_configuration_id: str
    _resolved_settings: bytes = field(repr=False)

    def __init__(self, evaluator_moea_id: str, resolved_settings: Mapping[str, Any]):
        if not evaluator_moea_id:
            raise ValueError("planned evaluator ID must be nonempty")
        settings = dict(resolved_settings)
        if _contains_secret_key(settings):
            raise ValueError("resolved evaluator settings must not contain secrets")
        object.__setattr__(self, "evaluator_moea_id", evaluator_moea_id)
        object.__setattr__(self, "evaluation_configuration_id", config_id(settings))
        object.__setattr__(self, "_resolved_settings", rfc8785.dumps(settings))

    @property
    def resolved_settings(self) -> dict[str, Any]:
        """Return a fresh mutable copy of the canonical evaluator settings.

        The stored settings are immutable RFC 8785 bytes, so callers may mutate
        the returned dictionary without affecting this value. Raises
        ``ValueError`` if the stored payload is not a JSON object.
        """
        settings = json.loads(self._resolved_settings)
        if not isinstance(settings, dict):
            raise ValueError("resolved evaluator settings must be a JSON object")
        return settings

    def validate(self) -> None:
        """Re-check that the stored settings still hash to their configuration ID.

        Raises ``ValueError`` when the canonical settings no longer reproduce
        ``evaluation_configuration_id``, guarding against corrupted state.
        """
        if config_id(self.resolved_settings) != self.evaluation_configuration_id:
            raise ValueError("resolved evaluator settings no longer match their ID")


def _contains_secret_key(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(
            _is_secret_key(key) or _contains_secret_key(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_secret_key(item) for item in value)
    return False


def _is_secret_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    normalized = key.casefold().replace("-", "_")
    return any(
        token in normalized
        for token in ("secret", "password", "api_key", "access_token", "credential")
    )
