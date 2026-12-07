"""Shared schema constants and candidate codec contract for LLaMEA checkpoints."""

from collections.abc import Callable
from typing import Any, TypeVar

Candidate = TypeVar("Candidate")
CandidateEncoder = Callable[[Candidate], object]
CandidateDecoder = Callable[[object], Candidate]

STATE_SCHEMA = "llamea-search-state-7"
PREVIOUS_STATE_SCHEMA = "llamea-search-state-6"
OLDER_STATE_SCHEMA = "llamea-search-state-5"
LEGACY_STATE_SCHEMA = "llamea-search-state-4"
OLDEST_STATE_SCHEMA = "llamea-search-state-3"


def validate_candidate_codec(codec: object) -> Any:
    """Require a callable candidate encoder or decoder."""
    if not callable(codec):
        raise ValueError("LLaMEA checkpoint candidate codec must be callable")
    return codec
