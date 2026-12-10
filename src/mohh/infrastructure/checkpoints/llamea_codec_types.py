"""Shared schema constants and candidate codec contract for LLaMEA checkpoints."""

from collections.abc import Callable
from typing import Any, TypeVar

Candidate = TypeVar("Candidate")
CandidateEncoder = Callable[[Candidate], object]
CandidateDecoder = Callable[[object], Candidate]

STATE_SCHEMA = "llamea-search-state-8"
PREVIOUS_STATE_SCHEMA = "llamea-search-state-7"
OLDER_STATE_SCHEMA = "llamea-search-state-6"
LEGACY_STATE_SCHEMA = "llamea-search-state-4"
OLDEST_STATE_SCHEMA = "llamea-search-state-3"
EARLIER_STATE_SCHEMA = "llamea-search-state-5"


def validate_candidate_codec(codec: object) -> Any:
    """Require a callable candidate encoder or decoder."""
    if not callable(codec):
        raise ValueError("LLaMEA checkpoint candidate codec must be callable")
    return codec
