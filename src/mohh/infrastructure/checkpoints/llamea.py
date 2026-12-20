"""Safe, versioned JSON checkpoint persistence for LLaMEA search state."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from mohh.search.llamea.contracts import Candidate
from mohh.search.llamea.state import LLaMEASearchState

from .codec import digest, encode, publish_once
from .llamea_codec import (
    CandidateDecoder,
    CandidateEncoder,
    decode_state_payload,
    encode_state_payload,
)
from .llamea_delta import read_series
from .models import CheckpointIdentity
from .validation import read_identity

_SCHEMA = "llamea-checkpoint-1"


def save_llamea_checkpoint(
    path: Path,
    *,
    identity: CheckpointIdentity,
    state: LLaMEASearchState[Candidate],
    encode_candidate: CandidateEncoder[Candidate],
) -> str:
    """Write one checkpoint atomically using an explicit candidate codec."""
    document = checkpoint_document(identity, state, encode_candidate)
    publish_once(path, encode(document))
    return cast(str, document["checkpoint_sha256"])


def checkpoint_document(
    identity: CheckpointIdentity,
    state: LLaMEASearchState[Candidate],
    encode_candidate: CandidateEncoder[Candidate],
) -> dict[str, Any]:
    body = {
        "schema": _SCHEMA,
        "identity": {
            "experiment_id": identity.experiment_id,
            "protocol_version": identity.protocol_version,
        },
        "state": encode_state_payload(state, encode_candidate),
    }
    return {**body, "checkpoint_sha256": digest(encode(body))}


def load_llamea_checkpoint(
    path: Path,
    *,
    expected_identity: CheckpointIdentity,
    decode_candidate: CandidateDecoder[Candidate],
) -> tuple[CheckpointIdentity, LLaMEASearchState[Candidate]]:
    """Load only verified JSON state bound to the requested experiment."""
    document = read_series(path)
    recorded = document.pop("checkpoint_sha256", None)
    if not isinstance(recorded, str) or digest(encode(document)) != recorded:
        raise ValueError("LLaMEA checkpoint hash does not match content")
    if set(document) != {"schema", "identity", "state"}:
        raise ValueError("LLaMEA checkpoint has an invalid structure")
    if document.get("schema") != _SCHEMA:
        raise ValueError("unsupported LLaMEA checkpoint schema")
    identity = read_identity(document.get("identity"))
    if identity != expected_identity:
        raise ValueError("LLaMEA checkpoint identity does not match")
    raw_state = document.get("state")
    if not isinstance(raw_state, Mapping):
        raise ValueError("LLaMEA checkpoint state is invalid")
    return identity, decode_state_payload(raw_state, decode_candidate)
