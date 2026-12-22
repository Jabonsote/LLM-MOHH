"""Hash-linked changes between consecutive configured LLaMEA checkpoints."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mohh.search.llamea.history_trace import Trace
from mohh.search.llamea.state import LLaMEASearchState

from .codec import digest, encode, json_value, read_object
from .llamea_codec_encode import encode_state_payload
from .llamea_codec_types import Candidate, CandidateEncoder

_SCHEMA = "llamea-delta-1"
_TRANSITION = "llamea-delta-2"
_INTERVAL = 100
_TRACES = (
    "candidate_fingerprints",
    "scores",
    "accepted",
    "proposals",
    "feedback",
    "generation_failures",
    "operator_families",
)


def _evaluator_patch(
    snapshot: Mapping[str, object] | None, candidate: str
) -> dict[str, Any]:
    """The historical ledger never replaces previously evaluated fronts."""
    if not snapshot or snapshot.get("schema") != "historical-ranking-ledger-7":
        return {"set": json_value(snapshot)}
    archives: Any = snapshot["archives"]
    updates = {}
    for instance, archive in archives.items():
        fronts = archive["fronts"]
        additions = (
            {candidate: {"set": json_value(fronts[candidate])}}
            if candidate in fronts
            else {}
        )
        updates[instance] = {
            "update": {
                "fronts": {"update": additions},
                "nadir": {"set": json_value(archive["nadir"])},
                "consolidated": {"set": json_value(archive["consolidated"])},
            }
        }
    fields = {
        key: {"set": json_value(value)}
        for key, value in snapshot.items()
        if key
        not in (
            "archives",
            "initial_populations",
            "candidate_fingerprints",
            "evaluations_by_candidate",
        )
    }
    for key in ("candidate_fingerprints", "evaluations_by_candidate"):
        values: Any = snapshot[key]
        fields[key] = (
            {"update": {candidate: {"set": values[candidate]}}}
            if candidate in values
            else {"update": {}}
        )
    fields["archives"] = {"update": updates}
    return {"update": fields}


def _same(left: Any, right: Any) -> bool:
    """JSON hashes distinguish 1, true, 1.0 and signed zero."""
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _same(x, y) for x, y in zip(left, right, strict=True)
        )
    if isinstance(left, float) and left == 0:
        return repr(left) == repr(right)
    return bool(left == right)


def _changes(old: Any, new: Any) -> Any:
    if isinstance(old, dict) and isinstance(new, dict) and old.keys() <= new.keys():
        return {
            "update": {
                k: _changes(old.get(k), v)
                for k, v in new.items()
                if k not in old or not _same(old[k], v)
            }
        }
    if (
        isinstance(old, list)
        and isinstance(new, list)
        and len(new) >= len(old)
        and all(_same(v, new[i]) for i, v in enumerate(old))
    ):
        return {"append": new[len(old) :]}
    return {"set": new}


def _apply(old: Any, patch: dict[str, Any]) -> Any:
    if "set" in patch:
        return patch["set"]
    if "append" in patch:
        old.extend(patch["append"])
    else:
        for key, value in patch["update"].items():
            old[key] = _apply(old.get(key), value)
    return old


def _generator_patch(old: Any, new: Any) -> dict[str, Any]:
    if (
        not isinstance(old, Mapping)
        or not isinstance(new, Mapping)
        or not old.keys() <= new.keys()
    ):
        return {"set": json_value(new)}
    changes = {}
    for key, value in new.items():
        previous = old.get(key)
        if value is previous and key in old:
            continue
        if (
            isinstance(previous, Trace)
            and isinstance(value, Trace)
            and value.extends(previous)
        ):
            changes[key] = {"append": json_value(value[len(previous) :])}
        elif key not in old:
            changes[key] = {"set": json_value(value)}
        else:
            changes[key] = _changes(json_value(previous), json_value(value))
    return {"update": changes}


class CheckpointSeries:
    """Bind intermediate changes to their predecessor."""

    def __init__(self) -> None:
        self.previous: dict[str, Any] = {}
        self.parent = ""
        self.offsets: dict[str, int] = {}
        self.sequence = 0
        self.generator: Any = None
        self.populations: object = None

    def boundary(
        self,
        identity: dict[str, str],
        state: LLaMEASearchState[Candidate],
        encoder: CandidateEncoder[Candidate],
        *,
        final: bool,
    ) -> bytes:
        full = final or self.sequence % _INTERVAL == 0
        payload = encode_state_payload(
            state,
            encoder,
            offsets=None if full else self.offsets,
            omit_generation=not full,
        )
        populations = (state.evaluator_state or {}).get("initial_populations")
        document: dict[str, Any]
        if full:
            document = {
                "schema": "llamea-checkpoint-1",
                "identity": identity,
                "state": payload,
            }
        else:
            patch = {
                key: {"append" if key in _TRACES else "set": value}
                for key, value in payload.items()
            }
            patch["evaluator_state"] = _evaluator_patch(
                state.evaluator_state, f"llamea:proposal:{state.completed_iterations}"
            )
            evaluator_patch = patch["evaluator_state"]
            if "update" in evaluator_patch and populations != self.populations:
                evaluator_patch["update"]["initial_populations"] = {
                    "set": json_value(populations)
                }
            patch["generation_state"] = _generator_patch(
                self.generator, state.generation_state
            )
            document = {
                "schema": _TRANSITION,
                "identity": identity,
                "parent": self.parent,
                "changes": {"update": patch},
            }
        self.populations = populations
        self.generator = state.generation_state
        self.offsets = {key: len(getattr(state, key)) for key in _TRACES}
        self.sequence += 1
        self.parent = digest(encode(document))
        return encode({**document, "checkpoint_sha256": self.parent}).encode()

    def serialize(self, document: dict[str, Any], *, final: bool) -> bytes:
        state = document["state"]
        if self.parent and not final:
            document = {
                "schema": _SCHEMA,
                "parent": self.parent,
                "identity": document["identity"],
                "changes": _changes(self.previous, state),
                "result": document["checkpoint_sha256"],
            }
            document["checkpoint_sha256"] = digest(encode(document))
        self.previous = state
        self.parent = document["checkpoint_sha256"]
        return encode(document).encode()


def read_series(path: Path) -> dict[str, Any]:
    document = read_object(path)
    schema = document.get("schema")
    if schema not in (_SCHEMA, _TRANSITION):
        return document
    sequence = int(path.stem.removeprefix("checkpoint-"))
    result = document.get("result")
    patches = []
    while document.get("schema") == schema:
        recorded = document.pop("checkpoint_sha256", None)
        if sequence <= 0 or digest(encode(document)) != recorded:
            raise ValueError("invalid LLaMEA delta hash or sequence")
        sequence -= 1
        parent = read_object(path.with_name(f"checkpoint-{sequence:06d}.json"))
        if parent.get("checkpoint_sha256") != document.get("parent") or parent.get(
            "identity"
        ) != document.get("identity"):
            raise ValueError("LLaMEA checkpoint chain mismatch")
        patches.append(document["changes"])
        document = parent
    if document.pop("checkpoint_sha256", None) != digest(encode(document)):
        raise ValueError("invalid LLaMEA base checkpoint hash")
    for patch in reversed(patches):
        document["state"] = _apply(document["state"], patch)
    if schema == _TRANSITION:
        result = digest(encode(document))
    if digest(encode(document)) != result:
        raise ValueError("reconstructed checkpoint hash mismatch")
    document["checkpoint_sha256"] = result
    return document
