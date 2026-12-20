"""Hash-linked changes between consecutive configured LLaMEA checkpoints."""

from pathlib import Path
from typing import Any

from .codec import digest, encode, read_object

_SCHEMA = "llamea-delta-1"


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


class CheckpointSeries:
    """Bind intermediate changes to their predecessor."""

    def __init__(self) -> None:
        self.previous: dict[str, Any] = {}
        self.parent = ""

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
    if document.get("schema") != _SCHEMA:
        return document
    sequence = int(path.stem.removeprefix("checkpoint-"))
    result = document.get("result")
    patches = []
    while document.get("schema") == _SCHEMA:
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
    if digest(encode(document)) != result:
        raise ValueError("reconstructed checkpoint hash mismatch")
    document["checkpoint_sha256"] = result
    return document
