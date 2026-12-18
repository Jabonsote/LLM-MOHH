"""Minimal local publication of a new immutable text artifact."""

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def write_new_text(path: Path, content: str) -> None:
    """Publish a complete UTF-8 file without replacing an existing artifact.

    A hard link publishes the fully written temporary file atomically on file
    systems supporting this operation. This is not a distributed storage API.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".mohh-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def write_new_bytes(path: Path, content: bytes) -> None:
    """Publish exact binary content without replacing an existing artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".mohh-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def replace_bytes(path: Path, content: bytes) -> None:
    """Atomically replace one mutable file with complete byte content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".mohh-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def replace_text(path: Path, content: str) -> None:
    """Atomically replace a UTF-8 text file."""
    replace_bytes(path, content.encode("utf-8"))


def write_status_line(path: Path, fields: Mapping[str, object]) -> None:
    """Publish one compact, whitespace-safe monitoring status line."""
    values = []
    for key, value in fields.items():
        text = str(value).replace("\n", "\\n").replace("\r", "\\r")
        values.append(f"{key}={text.replace(' ', '_')}")
    replace_text(path, " ".join(values) + "\n")


def json_bytes(
    value: Any,
    *,
    indent: int | None = None,
    ensure_ascii: bool = False,
) -> bytes:
    """Encode finite deterministic JSON for persisted artifacts.

    Callers that need a legacy wire representation may request its explicit
    ``ensure_ascii``/``indent`` settings; the policy is no longer duplicated
    in each persistence module.
    """
    text = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=ensure_ascii,
        allow_nan=False,
        indent=indent,
        separators=None if indent is not None else (",", ":"),
    )
    return (text + "\n").encode("utf-8")
