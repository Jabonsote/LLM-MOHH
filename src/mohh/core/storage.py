"""Minimal local publication of a new immutable text artifact."""

import os
import tempfile
from pathlib import Path


def write_new_text(path: Path, content: str) -> None:
    """Publish a complete UTF-8 file without replacing an existing artifact.

    A hard link publishes the fully written temporary file atomically on file
    systems supporting this operation. This is not a distributed storage API.
    """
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
    descriptor, temporary = tempfile.mkstemp(prefix=".mohh-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)
