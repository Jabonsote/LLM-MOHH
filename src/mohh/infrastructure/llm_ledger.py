"""Durable append-only JSONL ledger for effective LLM exchanges."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import TypeAlias

LedgerEvent: TypeAlias = dict[str, object]
SCHEMA_VERSION = 1


class LlmLedgerError(ValueError):
    """Raised when a ledger contains malformed or tampered events."""


class JsonlLlmLedger:
    """Append and verify hash-chained LLM events in a JSON Lines file.

    Event payloads are caller-defined JSON objects. The ledger never accepts
    provider headers or credentials as a separate field and preserves unknown
    payload fields when reading existing events.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        events = self.read_events()
        self._last_hash = str(events[-1]["event_sha256"]) if events else None

    def append(self, event_type: str, payload: Mapping[str, object]) -> LedgerEvent:
        """Persist one event, flushing and syncing it before returning."""
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("ledger event type is required")
        if not isinstance(payload, Mapping):
            raise TypeError("ledger payload must be a mapping")
        _reject_sensitive_fields(payload)
        with self._lock:
            event: LedgerEvent = {
                "schema_version": SCHEMA_VERSION,
                "event_type": event_type,
                "previous_event_sha256": self._last_hash,
                "payload": dict(payload),
            }
            encoded = _canonical_json(event)
            event["event_sha256"] = sha256(encoded).hexdigest()
            line = _canonical_json(event) + b"\n"
            descriptor = os.open(
                self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600
            )
            with os.fdopen(descriptor, "ab", closefd=True) as stream:
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            self._last_hash = str(event["event_sha256"])
            return event

    def read_events(self) -> tuple[LedgerEvent, ...]:
        """Read and verify every complete line, preserving extension fields."""
        if not self.path.exists():
            return ()
        content = self.path.read_bytes()
        if content and not content.endswith(b"\n"):
            raise LlmLedgerError("ledger ends with a truncated JSONL record")
        previous: str | None = None
        events: list[LedgerEvent] = []
        for line_number, raw_line in enumerate(content.splitlines(), start=1):
            try:
                event = json.loads(raw_line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise LlmLedgerError(
                    f"invalid JSONL event at line {line_number}"
                ) from error
            if not isinstance(event, dict):
                raise LlmLedgerError(
                    f"ledger event at line {line_number} is not an object"
                )
            _verify_event(event, previous, line_number)
            previous = str(event["event_sha256"])
            events.append(event)
        return tuple(events)


def _verify_event(event: LedgerEvent, previous: str | None, line_number: int) -> None:
    event_hash = event.get("event_sha256")
    if event.get("schema_version") != SCHEMA_VERSION:
        raise LlmLedgerError(f"unsupported ledger schema at line {line_number}")
    if event.get("previous_event_sha256") != previous:
        raise LlmLedgerError(f"broken ledger hash chain at line {line_number}")
    if not isinstance(event_hash, str) or len(event_hash) != 64:
        raise LlmLedgerError(f"invalid event hash at line {line_number}")
    unsigned = {key: value for key, value in event.items() if key != "event_sha256"}
    if sha256(_canonical_json(unsigned)).hexdigest() != event_hash:
        raise LlmLedgerError(f"event hash mismatch at line {line_number}")
    if not isinstance(event.get("event_type"), str) or not isinstance(
        event.get("payload"), dict
    ):
        raise LlmLedgerError(f"invalid event structure at line {line_number}")


def _canonical_json(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("ledger event must contain finite JSON values") from error


def _reject_sensitive_fields(value: object, path: str = "") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).lower().replace("-", "_")
            if normalized in {
                "authorization",
                "api_key",
                "access_token",
                "secret",
                "headers",
                "credentials",
            }:
                raise ValueError(
                    f"sensitive field is not allowed in ledger: {path}{key}"
                )
            _reject_sensitive_fields(item, f"{path}{key}.")
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_sensitive_fields(item, path)
