"""Small buffered JSONL event log for reproducible experiment artifacts."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mohh.core.storage import write_new_text


@dataclass(frozen=True)
class ScientificEvent:
    """Schema-versioned event envelope with JSON-compatible data."""

    event_id: str
    event_type: str
    sequence: int
    experiment_id: str
    run_id: str
    data: dict[str, Any]
    schema_version: int = 1


class EventLog:
    """Collect events in memory and publish one immutable JSONL artifact."""

    def __init__(self, experiment_id: str, run_id: str) -> None:
        if not experiment_id or not run_id:
            raise ValueError("experiment_id and run_id are required")
        self._experiment_id = experiment_id
        self._run_id = run_id
        self._events: list[ScientificEvent] = []

    def append(self, event_type: str, event_id: str, data: dict[str, Any]) -> None:
        if not event_type or not event_id:
            raise ValueError("event type and id are required")
        copied = dict(data)
        try:
            json.dumps(copied)
        except (TypeError, ValueError) as error:
            raise ValueError("event data must be JSON-compatible") from error
        self._events.append(
            ScientificEvent(
                event_id,
                event_type,
                len(self._events),
                self._experiment_id,
                self._run_id,
                copied,
            )
        )

    def snapshot(self) -> tuple[ScientificEvent, ...]:
        return tuple(self._events)

    def publish(self, path: Path) -> None:
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = "".join(
            json.dumps(asdict(event), sort_keys=True) + "\n" for event in self._events
        )
        write_new_text(path, content)
