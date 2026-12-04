"""Adapters from mapper observations to the versioned event log."""

from dataclasses import asdict

from mohh.grammar.observability import MappingEvent
from mohh.telemetry.events import EventLog


def record_mapping_event(
    log: EventLog, event: MappingEvent, *, mapping_id: str
) -> None:
    """Persist one mapper event without changing the mapper execution."""
    log.append(
        event.kind,
        f"{mapping_id}:{event.step}:{event.kind}",
        {key: value for key, value in asdict(event).items() if value is not None},
    )
