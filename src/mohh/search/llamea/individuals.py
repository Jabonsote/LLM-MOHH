"""Formatted identity and record of each evaluated individual.

Individuals are named by creation order inside their generation::

    gen-0000/ind-0000      initial operator (generation zero)
    gen-0001/ind-0001      first proposal of the first iteration
    gen-0001/ind-0002      second proposal of the first iteration

The name is stable for a given run and is stored with the generation, the
acceptance decision and the operator identities so individuals can be
grouped by generation later. Nothing here analyzes the data.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class IndividualRecord:
    """One evaluated individual with its generation-scoped name."""

    name: str
    generation: int
    index: int
    artifact_sha256: str
    source_sha256: str
    accepted: bool
    score: float
    parent: str

    def to_payload(self) -> dict[str, object]:
        return {
            "name": self.name,
            "generation": self.generation,
            "index": self.index,
            "artifact_sha256": self.artifact_sha256,
            "source_sha256": self.source_sha256,
            "accepted": self.accepted,
            "score": self.score,
            "parent": self.parent,
        }


def individual_name(generation: int, index: int) -> str:
    """Return the formatted name of the ``index``-th individual of a generation."""
    if type(generation) is not int or generation < 0:
        raise ValueError("generation must be a non-negative integer")
    if type(index) is not int or index < 0:
        raise ValueError("individual index must be a non-negative integer")
    return f"gen-{generation:04d}/ind-{index:04d}"


def individual_records(
    initial_id: str,
    initial_artifact: str,
    initial_source: str,
    initial_score: float,
    proposals: tuple[object, ...],
    scores: tuple[float, ...],
    accepted: tuple[bool, ...],
) -> tuple[IndividualRecord, ...]:
    """Build the ordered records of the initial individual and every proposal."""
    records = [
        IndividualRecord(
            individual_name(0, 0),
            0,
            0,
            initial_artifact,
            initial_source,
            True,
            initial_score,
            "",
        )
    ]
    incumbent_id = initial_id
    for offset, (proposal, score, was_accepted) in enumerate(
        zip(proposals, scores[1:], accepted, strict=True), start=1
    ):
        artifact = getattr(proposal, "artifact_sha256", "")
        source = getattr(proposal, "source_sha256", "")
        records.append(
            IndividualRecord(
                individual_name(offset, offset),
                offset,
                offset,
                str(artifact),
                str(source),
                bool(was_accepted),
                float(score),
                incumbent_id,
            )
        )
        if was_accepted:
            incumbent_id = individual_name(offset, offset)
    return tuple(records)


def records_payload(records: tuple[IndividualRecord, ...]) -> dict[str, object]:
    """Return the JSON-compatible document for an individuals file."""
    return {
        "schema": "llamea-individuals-1",
        "naming": "gen-<generation:04d>/ind-<index:04d>",
        "individuals": [record.to_payload() for record in records],
    }


def group_by_generation(
    records: tuple[IndividualRecord, ...],
) -> Mapping[int, tuple[IndividualRecord, ...]]:
    """Group records by generation, preserving creation order."""
    groups: dict[int, list[IndividualRecord]] = {}
    for record in records:
        groups.setdefault(record.generation, []).append(record)
    return {generation: tuple(items) for generation, items in sorted(groups.items())}
