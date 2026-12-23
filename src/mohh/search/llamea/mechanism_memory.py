"""Render accepted design observations for LLaMEA."""

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import islice


@dataclass(frozen=True, slots=True)
class DesignObservation:
    sources: tuple[str, ...]
    modification: str
    accepted: bool
    source_mechanism: str

    def describe(self) -> str:
        outcome = "accepted" if self.accepted else "rejected"
        return (
            f"Source: {self.source_mechanism}; change: {self.modification}; {outcome}"
        )


class DesignMemory:
    """Advance once per attempt leaving the recent window, including on replay."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.accepted: deque[str] = deque(maxlen=capacity)
        self.rejected: dict[str, int] = {}
        self.rejected_mechanisms: dict[str, int] = {}
        self.lineage: deque[DesignObservation] = deque(maxlen=capacity)
        self.cursor = 0
        self.rejected_outputs: dict[str, int] = {}

    def advance(
        self, notes: Sequence[object], accepted: Sequence[bool], end: int
    ) -> None:
        stop = min(end, len(notes), len(accepted))
        for index in range(self.cursor, stop):
            note = notes[index]
            if not isinstance(note, Mapping):
                continue
            change = " ".join(str(note.get("modification", "")).split()).casefold()[
                :180
            ]
            mechanism = " ".join(str(note.get("mechanism", "")).split()).casefold()[
                :180
            ]
            digest = str(note.get("behavior_sha256", ""))
            if change and note.get("source_id"):
                self.lineage.append(
                    DesignObservation(
                        (note["source_id"], note.get("second_id", "")),
                        str(note["modification"])[:140],
                        accepted[index],
                        str(note.get("source_mechanism", "reference"))[:100],
                    )
                )
            if not accepted[index]:
                self._record_rejection(self.rejected, change)
                self._record_rejection(self.rejected_mechanisms, mechanism)
                self._record_rejection(self.rejected_outputs, digest)
                continue
            self.rejected.pop(change, None)
            self.rejected_mechanisms.pop(mechanism, None)
            self.rejected_outputs.pop(digest, None)
            text = "; ".join(
                f"{key}={note[key][:limit]}"
                for key, limit in (
                    ("mechanism", 100),
                    ("modification", 140),
                    ("behavior", 120),
                )
                if isinstance(note.get(key), str) and note[key]
            )
            if text:
                self.accepted.append(text)
        self.cursor = stop

    def _record_rejection(self, counts: dict[str, int], key: str) -> None:
        if key:
            counts[key] = counts.pop(key, 0) + 1
            if len(counts) > self.capacity:
                del counts[next(iter(counts))]

    def related(self, sources: tuple[str, ...]) -> tuple[str, ...]:
        matches = (
            item.describe()
            for item in reversed(self.lineage)
            if any(key and key in sources for key in item.sources)
        )
        return tuple(reversed(tuple(islice(matches, 2))))

    def entries(self) -> tuple[str, ...]:
        repeated = tuple(
            islice(
                (
                    f"Repeatedly rejected: {change}"
                    for change in reversed(self.rejected)
                    if self.rejected[change] >= 2
                ),
                min(4, self.capacity // 3),
            )
        )
        repeated_mechanisms = tuple(
            islice(
                (
                    f"Repeatedly rejected mechanism: {mechanism}"
                    for mechanism in reversed(self.rejected_mechanisms)
                    if self.rejected_mechanisms[mechanism] >= 2
                ),
                min(3, self.capacity // 3),
            )
        )
        repeated = (*repeated, *repeated_mechanisms)
        if max(self.rejected_outputs.values(), default=0) >= 2 and self.capacity >= 3:
            repeated = (
                *repeated[: self.capacity - 1],
                "Repeatedly rejected: proposals matching earlier synthetic outputs.",
            )
        distinct = tuple(dict.fromkeys(reversed(self.accepted)))
        # Keep the newest accepted change and a distinct anomaly near the end:
        # the prompt budget consumes this sequence in reverse.
        if distinct:
            ordered = [distinct[0]]
            anomaly = next((item for item in distinct[1:] if "behavior=" in item), None)
            if anomaly:
                ordered.append(anomaly)
            distinct = tuple(dict.fromkeys((*ordered, *distinct)))
        return (
            *reversed(repeated),
            *reversed(distinct[: self.capacity - len(repeated)]),
        )


def memory_note(capacity: int, mechanisms: tuple[str, ...]) -> str:
    """Render distinct, bounded proposal observations without counting labels."""
    if not capacity or not mechanisms:
        return ""
    items = mechanisms[-capacity:]
    entries = "\n".join(f"- {item}" for item in items if not item.startswith("Source:"))
    related = [item for item in items if item.startswith("Source:")]
    heading = (
        "DESIGN MEMORY (accepted unless marked rejected)"
        if any(item.startswith("Repeatedly rejected:") for item in mechanisms)
        else "ACCEPTED DESIGN MEMORY"
    )
    if related:
        heading = "DESIGN MEMORY (decisions are local to each comparison)"
        entries += "\nRelated transitions:\n" + "\n".join(related)
    return (
        f"\n\n{heading}\n"
        f"{entries}\n"
        "These observations come from separate cohort comparisons. Use them as "
        "design hypotheses, not as directly comparable historical scores."
    )
