"""Render accepted design observations for LLaMEA."""

from collections import deque
from collections.abc import Mapping, Sequence
from itertools import islice


class DesignMemory:
    """Advance once per attempt leaving the recent window, including on replay."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.accepted: deque[str] = deque(maxlen=capacity)
        self.rejected: dict[str, int] = {}
        self.cursor = 0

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
            if not accepted[index]:
                if change:
                    self.rejected[change] = self.rejected.pop(change, 0) + 1
                    if len(self.rejected) > self.capacity:
                        del self.rejected[next(iter(self.rejected))]
                continue
            self.rejected.pop(change, None)
            text = "; ".join(
                f"{key}={note[key]}"
                for key in ("mechanism", "modification", "behavior")
                if isinstance(note.get(key), str) and note[key]
            )
            if text:
                self.accepted.append(text)
        self.cursor = stop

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
        distinct = tuple(dict.fromkeys(reversed(self.accepted)))
        return (
            *reversed(repeated),
            *reversed(distinct[: self.capacity - len(repeated)]),
        )


def memory_note(capacity: int, mechanisms: tuple[str, ...]) -> str:
    """Render distinct, bounded proposal observations without counting labels."""
    if not capacity or not mechanisms:
        return ""
    entries = "\n".join(f"- {item[:360]}" for item in mechanisms[-capacity:])
    heading = (
        "DESIGN MEMORY (accepted unless marked rejected)"
        if any(item.startswith("Repeatedly rejected:") for item in mechanisms)
        else "ACCEPTED DESIGN MEMORY"
    )
    return (
        f"\n\n{heading}\n"
        f"{entries}\n"
        "These observations come from separate cohort comparisons. Use them as "
        "design hypotheses, not as directly comparable historical scores."
    )
