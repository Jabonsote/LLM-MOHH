"""Recent-mechanism memory for LLaMEA prompts.

The memory is a bounded, process-local record of the last proposed operator
families, injected into the prompt renderer so the model avoids repeating the
same mechanism. It is deliberately not part of the resumable search state: the
state already keeps the full family history and a resumed run can refill the
short memory from it.

Reference: N. van Stein, T. Bäck, "LLaMEA: A Large Language Model Evolutionary
Algorithm for Automatically Generating Metaheuristics", IEEE TEVC 2025
(https://arxiv.org/abs/2405.20132) -- the prompt lists previously generated
algorithms to discourage duplicates.
"""

from __future__ import annotations

from collections import deque

_MEMORY: dict[int, deque[str]] = {}


def reset(capacity: int) -> None:
    """Start a fresh memory holding at most ``capacity`` mechanisms."""
    if type(capacity) is not int or capacity < 0:
        raise ValueError("operator memory capacity must be a non-negative integer")
    _MEMORY[capacity] = deque(maxlen=capacity or 1)


def remember(capacity: int, family: str) -> None:
    """Record one proposed mechanism for the given capacity."""
    if capacity < 1:
        return
    memory = _MEMORY.setdefault(capacity, deque(maxlen=capacity))
    memory.append(family)


def recent(capacity: int) -> tuple[str, ...]:
    """Return the most recent mechanisms, oldest first."""
    if capacity < 1:
        return ()
    return tuple(_MEMORY.get(capacity, ()))


def memory_note(capacity: int) -> str:
    """Render the memory as a short prompt section (empty when inactive)."""
    mechanisms = recent(capacity)
    if not mechanisms:
        return ""
    listed = ", ".join(mechanisms)
    return (
        f"\n\nRecently proposed mechanisms (avoid repeating them): {listed}. "
        "Use a different combination of order, position, adjacency or cycle ideas."
    )
