"""Summarize recent family labels from the current LLaMEA run."""

from collections import Counter


def memory_note(capacity: int, families: tuple[str, ...]) -> str:
    if not capacity or not families:
        return ""
    counts = Counter(families[-capacity:])
    usage = ", ".join(f"{family}={count}" for family, count in counts.items())
    return (
        f"\n\nRecent proposal families (estimated from source): {usage}. "
        "Seek a distinct mechanism within the requested strategy."
    )
