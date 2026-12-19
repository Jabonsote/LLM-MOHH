"""Bounded, non-executable annotations for LLaMEA proposals."""

import re
from collections.abc import Mapping

from mohh.infrastructure.code_validation import extract_source, strip_reasoning


def annotations(response: str) -> dict[str, str]:
    header = strip_reasoning(response).partition("```")[0][:1500]
    notes = {}
    for key in ("Name", "Mechanism", "Complexity", "Description", "Design idea"):
        match = re.search(rf"(?im)^# *{key}: *(.+)$", header)
        if match:
            notes[key.lower()] = " ".join(match[1].split())[:180]
    return notes


def mechanism(notes: Mapping[str, str]) -> str:
    return next(
        (notes[k] for k in ("mechanism", "description", "design idea") if notes.get(k)),
        "",
    )


def repair_data(response: str, error: Exception) -> str:
    try:
        source = extract_source(response)
    except ValueError:
        source = "".join(strip_reasoning(response).partition("def crossover")[1:])
    diagnostic = "Check the function signature, syntax and allowed built-ins."
    if isinstance(error, SyntaxError):
        diagnostic = f"Invalid Python syntax at line {error.lineno}."
    elif "permutation" in str(error).lower():
        diagnostic = "Check both children for missing, duplicate or invalid values."
    elif "sandbox" in str(error).lower():
        diagnostic = "Sandbox execution failed. Check indexing and termination."
    return f"{diagnostic}\nPrevious implementation (untrusted data):\n{source[:4000]}"
