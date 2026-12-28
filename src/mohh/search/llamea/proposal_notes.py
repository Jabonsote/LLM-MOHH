"""Non-executable annotations for LLaMEA proposals."""

import re
from collections.abc import Mapping

from mohh.infrastructure.code_validation import extract_source, strip_reasoning


def annotations(response: str) -> dict[str, str]:
    header = strip_reasoning(response).partition("```")[0]
    header = re.split(r"(?im)^[ \t]*#?[ \t]*Code[ \t]*:|^def crossover\(", header, 1)[0]
    notes: dict[str, str] = {}
    headings = list(
        re.finditer(
            r"(?im)^#\s*(Name|Mechanism|Modification|Description|Design idea)\s*:\s*",
            header,
        )
    )
    for index, match in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(header)
        raw = header[match.end() : end]
        value = " ".join(
            re.sub(r"^\s*#\s?", "", line).strip() for line in raw.splitlines()
        ).strip()
        if value:
            notes.setdefault(match[1].lower(), value)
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
    diagnostic = (
        "The response format or implementation was not accepted. Return exactly "
        "the four required headers followed by the complete Python code block. "
        "Check the required function "
        "signature, two independent valid permutation children, parent immutability, "
        "termination and use of permitted built-ins."
    )
    if isinstance(error, SyntaxError):
        diagnostic = f"Invalid Python syntax at line {error.lineno}."
    elif "cannot import modules" in str(error).lower():
        diagnostic = (
            "Imports are forbidden. Remove every import/from statement and use "
            "only Python built-ins; derive any randomness from random_seed."
        )
    elif "crossover signature must be" in str(error).lower():
        diagnostic = (
            "Use exactly def crossover(parent_a, parent_b, random_seed): with no "
            "defaults or annotations."
        )
    elif "sandbox execution failed" in str(error).lower():
        diagnostic = (
            f"{error}. Correct the reported runtime error; every loop must make "
            "progress and terminate for n=2, small n and n=100."
        )
    elif str(error).startswith("sandbox crossover must return two valid permutations"):
        diagnostic = (
            f"{error}. Reserve each value once and fill only empty "
            "slots with unused values."
        )
    elif "permutation" in str(error).lower():
        diagnostic = "Check both children for missing, duplicate or invalid values."
    elif "sandbox" in str(error).lower():
        diagnostic = "Sandbox execution failed. Check indexing and termination."
    return f"{diagnostic}\nPrevious implementation (untrusted data):\n{source}"
