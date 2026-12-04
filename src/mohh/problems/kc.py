"""Reader for Knowles--Corne mQAP text instances."""

import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mohh.problems.mqap import MQAP

_HEADER = re.compile(
    r"^facilities\s*[:=]\s*(\d+)\s+objectives\s*[:=]\s*(\d+)"
    r"(?:\s+[A-Za-z][A-Za-z0-9_]*(?:\s+[A-Za-z][A-Za-z0-9_]*)?"
    r"\s*[:=]\s*\S+)*$"
)


def load_kc(path: Path) -> MQAP:
    """Load one KC text file into the dependency-free mQAP domain object."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    header_index, header = _first_nonempty_line(lines)
    match = _HEADER.fullmatch(header)
    if match is None:
        raise ValueError(f"KC header not found: {path}")
    n, objectives = (int(value) for value in match.groups())
    if n < 1 or objectives < 1:
        raise ValueError("KC header dimensions must be positive")
    values = _matrix_values(lines[header_index + 1 :], n, objectives)
    distance = values[: n * n].reshape(n, n)
    flows = values[n * n :].reshape(objectives, n, n)
    return MQAP(distance, flows)


def _matrix_values(lines: list[str], n: int, objectives: int) -> NDArray[np.int64]:
    rows: list[list[int]] = []
    for line in lines:
        if not line.strip():
            continue
        tokens = line.split()
        if len(tokens) != n or any(not _is_integer(token) for token in tokens):
            raise ValueError("KC matrix row has an invalid width or value")
        rows.append([int(token) for token in tokens])
    expected_rows = n * (objectives + 1)
    if len(rows) != expected_rows:
        raise ValueError(
            f"KC instance has {len(rows)} matrix rows; expected {expected_rows}"
        )
    return np.asarray(rows, dtype=np.int64).reshape(-1)


def _first_nonempty_line(lines: list[str]) -> tuple[int, str]:
    for index, line in enumerate(lines):
        if line.strip():
            return index, line.strip()
    raise ValueError("KC file is empty")


def _is_integer(token: str) -> bool:
    return bool(re.fullmatch(r"[+-]?\d+", token))
