"""Reader for Knowles--Corne mQAP text instances."""

import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mohh.problems.mqap import MQAP

_HEADER = re.compile(
    r"^facilities\s*[:=]\s*(\d+)\s+objectives\s*[:=]\s*(\d+)"
    r"(?:\s+[A-Za-z][A-Za-z0-9_]*(?:\s+[A-Za-z][A-Za-z0-9_]*)?\s*[:=]?\s*"
    r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)*$"
)
_OBJECTIVE_MARKER = re.compile(r"^k\s*=\s*(\d+)$")
_TRAILING_METADATA = re.compile(
    r"^(?:fd\d+|dd)\s*=\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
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
    content = [line.strip() for line in lines if line.strip()]
    rows: list[list[int]] = []
    cursor = _read_matrix(content, 0, n, "distance", rows)
    marker_mode: bool | None = None
    for objective in range(objectives):
        cursor, marker_mode = _read_objective_marker(
            content, cursor, objective, marker_mode
        )
        cursor = _read_matrix(content, cursor, n, f"flow objective {objective}", rows)
    if any(not _TRAILING_METADATA.fullmatch(line) for line in content[cursor:]):
        raise ValueError("KC instance contains unexpected data after its matrices")
    expected_rows = n * (objectives + 1)
    if len(rows) != expected_rows:
        raise ValueError("KC instance does not contain the expected matrix rows")
    return np.asarray(rows, dtype=np.int64).reshape(-1)


def _read_objective_marker(
    lines: list[str], cursor: int, objective: int, marker_mode: bool | None
) -> tuple[int, bool]:
    match = _OBJECTIVE_MARKER.fullmatch(lines[cursor]) if cursor < len(lines) else None
    if match is None:
        if marker_mode:
            raise ValueError(f"KC flow objective {objective} is missing its marker")
        return cursor, False if marker_mode is None else marker_mode
    if marker_mode is False:
        raise ValueError("KC instance mixes marked and unmarked objective matrices")
    if int(match.group(1)) != objective:
        raise ValueError(f"KC objective marker must be k={objective}")
    return cursor + 1, True


def _read_matrix(
    lines: list[str], cursor: int, width: int, label: str, rows: list[list[int]]
) -> int:
    for _ in range(width):
        if cursor >= len(lines):
            raise ValueError(f"KC {label} matrix is truncated")
        tokens = lines[cursor].split()
        if len(tokens) != width or any(not _is_integer(token) for token in tokens):
            raise ValueError(f"KC {label} matrix row has an invalid width or value")
        rows.append([int(token) for token in tokens])
        cursor += 1
    return cursor


def _first_nonempty_line(lines: list[str]) -> tuple[int, str]:
    for index, line in enumerate(lines):
        if line.strip():
            return index, line.strip()
    raise ValueError("KC file is empty")


def _is_integer(token: str) -> bool:
    return bool(re.fullmatch(r"[+-]?\d+", token))
