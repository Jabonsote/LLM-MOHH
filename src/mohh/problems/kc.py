"""Reader for Knowles--Corne mQAP text instances."""

import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mohh.problems.mqap import MQAP

_HEADER = re.compile(r"facilities\s*[:=]\s*(\d+)\s+objectives\s*[:=]\s*(\d+)")


def load_kc(path: Path) -> MQAP:
    """Load one KC text file into the dependency-free mQAP domain object."""
    text = path.read_text(encoding="utf-8")
    match = _HEADER.search(text)
    if match is None:
        raise ValueError(f"KC header not found: {path}")
    n, objectives = (int(value) for value in match.groups())
    values = _matrix_values(text, n, objectives)
    distance = values[: n * n].reshape(n, n)
    flows = values[n * n :].reshape(objectives, n, n)
    return MQAP(distance, flows)


def _matrix_values(text: str, n: int, objectives: int) -> NDArray[np.int64]:
    tokens = [token for token in text.split() if _is_number(token)]
    required = n * n * (objectives + 1)
    if len(tokens) < required:
        raise ValueError(f"KC instance is truncated: expected {required} values")
    return np.asarray(tokens[-required:], dtype=np.int64)


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True
