"""Morales-compatible POF fronts and offline verification for final frames."""

import hashlib

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.final import FinalFrameResult, FinalMedianFront


def pof_bytes(front: NDArray[np.float64]) -> bytes:
    """Render one front exactly as Morales writes a `.pof` file."""
    points = np.asarray(front, dtype=np.float64)
    if points.ndim != 2:
        raise ValueError("POF front must be a matrix")
    if not np.isfinite(points).all():
        raise ValueError("POF front must be finite")
    n, m = points.shape
    rows = [" ".join(f"{num:1.6e}" for num in row) for row in points]
    return ("\n".join([f"# {n} {m}", *rows]) + "\n").encode("utf-8")


def pof_rows(content: bytes) -> tuple[int, int, tuple[tuple[str, ...], ...]]:
    """Parse the header and numeric rows of a Morales-compatible POF file."""
    try:
        lines = content.decode("utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError("POF content is not UTF-8") from error
    if not lines:
        raise ValueError("POF content is empty")
    header = lines[0].split()
    if len(header) != 3 or header[0] != "#":
        raise ValueError("POF header must be '# N M'")
    try:
        n = int(header[1])
        m = int(header[2])
    except ValueError as error:
        raise ValueError("POF header counts are invalid") from error
    rows = tuple(tuple(line.split()) for line in lines[1:])
    if len(rows) != n:
        raise ValueError("POF row count does not match the header")
    if any(len(row) != m for row in rows):
        raise ValueError("POF row objective count is invalid")
    return n, m, rows


def final_pof_artifacts(frame: FinalFrameResult) -> tuple[tuple[str, bytes], ...]:
    """Build raw and normalized POF files for one final frame snapshot."""
    budget_hash = hashlib.sha256(frame.budget_id.encode()).hexdigest()[:12]
    artifacts = []
    for instance_id, front in sorted(frame.consolidated_fronts.items()):
        prefix = (
            f"{artifact_component(frame.frame_id)}-{budget_hash}-"
            f"{artifact_component(instance_id)}"
        )
        normalized = frame.normalized_consolidated_fronts[instance_id]
        artifacts.append((f"{prefix}.pof", pof_bytes(front)))
        artifacts.append((f"{prefix}_norm.pof", pof_bytes(normalized)))
    for median in sorted(frame.median_fronts, key=_median_sort):
        prefix = _median_prefix(frame, budget_hash, median)
        artifacts.append((f"{prefix}.pof", pof_bytes(median.raw_front)))
        artifacts.append((f"{prefix}_norm.pof", pof_bytes(median.normalized_front)))
    return tuple(artifacts)


def artifact_component(value: str) -> str:
    """Return a safe artifact-name component for arbitrary identities."""
    return "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in value)


def _median_sort(median: FinalMedianFront) -> tuple[str, str, str, int]:
    return (
        median.instance_id,
        median.candidate_id,
        median.evaluator_moea_id,
        median.repetition,
    )


def _median_prefix(
    frame: FinalFrameResult, budget_hash: str, median: FinalMedianFront
) -> str:
    return (
        f"{artifact_component(frame.frame_id)}-{budget_hash}-"
        f"{artifact_component(median.instance_id)}-median-"
        f"{artifact_component(median.candidate_id)}-"
        f"{artifact_component(median.evaluator_moea_id)}-{median.repetition}"
    )
