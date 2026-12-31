"""Read, write and discover .pof files.

Format: optional generated metadata and a ``# N m`` header, then one point
per line (m space-separated floats). Reading is delegated to the shared
canonical parser in :mod:`mohh.core.pof_format`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mohh.core.pof_format import PofMetadata, parse_pof, pof_bytes


@dataclass(frozen=True)
class PofFile:
    path: Path
    n_points: int
    n_obj: int
    points: NDArray[np.float64]
    metadata: PofMetadata | None = None

    @property
    def label(self) -> str:
        """Human-readable label derived from filename (without extension)."""
        return self.path.stem


def parse_pof_bytes(path: str | Path, content: bytes) -> PofFile:
    """Parse POF bytes while retaining their source path and metadata."""
    metadata, n_points, n_obj, rows = parse_pof(content)
    points = np.asarray(
        [[float(value) for value in row] for row in rows], dtype=np.float64
    )
    if points.shape != (n_points, n_obj):
        raise ValueError(f"Empty .pof file: {path}")
    return PofFile(
        path=Path(path),
        n_points=n_points,
        n_obj=n_obj,
        points=points,
        metadata=metadata,
    )


def read_pof(path: str | Path) -> PofFile:
    """Parse a single .pof file using the shared canonical format."""
    p = Path(path)
    return parse_pof_bytes(p, p.read_bytes())


def write_pof(path: Path, points: NDArray[np.float64], metadata: PofMetadata) -> None:
    """Write a canonical POF, creating its shared directory only on first use."""
    content = pof_bytes(points, metadata)
    try:
        path.write_bytes(content)
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def discover_pofs(root: str | Path, pattern: str = "*.pof") -> list[Path]:
    """Recursively find .pof files under *root* in semantic order."""
    from mohh.analysis.pof.ordering import sort_pofs

    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")
    return sort_pofs(list(root_path.rglob(pattern)))


def read_pof_directory(root: str | Path, pattern: str = "*.pof") -> list[PofFile]:
    """Read every .pof under *root*; skip unreadable files with a warning.

    Each skipped file is reported on ``stderr`` with its path and the error,
    so a partially readable directory never fails silently.
    """
    results: list[PofFile] = []
    for path in discover_pofs(root, pattern):
        try:
            results.append(read_pof(path))
        except (ValueError, OSError) as error:
            print(
                f"warning: skipping unreadable POF {path}: {error}",
                file=sys.stderr,
            )
    return results
