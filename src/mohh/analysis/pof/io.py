"""Read and discover .pof files.

Format: optional header ``# N m`` then one point per line (m space-separated floats).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PofFile:
    path: Path
    n_points: int
    n_obj: int
    points: NDArray[np.float64]

    @property
    def label(self) -> str:
        """Human-readable label derived from filename (without extension)."""
        return self.path.stem


def read_pof(path: str | Path) -> PofFile:
    """Parse a single .pof file."""
    p = Path(path)
    lines = p.read_text().strip().splitlines()
    n_points = 0
    n_obj = 0
    rows: list[list[float]] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line.lstrip("#").split()
            if len(parts) >= 2:
                n_points, n_obj = int(parts[0]), int(parts[1])
            continue
        vals = [float(x) for x in line.split()]
        rows.append(vals)
    if not rows:
        raise ValueError(f"Empty .pof file: {p}")
    points = np.asarray(rows, dtype=np.float64)
    if n_obj == 0:
        n_obj = points.shape[1]
    if n_points == 0:
        n_points = points.shape[0]
    return PofFile(path=p, n_points=n_points, n_obj=n_obj, points=points)


def discover_pofs(root: str | Path, pattern: str = "*.pof") -> list[Path]:
    """Recursively find .pof files under *root* in semantic order."""
    from mohh.analysis.pof.ordering import sort_pofs

    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")
    return sort_pofs(list(root_path.rglob(pattern)))


def read_pof_directory(root: str | Path, pattern: str = "*.pof") -> list[PofFile]:
    """Read every .pof under *root*; skip unreadable files with a warning."""
    results: list[PofFile] = []
    for path in discover_pofs(root, pattern):
        try:
            results.append(read_pof(path))
        except (ValueError, OSError):
            continue
    return results
