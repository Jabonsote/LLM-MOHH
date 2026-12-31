"""Canonical ``.pof`` format shared by every generator and the archive.

A POF is a canonical front file: a ``# N M`` header, then one row per point
in ``1.6e`` scientific notation. MOHH metadata lives in a sibling JSON file.
Generators, final evaluation and analysis share this numeric format.

The parsed ``(N, M)`` header is retained for compatibility with
``MOHH-Specialized-Operators`` and parsers of external ``.pof`` files. Here
``N`` remains the number of front points, while the table-only population
size (``population_size``) is carried explicitly in the metadata and is never
inferred from the point count.

``pof_zip`` bundles named POF entries into a deterministic ZIP (sorted names,
fixed timestamps): the same fronts always produce the same bytes, which keeps
the archive content-addressed and reproducible.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

#: Fixed member timestamp so the archive is reproducible byte for byte.
_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


@dataclass(frozen=True)
class PofMetadata:
    """Explicit coordinates of one generated front.

    ``population_size`` is the MOEA population (the reference table's ``N``),
    which is deliberately distinct from the number of surviving points in a
    POF. The remaining fields distinguish one publication from another without
    parsing its filename.
    """

    mop: str
    n_obj: int
    population_size: int
    moea: str
    run_id: str = ""
    frame_id: str = ""
    budget_id: str = ""
    candidate_id: str = ""
    configuration_id: str = "default"
    coordinate_space: str = "raw"
    artifact_kind: str = "run"
    selection_indicator: str = ""

    def __post_init__(self) -> None:
        text_fields = (
            "mop",
            "moea",
            "run_id",
            "frame_id",
            "budget_id",
            "candidate_id",
            "configuration_id",
            "coordinate_space",
            "artifact_kind",
        )
        for name in text_fields:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"POF metadata {name} must be a nonempty string")
        for name in ("n_obj", "population_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"POF metadata {name} must be a positive integer")
        if self.coordinate_space not in {"raw", "normalized"}:
            raise ValueError("POF coordinate_space must be 'raw' or 'normalized'")
        if self.artifact_kind not in {"run", "median", "consolidated"}:
            raise ValueError("POF artifact_kind is not supported")
        if self.artifact_kind == "median" and not self.selection_indicator:
            raise ValueError("median POF metadata needs selection_indicator")
        if self.artifact_kind != "median" and self.selection_indicator:
            raise ValueError("selection_indicator is only valid for median POFs")

    def to_comment(self) -> str:
        """Render legacy embedded metadata for backward-compatible reading."""
        payload = ",".join(
            (
                f"mop={self.mop}",
                f"m={self.n_obj}",
                f"N={self.population_size}",
                f"moea={self.moea}",
                f"run={self.run_id}",
                f"frame={self.frame_id}",
                f"budget={self.budget_id}",
                f"candidate={self.candidate_id}",
                f"configuration={self.configuration_id}",
                f"space={self.coordinate_space}",
                f"artifact={self.artifact_kind}",
                f"selection={self.selection_indicator}",
            )
        )
        return f"# mohh-pof {payload}"

    def to_json(self) -> bytes:
        """Serialize metadata as a deterministic JSON sidecar."""
        from dataclasses import asdict

        return (json.dumps(asdict(self), sort_keys=True, indent=2) + "\n").encode()

    @classmethod
    def from_json(cls, content: bytes) -> PofMetadata:
        """Parse and validate a metadata sidecar."""
        try:
            value = json.loads(content)
            if not isinstance(value, dict):
                raise ValueError
            return cls(**value)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("POF metadata JSON is invalid") from error


def pof_bytes(front: NDArray[np.float64]) -> bytes:
    """Render a plain POF containing only its header and objective rows."""
    points = np.asarray(front, dtype=np.float64)
    if points.ndim != 2:
        raise ValueError("POF front must be a matrix")
    if not np.isfinite(points).all():
        raise ValueError("POF front must be finite")
    n, m = points.shape
    rows = [" ".join(f"{num:1.6e}" for num in row) for row in points]
    return ("\n".join([f"# {n} {m}", *rows]) + "\n").encode("utf-8")


def pof_rows(content: bytes) -> tuple[int, int, tuple[tuple[str, ...], ...]]:
    """Parse a POF header and its numeric rows, validating the declared shape."""
    _, n, m, rows = parse_pof(content)
    return n, m, rows


def pof_metadata(content: bytes) -> PofMetadata | None:
    """Read metadata embedded in a legacy POF, if present.

    New POFs keep metadata in an adjacent JSON sidecar.
    """
    metadata, _, _, _ = parse_pof(content)
    return metadata


def _leading_metadata(lines: list[str]) -> tuple[PofMetadata | None, int]:
    metadata: PofMetadata | None = None
    index = 0
    while index < len(lines) and lines[index].strip().startswith("# mohh-pof"):
        if metadata is not None:
            raise ValueError("POF content has duplicate metadata")
        metadata = _parse_metadata(lines[index].strip())
        index += 1
    return metadata, index


def parse_pof(
    content: bytes,
) -> tuple[PofMetadata | None, int, int, tuple[tuple[str, ...], ...]]:
    try:
        lines = content.decode("utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError("POF content is not UTF-8") from error
    if not lines:
        raise ValueError("POF content is empty")
    metadata, index = _leading_metadata(lines)
    if index >= len(lines):
        raise ValueError("POF header must be '# N M'")
    header = lines[index].split()
    if len(header) != 3 or header[0] != "#":
        raise ValueError("POF header must be '# N M'")
    try:
        n = int(header[1])
        m = int(header[2])
    except ValueError as error:
        raise ValueError("POF header counts are invalid") from error
    if n < 0 or m <= 0:
        raise ValueError("POF header counts are invalid")
    rows = tuple(tuple(line.split()) for line in lines[index + 1 :])
    if len(rows) != n:
        raise ValueError("POF row count does not match the header")
    if any(len(row) != m for row in rows):
        raise ValueError("POF row objective count is invalid")
    if metadata is not None and metadata.n_obj != m:
        raise ValueError("POF metadata objective count does not match the header")
    return metadata, n, m, rows


def _parse_metadata(comment: str) -> PofMetadata:
    parts = comment.split(maxsplit=2)
    if len(parts) != 3 or parts[0] != "#" or parts[1] != "mohh-pof":
        raise ValueError("POF metadata is invalid")
    fields: dict[str, str] = {}
    for part in parts[2].split(","):
        key, separator, value = part.partition("=")
        if not separator or key in fields or (not value and key != "selection"):
            raise ValueError("POF metadata is invalid")
        fields[key] = value
    legacy_fields = {"mop", "m", "N", "moea", "run", "frame", "budget", "candidate"}
    current_fields = {*legacy_fields, "configuration"}
    extended_fields = {*current_fields, "space", "artifact", "selection"}
    if set(fields) not in (legacy_fields, current_fields, extended_fields):
        raise ValueError("POF metadata is invalid")
    try:
        return PofMetadata(
            mop=fields["mop"],
            n_obj=int(fields["m"]),
            population_size=int(fields["N"]),
            moea=fields["moea"],
            run_id=fields["run"],
            frame_id=fields["frame"],
            budget_id=fields["budget"],
            candidate_id=fields["candidate"],
            configuration_id=fields.get("configuration", "default"),
            coordinate_space=fields.get("space", "raw"),
            artifact_kind=fields.get("artifact", "run"),
            selection_indicator=fields.get("selection", ""),
        )
    except ValueError as error:
        raise ValueError("POF metadata is invalid") from error


def pof_points(content: bytes) -> NDArray[np.float64]:
    """Decode a POF into a (N, M) float matrix."""
    _, _, rows = parse_pof(content)[1:]
    return np.asarray(
        [[float(value) for value in row] for row in rows], dtype=np.float64
    )


def pof_from_problem(
    problem: object,
    solutions: NDArray[Any],
) -> bytes:
    """Build a POF from any problem's objective matrix, independent of its type.

    Only the generic ``Problem`` contract is used: ``solutions`` is a matrix of
    decision rows and ``problem.evaluate`` returns one objective row per
    solution. The row dtype is preserved, so permutation, binary and real
    problems all produce the same POF format without extra code.
    """
    evaluate = getattr(problem, "evaluate", None)
    if not callable(evaluate):
        raise TypeError("pof_from_problem requires a Problem")
    rows = np.asarray(solutions)
    if rows.ndim != 2:
        raise ValueError("solutions must be a matrix")
    objectives = np.vstack(
        [np.asarray(evaluate(row), dtype=np.float64) for row in rows]
    )
    return pof_bytes(objectives)


def pof_zip(entries: Mapping[str, bytes] | Sequence[tuple[str, bytes]]) -> bytes:
    """Bundle POFs and ``.pof.json`` sidecars into a deterministic ZIP archive.

    Member names are sorted and timestamps are fixed, so identical fronts give
    identical bytes. POFs and matching metadata sidecars are validated.
    """
    items = entries.items() if isinstance(entries, Mapping) else entries
    named = sorted((str(name), content) for name, content in items)
    if not named:
        raise ValueError("POF archive needs at least one member")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in named:
            if name.endswith(".pof"):
                pof_rows(content)
            elif name.endswith(".pof.json"):
                PofMetadata.from_json(content)
            else:
                raise ValueError(
                    f"POF archive member must be .pof or .pof.json: {name}"
                )
            info = zipfile.ZipInfo(name, date_time=_ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    return buffer.getvalue()


def read_pof_zip(content: bytes) -> dict[str, bytes]:
    """Read every POF member of an archive produced by ``pof_zip``."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        return {
            name: archive.read(name)
            for name in sorted(archive.namelist())
            if name.endswith(".pof")
        }
