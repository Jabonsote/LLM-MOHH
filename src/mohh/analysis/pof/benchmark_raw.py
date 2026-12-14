"""Strict raw-front protocol compatible with ``moeas-BenchMarkApp``.

This module is deliberately separate from the normalized final protocol.  It
evaluates only run POFs in raw objective coordinates, uses one HV reference
per ``(MOP, m, N)`` scenario, and computes raw Riesz energy independently.
The input contract is intentionally strict so a recursive directory scan
cannot silently count normalized or median artifacts as repetitions.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from mohh.analysis.pof.hypervolume import compute_hv, compute_hv_reference
from mohh.analysis.pof.indicator_results import IndicatorResult
from mohh.analysis.pof.io import PofFile, read_pof_directory
from mohh.analysis.pof.performance_table import IndicatorRun
from mohh.analysis.pof.report_tables import (
    build_performance_tables,
    write_global_rank_reports,
    write_performance_tables,
)
from mohh.analysis.pof.riesz_indicators import compute_riesz_energy
from mohh.analysis.pof.scenarios import ScenarioKey, scenario_key
from mohh.core.pof_format import PofMetadata, pof_bytes

PROTOCOL_ID = "moeas_benchmark_raw_v1"
EXPECTED_REPETITIONS = tuple(range(31))
INDICATORS = ("HV", "Riesz")


@dataclass(frozen=True)
class BenchmarkRawRecord:
    """One raw run and its two independent indicator values."""

    pof: PofFile
    result: IndicatorResult


@dataclass(frozen=True)
class BenchmarkRawMedian:
    """Indicator-specific median selected from raw run values."""

    indicator: str
    pof: PofFile
    value: float
    repetition: int


def validate_raw_inputs(  # noqa: C901
    pofs: Iterable[PofFile],
    *,
    expected_repetitions: tuple[int, ...] = EXPECTED_REPETITIONS,
) -> list[PofFile]:
    """Validate raw run identity and exactly one occurrence of each repetition."""
    items = list(pofs)
    expected = set(expected_repetitions)
    if len(expected) != len(expected_repetitions):
        raise ValueError("expected repetitions must be unique")
    groups: dict[
        tuple[ScenarioKey, str, str, str], dict[int, PofFile]
    ] = defaultdict(dict)
    for pof in items:
        metadata = pof.metadata
        if metadata is None:
            raise ValueError(f"raw benchmark POF lacks metadata: {pof.path}")
        if metadata.coordinate_space != "raw":
            raise ValueError(
                f"raw benchmark accepts only coordinate_space='raw': {pof.path}"
            )
        if metadata.artifact_kind != "run" or metadata.selection_indicator:
            raise ValueError(f"raw benchmark accepts only run POFs: {pof.path}")
        key = (
            scenario_key(pof),
            metadata.moea,
            metadata.candidate_id,
            metadata.configuration_id,
        )
        try:
            repetition = int(metadata.run_id)
        except ValueError as error:
            raise ValueError(f"run_id must be an integer: {pof.path}") from error
        if repetition in groups[key]:
            raise ValueError(f"duplicate repetition {repetition} in {key}")
        groups[key][repetition] = pof
    if not groups:
        raise ValueError("raw benchmark input is empty")
    for key, repetitions in groups.items():
        observed = set(repetitions)
        if observed != expected:
            missing = sorted(expected - observed)
            extra = sorted(observed - expected)
            raise ValueError(
                f"expected exactly {len(expected)} repetitions for {key}; "
                f"missing={missing}, extra={extra}"
            )
    return items


def _scenario_reference(pofs: list[PofFile]) -> dict[ScenarioKey, np.ndarray]:
    grouped: dict[ScenarioKey, list[np.ndarray]] = defaultdict(list)
    for pof in pofs:
        key = scenario_key(pof)
        if key is None:
            raise ValueError(f"raw benchmark POF lacks scenario metadata: {pof.path}")
        grouped[key].append(np.asarray(pof.points, dtype=np.float64))
    return {
        key: compute_hv_reference(np.vstack(points), hv_modo="nadir_x1.1")
        for key, points in grouped.items()
    }


def evaluate_raw(
    pofs: Iterable[PofFile],
    *,
    riesz_s: float = 2.0,
    riesz_distance: str = "euclidean",
    expected_repetitions: tuple[int, ...] = EXPECTED_REPETITIONS,
) -> tuple[list[BenchmarkRawRecord], dict[ScenarioKey, np.ndarray]]:
    """Evaluate a complete raw benchmark sample without normalization."""
    items = validate_raw_inputs(pofs, expected_repetitions=expected_repetitions)
    references = _scenario_reference(items)
    records: list[BenchmarkRawRecord] = []
    for pof in items:
        key = scenario_key(pof)
        assert key is not None
        reference = references[key]
        hv = compute_hv(pof.points, reference=reference)
        riesz = compute_riesz_energy(
            pof.points,
            s=riesz_s,
            distance=riesz_distance,
            normalize=False,
        )
        records.append(
            BenchmarkRawRecord(
                pof=pof,
                result=IndicatorResult(
                    hv=hv,
                    riesz_energy=riesz,
                    n_points=pof.n_points,
                    n_obj=pof.n_obj,
                    hv_reference=reference,
                    riesz_distance=riesz_distance,
                    riesz_s=riesz_s,
                    riesz_definition="raw_pairwise_s_energy",
                    riesz_bounds=None,
                ),
            )
        )
    return records, references


def _median(records: list[BenchmarkRawRecord], indicator: str) -> BenchmarkRawMedian:
    ordered = sorted(
        records,
        key=lambda record: (
            record.result.indicator_values[indicator]
            if indicator == "HV"
            else -record.result.indicator_values[indicator],
            int(record.pof.metadata.run_id),  # type: ignore[union-attr]
        ),
    )
    selected = ordered[len(ordered) // 2]
    metadata = selected.pof.metadata
    assert metadata is not None
    return BenchmarkRawMedian(
        indicator=indicator,
        pof=selected.pof,
        value=float(selected.result.indicator_values[indicator]),
        repetition=int(metadata.run_id),
    )


def select_raw_medians(
    records: Iterable[BenchmarkRawRecord],
) -> tuple[BenchmarkRawMedian, ...]:
    """Select one median raw run per indicator and scope."""
    groups: dict[
        tuple[str, str, str, ScenarioKey], list[BenchmarkRawRecord]
    ] = defaultdict(list)
    for record in records:
        metadata = record.pof.metadata
        assert metadata is not None
        key = (
            metadata.candidate_id,
            metadata.configuration_id,
            metadata.moea,
            scenario_key(record.pof),  # type: ignore[arg-type]
        )
        groups[key].append(record)
    return tuple(
        median
        for group in groups.values()
        for median in (_median(group, indicator) for indicator in INDICATORS)
    )


def indicator_runs(records: Iterable[BenchmarkRawRecord]) -> list[IndicatorRun]:
    """Convert raw records to the existing scoped table contract."""
    grouped: dict[
        tuple[str, int, int, str, str, str, str], list[tuple[int, float]]
    ] = defaultdict(list)
    for record in records:
        metadata = record.pof.metadata
        assert metadata is not None
        key = (
            metadata.mop,
            metadata.n_obj,
            metadata.population_size,
            metadata.moea,
            metadata.candidate_id,
            metadata.configuration_id,
            metadata.run_id,
        )
        repetition = int(metadata.run_id)
        for indicator in INDICATORS:
            grouped[key[:-1] + (indicator,)].append(
                (repetition, float(record.result.indicator_values[indicator]))
            )
    by_cell: dict[
        tuple[str, int, int, str, str, str, str], list[float]
    ] = defaultdict(list)
    for key, values in grouped.items():
        by_cell[key] = [value for _, value in sorted(values)]
    return [
        IndicatorRun(
            mop=mop,
            m=m,
            N=population,
            moea=moea,
            indicador=indicator,
            valores=tuple(values),
            candidate_id=candidate,
            configuration_id=configuration,
        )
        for (
            mop,
            m,
            population,
            moea,
            candidate,
            configuration,
            indicator,
        ), values in sorted(by_cell.items())
    ]


def write_raw_values(
    records: Iterable[BenchmarkRawRecord], directory: str | Path
) -> tuple[Path, ...]:
    """Write separate per-indicator CSVs and one combined audit CSV."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    materialized = list(records)
    paths: list[Path] = []
    for indicator in INDICATORS:
        path = root / f"{indicator}.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "protocol",
                    "mop",
                    "m",
                    "N",
                    "moea",
                    "candidate_id",
                    "configuration_id",
                    "repetition",
                    "pof",
                    "value",
                    "hv_reference",
                    "riesz_s",
                    "riesz_distance",
                    "riesz_normalized",
                ]
            )
            for record in materialized:
                metadata = record.pof.metadata
                assert metadata is not None
                writer.writerow(
                    [
                        PROTOCOL_ID,
                        metadata.mop,
                        metadata.n_obj,
                        metadata.population_size,
                        metadata.moea,
                        metadata.candidate_id,
                        metadata.configuration_id,
                        metadata.run_id,
                        str(record.pof.path),
                        record.result.indicator_values[indicator],
                        json.dumps(record.result.hv_reference.tolist()),
                        record.result.riesz_s,
                        record.result.riesz_distance,
                        False,
                    ]
                )
        paths.append(path)

    path = root / "raw-indicator-values.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "protocol",
                "mop",
                "m",
                "N",
                "moea",
                "candidate_id",
                "configuration_id",
                "repetition",
                "pof",
                "HV",
                "Riesz",
                "hv_reference",
                "riesz_s",
                "riesz_distance",
                "riesz_normalized",
            ]
        )
        for record in materialized:
            metadata = record.pof.metadata
            assert metadata is not None
            writer.writerow(
                [
                    PROTOCOL_ID,
                    metadata.mop,
                    metadata.n_obj,
                    metadata.population_size,
                    metadata.moea,
                    metadata.candidate_id,
                    metadata.configuration_id,
                    metadata.run_id,
                    str(record.pof.path),
                    record.result.indicator_values["HV"],
                    record.result.indicator_values["Riesz"],
                    json.dumps(record.result.hv_reference.tolist()),
                    record.result.riesz_s,
                    record.result.riesz_distance,
                    False,
                ]
            )
    paths.append(path)
    return tuple(paths)


def write_raw_references(
    references: dict[ScenarioKey, np.ndarray], directory: str | Path
) -> Path:
    """Write common scenario HV references as JSON."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "scenario-references.json"
    payload = {
        PROTOCOL_ID: {
            "hv_reference": {
                f"{mop}|m={m}|N={n}": reference.tolist()
                for (mop, m, n), reference in sorted(references.items())
            },
            "hv_formula": "nadir + 0.1 * (nadir - ideal)",
            "riesz": {
                "definition": "pairwise s-energy",
                "normalization": False,
            },
            "expected_repetitions": list(EXPECTED_REPETITIONS),
        }
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def build_raw_performance_tables(
    records: Iterable[BenchmarkRawRecord],
    *,
    candidate_id: str,
    configuration_id: str,
):
    """Build tables for exactly one candidate/configuration scope."""
    scoped = [
        record
        for record in records
        if record.pof.metadata is not None
        and record.pof.metadata.candidate_id == candidate_id
        and record.pof.metadata.configuration_id == configuration_id
    ]
    if not scoped:
        raise ValueError("requested raw benchmark scope has no records")
    scopes = {
        (record.pof.metadata.candidate_id, record.pof.metadata.configuration_id)
        for record in scoped
        if record.pof.metadata is not None
    }
    if scopes != {(candidate_id, configuration_id)}:
        raise ValueError("raw performance tables must have one candidate/configuration")
    pofs = [record.pof for record in scoped]
    results = [record.result for record in scoped]
    return build_performance_tables(pofs, results, scenario_reference=False)


def write_raw_medians(
    medians: Iterable[BenchmarkRawMedian], directory: str | Path
) -> tuple[Path, ...]:
    """Write indicator-specific median raw POFs with explicit metadata."""
    root = Path(directory)
    paths: list[Path] = []
    for median in medians:
        metadata = median.pof.metadata
        if metadata is None:
            raise ValueError("median source lacks metadata")
        output = root / median.indicator / (
            f"median-{metadata.mop}-{metadata.moea}-{metadata.candidate_id}-"
            f"{metadata.configuration_id}-{median.repetition}.pof"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(
            pof_bytes(
                median.pof.points,
                PofMetadata(
                    mop=metadata.mop,
                    n_obj=metadata.n_obj,
                    population_size=metadata.population_size,
                    moea=metadata.moea,
                    run_id=metadata.run_id,
                    frame_id=metadata.frame_id,
                    budget_id=metadata.budget_id,
                    candidate_id=metadata.candidate_id,
                    configuration_id=metadata.configuration_id,
                    coordinate_space="raw",
                    artifact_kind="median",
                    selection_indicator=median.indicator,
                ),
            )
        )
        paths.append(output)
    return tuple(paths)


def write_raw_report(
    records: Iterable[BenchmarkRawRecord],
    references: dict[ScenarioKey, np.ndarray],
    directory: str | Path,
    *,
    candidate_id: str,
    configuration_id: str,
) -> dict[str, object]:
    """Write the raw protocol's values, references, medians, tables and CD plots."""
    materialized = list(records)
    root = Path(directory)
    values_path = write_raw_values(materialized, root / "per-run-values")
    references_path = write_raw_references(references, root / "references")
    medians = select_raw_medians(
        record
        for record in materialized
        if record.pof.metadata is not None
        and record.pof.metadata.candidate_id == candidate_id
        and record.pof.metadata.configuration_id == configuration_id
    )
    median_paths = write_raw_medians(medians, root / "medians")
    tables = build_raw_performance_tables(
        materialized,
        candidate_id=candidate_id,
        configuration_id=configuration_id,
    )
    table_paths = write_performance_tables(tables, root / "tables")
    runs = indicator_runs(
        record
        for record in materialized
        if record.pof.metadata is not None
        and record.pof.metadata.candidate_id == candidate_id
        and record.pof.metadata.configuration_id == configuration_id
    )
    rank_paths = write_global_rank_reports(runs, root / "global-ranks")
    return {
        "protocol": PROTOCOL_ID,
        "values": values_path,
        "references": references_path,
        "medians": median_paths,
        "tables": table_paths,
        "global_ranks": rank_paths,
    }


__all__ = [
    "BenchmarkRawMedian",
    "BenchmarkRawRecord",
    "EXPECTED_REPETITIONS",
    "INDICATORS",
    "PROTOCOL_ID",
    "evaluate_raw",
    "build_raw_performance_tables",
    "indicator_runs",
    "read_pof_directory",
    "select_raw_medians",
    "validate_raw_inputs",
    "write_raw_references",
    "write_raw_medians",
    "write_raw_report",
    "write_raw_values",
]
