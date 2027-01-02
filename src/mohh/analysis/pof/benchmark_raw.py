"""Strict raw-front protocol compatible with ``moeas-BenchMarkApp``.

This module evaluates only run POFs in raw objective coordinates. Its default
HV reference is shared by one experiment-design cohort; optional MOEA Benchmark
compatibility groups by source POF row count. Normalized final frames are audit
snapshots only. Each run is filtered to nondominated points for scoring, while
the shared HV reference uses the unmodified raw union as in MOEA Benchmark. The
input contract is strict about artifact identity so recursive scans cannot
count normalized or median artifacts as repetitions. Source POFs are untouched.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from mohh.analysis.pof.hypervolume import compute_hv, compute_hv_reference
from mohh.analysis.pof.indicator_results import IndicatorResult
from mohh.analysis.pof.io import PofFile, read_pof_directory, write_pof
from mohh.analysis.pof.performance_table import IndicatorRun, performance_table
from mohh.analysis.pof.report_tables import (
    PerformanceTable as PerformanceTable,
)
from mohh.analysis.pof.report_tables import (
    build_performance_tables,
    write_global_rank_reports,
    write_performance_tables,
)
from mohh.analysis.pof.scenarios import (
    DEFAULT_GROUPING,
    GroupingMode,
    RawScenarioKey,
    raw_scenario_key,
)
from mohh.core.fronts import nondominated
from mohh.core.parallel import limit_blas_threads, resolve_workers
from mohh.core.pof_format import PofMetadata
from mohh.indicators.riesz import potential_energy

PROTOCOL_ID = "moeas_benchmark_raw_v2_with_riesz"
DESIGN_PROTOCOL_ID = "operator_comparison_design_v1_with_riesz"
EXPECTED_REPETITIONS = tuple(range(31))
# HV is the MOEA Benchmark primary indicator. Riesz is retained as a separate
# secondary diversity indicator and never changes the HV ranking.
INDICATORS = ("HV", "Riesz")


@dataclass(frozen=True)
class BenchmarkRawRecord:
    """One raw run and its two independent indicator values."""

    pof: PofFile
    result: IndicatorResult
    grouping: GroupingMode = DEFAULT_GROUPING

    @property
    def repetition(self) -> int:
        assert self.pof.metadata is not None
        return int(self.pof.metadata.run_id)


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
    grouping: GroupingMode = DEFAULT_GROUPING,
) -> list[PofFile]:
    """Prepare raw fronts and validate one occurrence per repetition."""
    items = list(pofs)
    expected = set(expected_repetitions)
    if len(expected) != len(expected_repetitions):
        raise ValueError("expected repetitions must be unique")
    groups: dict[tuple[RawScenarioKey, str, str, str], dict[int, PofFile]] = (
        defaultdict(dict)
    )
    prepared: list[PofFile] = []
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
        pof = _prepare_raw_pof(pof)
        scenario = raw_scenario_key(pof, grouping)
        if scenario is None:
            raise ValueError(f"raw benchmark POF lacks scenario metadata: {pof.path}")
        key = (
            scenario,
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
        prepared.append(pof)
    if not groups:
        raise ValueError("raw benchmark input is empty")
    for key, repetitions in groups.items():
        observed = set(repetitions)
        extra = sorted(observed - expected)
        if extra:
            raise ValueError(
                f"repetitions outside the requested set for {key}; extra={extra}"
            )
        # Missing runs remain absent so report renderers can emit N/A instead
        # of aborting an otherwise valid partial comparison.
    return prepared


def _hv_reference(record: BenchmarkRawRecord) -> NDArray[np.float64]:
    reference = record.result.hv_reference
    assert reference is not None
    return reference


def _prepare_raw_pof(pof: PofFile) -> PofFile:
    """Apply the documented PFA preprocessing in memory."""
    points = np.asarray(pof.points, dtype=np.float64)
    if len(points) == 0:
        raise ValueError(f"raw POF has no usable points: {pof.path}")
    prepared = nondominated(points)
    return PofFile(
        path=pof.path,
        n_points=int(prepared.shape[0]),
        n_obj=int(prepared.shape[1]),
        points=prepared,
        metadata=pof.metadata,
        source_n_points=(
            pof.n_points if pof.source_n_points is None else pof.source_n_points
        ),
    )


def _evaluate_raw_chunk(
    payload: tuple[
        list[PofFile], dict[RawScenarioKey, NDArray[np.float64]], GroupingMode
    ],
) -> list[BenchmarkRawRecord]:
    """Evaluate a bounded batch in one process; references are read-only."""
    pofs, references, grouping = payload
    records: list[BenchmarkRawRecord] = []
    for pof in pofs:
        key = raw_scenario_key(pof, grouping)
        assert key is not None
        reference = references[key]
        records.append(
            BenchmarkRawRecord(
                pof=pof,
                result=IndicatorResult(
                    hv=compute_hv(pof.points, reference=reference),
                    riesz_energy=potential_energy(pof.points),
                    n_points=pof.n_points,
                    n_obj=pof.n_obj,
                    hv_reference=reference,
                    riesz_s=float(pof.n_obj + 1),
                    riesz_definition="riesz_potential_energy_log1p_raw",
                ),
                grouping=grouping,
            )
        )
    return records


_RAW_WORKER_REFERENCES: dict[RawScenarioKey, NDArray[np.float64]] | None = None


def _initialize_raw_worker(
    references: dict[RawScenarioKey, NDArray[np.float64]],
) -> None:
    global _RAW_WORKER_REFERENCES
    _RAW_WORKER_REFERENCES = references


def _evaluate_initialized_raw_chunk(
    payload: tuple[list[PofFile], GroupingMode],
) -> list[BenchmarkRawRecord]:
    if _RAW_WORKER_REFERENCES is None:
        raise RuntimeError("raw worker references were not initialized")
    pofs, grouping = payload
    return _evaluate_raw_chunk((pofs, _RAW_WORKER_REFERENCES, grouping))


def _scenario_reference(
    pofs: list[PofFile], grouping: GroupingMode
) -> dict[RawScenarioKey, NDArray[np.float64]]:
    grouped: dict[RawScenarioKey, list[NDArray[np.float64]]] = defaultdict(list)
    for pof in pofs:
        key = raw_scenario_key(pof, grouping)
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
    expected_repetitions: tuple[int, ...] = EXPECTED_REPETITIONS,
    workers: int = 1,
    grouping: GroupingMode = DEFAULT_GROUPING,
) -> tuple[list[BenchmarkRawRecord], dict[RawScenarioKey, NDArray[np.float64]]]:
    """Evaluate raw fronts with MOEA Benchmark or experiment-design grouping.

    Independent POFs are evaluated in bounded process batches when ``workers``
    is greater than one; references and ordering remain identical. By default,
    references group by instance, objectives, population size, evaluator MOEA
    and budget. Pass ``grouping="moea-benchmark"`` for source-POF-row-count
    grouping compatible with MOEA Benchmark.
    """
    source_pofs = list(pofs)
    items = validate_raw_inputs(
        source_pofs, expected_repetitions=expected_repetitions, grouping=grouping
    )
    references = _scenario_reference(source_pofs, grouping)
    resolved = min(resolve_workers(workers), len(items))
    if resolved <= 1 or len(items) < resolved * 2:
        records = _evaluate_raw_chunk((items, references, grouping))
    else:
        limit_blas_threads()
        chunk_count = min(len(items), resolved * 256)
        chunk_size = (len(items) + chunk_count - 1) // chunk_count
        payloads = [
            items[index : index + chunk_size]
            for index in range(0, len(items), chunk_size)
        ]
        with ProcessPoolExecutor(
            max_workers=resolved,
            initializer=_initialize_raw_worker,
            initargs=(references,),
        ) as pool:
            chunks = pool.map(
                _evaluate_initialized_raw_chunk,
                [(payload, grouping) for payload in payloads],
            )
            records = [record for chunk in chunks for record in chunk]
    return records, references


class _FinalObservationLike(Protocol):
    front: NDArray[np.float64]
    instance_id: str
    population_size: int
    evaluator_moea_id: str
    repetition: int
    budget_id: str
    candidate_id: str
    evaluation_configuration_id: str


def pofs_from_final_observations(
    observations: Iterable[object],
) -> list[PofFile]:
    """Adapt configured final observations to the raw benchmark contract.

    The adapter keeps the benchmark scorer independent from the execution
    layer while making the candidate operator the statistical treatment.
    """
    pofs: list[PofFile] = []
    for item in observations:
        observation = cast(_FinalObservationLike, item)
        front = np.asarray(observation.front, dtype=np.float64)
        metadata = PofMetadata(
            mop=str(observation.instance_id),
            n_obj=int(front.shape[1]),
            population_size=int(observation.population_size),
            moea=str(observation.evaluator_moea_id),
            run_id=str(observation.repetition),
            frame_id="benchmark",
            budget_id=str(observation.budget_id),
            candidate_id=str(observation.candidate_id),
            configuration_id=str(observation.evaluation_configuration_id),
            coordinate_space="raw",
            artifact_kind="run",
        )
        pofs.append(
            PofFile(
                path=Path(
                    f"{metadata.budget_id}/{metadata.mop}/{metadata.moea}/"
                    f"{metadata.candidate_id}/run-{metadata.run_id}.pof"
                ),
                n_points=int(front.shape[0]),
                n_obj=int(front.shape[1]),
                points=front,
                metadata=metadata,
            )
        )
    return pofs


def _record_groups(
    records: Iterable[BenchmarkRawRecord],
) -> dict[tuple[RawScenarioKey, str, str, str], list[BenchmarkRawRecord]]:
    groups: dict[tuple[RawScenarioKey, str, str, str], list[BenchmarkRawRecord]] = (
        defaultdict(list)
    )
    for record in records:
        metadata = record.pof.metadata
        scenario = raw_scenario_key(record.pof, record.grouping)
        assert metadata is not None and scenario is not None
        key = scenario, metadata.moea, metadata.candidate_id, metadata.configuration_id
        groups[key].append(record)
    return groups


def candidate_indicator_runs(
    records: Iterable[BenchmarkRawRecord],
) -> dict[str, list[IndicatorRun]]:
    """Compare candidates within each evaluator, pairing numeric repetitions."""
    by_scope: dict[str, list[IndicatorRun]] = defaultdict(list)
    for key, group in sorted(_record_groups(records).items()):
        scenario, evaluator, candidate, configuration = key
        mop, m, group_n, _, _ = scenario
        for indicator in INDICATORS:
            by_scope[evaluator].append(
                IndicatorRun(
                    mop=mop,
                    m=m,
                    N=group_n,
                    moea=candidate,
                    indicador=indicator,
                    valores=tuple(
                        float(item.result.indicator_values[indicator])
                        for item in sorted(group, key=lambda item: item.repetition)
                    ),
                    configuration_id=configuration,
                )
            )
    return dict(by_scope)


def write_candidate_comparison_report(
    records: Iterable[BenchmarkRawRecord],
    references: dict[RawScenarioKey, NDArray[np.float64]],
    directory: str | Path,
    *,
    expected_repetitions: tuple[int, ...],
) -> dict[str, object]:
    """Write one benchmark statistical comparison per evaluator MOEA."""
    materialized = list(records)
    groupings = {record.grouping for record in materialized}
    if len(groupings) > 1:
        raise ValueError("raw report cannot mix analysis grouping modes")
    grouping: GroupingMode = next(iter(groupings), DEFAULT_GROUPING)
    root = Path(directory)
    values = write_raw_values(materialized, root / "per-run-values")
    prepared = write_prepared_pofs(materialized, root / "prepared-pofs")
    reference_path = write_raw_references(
        references,
        root / "references",
        expected_repetitions=expected_repetitions,
        grouping=grouping,
    )
    medians = select_raw_medians(materialized)
    median_paths = write_raw_medians(medians, root / "medians")
    by_evaluator: dict[str, list[BenchmarkRawRecord]] = defaultdict(list)
    candidates: set[str] = set()
    for record in materialized:
        metadata = record.pof.metadata
        assert metadata is not None
        by_evaluator[metadata.moea].append(record)
        candidates.add(metadata.candidate_id)
    medians_by_evaluator: dict[str, list[BenchmarkRawMedian]] = defaultdict(list)
    for median in medians:
        metadata = median.pof.metadata
        assert metadata is not None
        medians_by_evaluator[metadata.moea].append(median)

    tables: dict[str, object] = {}
    ranks: dict[str, object] = {}
    figures: dict[str, object] = {}
    budget_ids = {
        record.pof.metadata.budget_id
        for record in materialized
        if record.pof.metadata is not None
    }
    budget_label = ", ".join(sorted(budget_ids))
    for evaluator, runs in candidate_indicator_runs(materialized).items():
        scope = root / "tables" / evaluator
        tables[evaluator] = write_performance_tables(
            {
                indicator: performance_table(
                    [run for run in runs if run.indicador == indicator], indicator
                )
                for indicator in INDICATORS
            },
            scope,
            caption_context=(
                f"Evaluator MOEA: {evaluator.upper()}; Budget: {budget_label}"
            ),
        )
        ranks[evaluator] = write_global_rank_reports(
            runs, root / "global-ranks" / evaluator
        )
        figures[evaluator] = write_raw_figures(
            by_evaluator[evaluator],
            medians_by_evaluator[evaluator],
            tables[evaluator],
            root / "figures" / evaluator,
        )
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "protocol": DESIGN_PROTOCOL_ID if grouping == "design" else PROTOCOL_ID,
                "grouping": grouping,
                "comparison": "candidate_operator",
                "indicators": list(INDICATORS),
                "expected_repetitions": list(expected_repetitions),
                "candidates": sorted(candidates),
                "evaluators": sorted(tables),
                "raw_pofs": True,
                "prepared_pofs": True,
                "median_pofs": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "values": values,
        "prepared_pofs": prepared,
        "references": reference_path,
        "medians": median_paths,
        "tables": tables,
        "global_ranks": ranks,
        "figures": figures,
        "manifest": manifest,
    }


def _median(records: list[BenchmarkRawRecord], indicator: str) -> BenchmarkRawMedian:
    ordered = sorted(
        records,
        key=lambda record: (
            record.result.indicator_values[indicator],
            record.repetition,
        ),
    )
    # Match moeas-BenchMarkApp: for an even sample use the lower median.
    selected = ordered[(len(ordered) - 1) // 2]
    return BenchmarkRawMedian(
        indicator=indicator,
        pof=selected.pof,
        value=float(selected.result.indicator_values[indicator]),
        repetition=selected.repetition,
    )


def select_raw_medians(
    records: Iterable[BenchmarkRawRecord],
) -> tuple[BenchmarkRawMedian, ...]:
    """Select one median raw run per indicator and scope."""
    return tuple(
        _median(group, indicator)
        for group in _record_groups(records).values()
        for indicator in INDICATORS
    )


def indicator_runs(records: Iterable[BenchmarkRawRecord]) -> list[IndicatorRun]:
    """Compare MOEAs with runs ordered by numeric repetition, then value."""
    runs = []
    for key, group in sorted(_record_groups(records).items()):
        scenario, moea, candidate, configuration = key
        mop, m, population, _, _ = scenario
        for indicator in INDICATORS:
            values = sorted(
                (item.repetition, float(item.result.indicator_values[indicator]))
                for item in group
            )
            runs.append(
                IndicatorRun(
                    mop=mop,
                    m=m,
                    N=population,
                    moea=moea,
                    indicador=indicator,
                    valores=tuple(value for _, value in values),
                    candidate_id=candidate,
                    configuration_id=configuration,
                )
            )
    return runs


def write_raw_values(
    records: Iterable[BenchmarkRawRecord], directory: str | Path
) -> tuple[Path, ...]:
    """Write per-run HV/Riesz CSVs and one combined audit CSV."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    materialized = list(records)
    groupings = {record.grouping for record in materialized}
    if len(groupings) > 1:
        raise ValueError("raw values cannot mix analysis grouping modes")
    grouping: GroupingMode = next(iter(groupings), DEFAULT_GROUPING)
    protocol = DESIGN_PROTOCOL_ID if grouping == "design" else PROTOCOL_ID
    names = (*INDICATORS, "raw-indicator-values")
    paths = tuple(root / f"{name}.csv" for name in names)
    columns = (
        "protocol",
        "grouping",
        "mop",
        "m",
        "N",
        "population_size",
        "moea",
        "candidate_id",
        "configuration_id",
        "repetition",
        "pof",
    )
    details = ("hv_reference", "riesz_definition")
    with ExitStack() as stack:
        streams = (
            stack.enter_context(path.open("w", newline="", encoding="utf-8"))
            for path in paths
        )
        *individual, combined = map(csv.writer, streams)
        for writer in individual:
            writer.writerow((*columns, "value", *details))
        combined.writerow((*columns, *INDICATORS, *details))
        for record in materialized:
            metadata = record.pof.metadata
            assert metadata is not None
            scenario = raw_scenario_key(record.pof, grouping)
            assert scenario is not None
            identity = (
                protocol,
                grouping,
                metadata.mop,
                metadata.n_obj,
                scenario[2],
                metadata.population_size,
                metadata.moea,
                metadata.candidate_id,
                metadata.configuration_id,
                metadata.run_id,
                str(record.pof.path),
            )
            context = (
                json.dumps(_hv_reference(record).tolist()),
                record.result.riesz_definition,
            )
            values = [record.result.indicator_values[name] for name in INDICATORS]
            for writer, value in zip(individual, values, strict=True):
                writer.writerow((*identity, value, *context))
            combined.writerow((*identity, *values, *context))
    return paths


def write_raw_references(
    references: dict[RawScenarioKey, NDArray[np.float64]],
    directory: str | Path,
    *,
    expected_repetitions: tuple[int, ...] = EXPECTED_REPETITIONS,
    grouping: GroupingMode = DEFAULT_GROUPING,
) -> Path:
    """Write common scenario HV references as JSON."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "scenario-references.json"
    payload = {
        (DESIGN_PROTOCOL_ID if grouping == "design" else PROTOCOL_ID): {
            "hv_reference": {
                f"{mop}|m={m}|N={n}|moea={moea or '*'}|"
                f"budget={budget}": reference.tolist()
                for (mop, m, n, moea, budget), reference in sorted(references.items())
            },
            "grouping": grouping,
            "hv_formula": "nadir + 0.1 * (nadir - ideal)",
            "riesz_definition": "riesz_potential_energy_log1p_raw",
            "riesz_direction": "min",
            "expected_repetitions": list(expected_repetitions),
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
) -> dict[str, PerformanceTable]:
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
        output = (
            root
            / median.indicator
            / (
                f"median-{metadata.mop}-{metadata.moea}-{metadata.candidate_id}-"
                f"{metadata.configuration_id}-{median.repetition}.pof"
            )
        )
        median_metadata = replace(
            metadata,
            coordinate_space="raw",
            artifact_kind="median",
            selection_indicator=median.indicator,
        )
        write_pof(output, median.pof.points, median_metadata)
        paths.append(output)
    return tuple(paths)


def write_prepared_pofs(
    records: Iterable[BenchmarkRawRecord], directory: str | Path
) -> tuple[Path, ...]:
    """Persist the in-memory preprocessed fronts without replacing source POFs."""
    root = Path(directory)
    paths: list[Path] = []
    for record in records:
        metadata = record.pof.metadata
        if metadata is None:
            raise ValueError("prepared POF source lacks metadata")
        output = (
            root
            / metadata.budget_id
            / metadata.moea
            / metadata.candidate_id
            / metadata.mop
            / metadata.configuration_id
            / f"run-{metadata.run_id}.pof"
        )
        prepared_metadata = replace(
            metadata,
            coordinate_space="raw",
            artifact_kind="consolidated",
            selection_indicator="",
        )
        write_pof(output, record.pof.points, prepared_metadata)
        paths.append(output)
    return tuple(paths)


def write_raw_figures(  # noqa: C901
    records: Iterable[BenchmarkRawRecord],
    medians: Iterable[BenchmarkRawMedian],
    tables: object,
    directory: str | Path,
) -> dict[str, tuple[Path, ...]]:
    """Write BenchmarkApp-style figures from raw values only.

    The plots intentionally consume :class:`BenchmarkRawRecord` and raw
    median POFs directly.  No normalized fronts, final scores or normalized
    indicator values enter this function.  ``tables`` is accepted as part of
    the report API so callers can keep figures and tables from one scope.
    """
    del tables
    import matplotlib.pyplot as plt

    materialized = list(records)
    median_items = list(medians)
    root = Path(directory)
    paths: dict[str, tuple[Path, ...]] = {}

    for indicator in INDICATORS:
        values_by_moea: dict[str, list[float]] = defaultdict(list)
        for record in materialized:
            metadata = record.pof.metadata
            assert metadata is not None
            values_by_moea[metadata.moea].append(
                float(record.result.indicator_values[indicator])
            )
        if not values_by_moea:
            continue
        output = root / indicator / "boxplot.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        fig, axis = plt.subplots(figsize=(9, 5))
        labels = sorted(values_by_moea)
        axis.boxplot(
            [values_by_moea[label] for label in labels],
            tick_labels=labels,
            patch_artist=True,
        )
        axis.set_title(f"{indicator} raw values by MOEA")
        axis.set_xlabel("MOEA")
        axis.set_ylabel(indicator)
        axis.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output, dpi=180)
        plt.close(fig)
        paths[indicator] = (output,)

    scatter_paths: list[Path] = []
    scatter2d = [item for item in median_items if item.pof.n_obj >= 2]
    if scatter2d:
        output = root / "scatter-2d.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, len(INDICATORS), figsize=(12, 5), squeeze=False)
        colors = _moea_colors(scatter2d)
        for column, indicator in enumerate(INDICATORS):
            axis = axes[0, column]
            for item in scatter2d:
                if item.indicator != indicator:
                    continue
                metadata = item.pof.metadata
                assert metadata is not None
                axis.scatter(
                    item.pof.points[:, 0],
                    item.pof.points[:, 1],
                    s=14,
                    alpha=0.55,
                    label=metadata.moea,
                    color=colors[metadata.moea],
                )
            axis.set_title(f"{indicator} median raw POF")
            axis.set_xlabel("Objective 1")
            axis.set_ylabel("Objective 2")
            _deduplicate_legend(axis)
        fig.tight_layout()
        fig.savefig(output, dpi=180)
        plt.close(fig)
        scatter_paths.append(output)
    paths["scatter"] = tuple(scatter_paths)

    scatter3d = [item for item in median_items if item.pof.n_obj >= 3]
    if scatter3d:
        from mpl_toolkits.mplot3d import Axes3D  # type: ignore[import-untyped]  # noqa: F401

        output = root / "scatter-3d.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(12, 5))
        colors = _moea_colors(scatter3d)
        for index, indicator in enumerate(INDICATORS, start=1):
            axis = fig.add_subplot(1, len(INDICATORS), index, projection="3d")
            for item in scatter3d:
                if item.indicator != indicator:
                    continue
                metadata = item.pof.metadata
                assert metadata is not None
                axis.scatter(
                    item.pof.points[:, 0],
                    item.pof.points[:, 1],
                    item.pof.points[:, 2],
                    s=12,
                    alpha=0.55,
                    label=metadata.moea,
                    color=colors[metadata.moea],
                )
            axis.set_title(f"{indicator} median raw POF")
            axis.set_xlabel("Objective 1")
            axis.set_ylabel("Objective 2")
            axis.set_zlabel("Objective 3")
            _deduplicate_legend(axis)
        fig.tight_layout()
        fig.savefig(output, dpi=180)
        plt.close(fig)
        paths["scatter"] = (*paths["scatter"], output)

    means = _raw_means_by_moea_scenario(materialized)
    for indicator in INDICATORS:
        indicator_means = {
            key: value[indicator] for key, value in means.items() if indicator in value
        }
        if not indicator_means:
            continue
        heatmap = _write_raw_heatmap(indicator, indicator_means, root)
        bubble = _write_raw_bubble(indicator, indicator_means, root)
        paths[indicator] = (*paths.get(indicator, ()), heatmap, bubble)

    radar = _write_raw_radar(means, root)
    if radar is not None:
        paths["radar"] = (radar,)
    parallel = _write_raw_parallel(median_items, root)
    if parallel is not None:
        paths["parallel"] = (parallel,)
    return paths


def _moea_colors(
    medians: Iterable[BenchmarkRawMedian],
) -> dict[str, tuple[float, float, float, float]]:
    import matplotlib.pyplot as plt

    names = sorted(
        {item.pof.metadata.moea for item in medians if item.pof.metadata is not None}
    )
    palette = plt.get_cmap("tab10")
    return {name: palette(index % 10) for index, name in enumerate(names)}


def _deduplicate_legend(axis: object) -> None:
    handles, labels = axis.get_legend_handles_labels()  # type: ignore[attr-defined]
    unique = dict(zip(labels, handles, strict=False))
    if unique:
        axis.legend(unique.values(), unique.keys(), fontsize="small")  # type: ignore[attr-defined]


def _raw_means_by_moea_scenario(
    records: Iterable[BenchmarkRawRecord],
) -> dict[tuple[str, str], dict[str, float]]:
    cells: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        metadata = record.pof.metadata
        assert metadata is not None
        scenario = "|".join(
            (metadata.mop, str(metadata.n_obj), str(metadata.population_size))
        )
        key = (scenario, metadata.moea)
        for indicator in INDICATORS:
            cells[key][indicator].append(
                float(record.result.indicator_values[indicator])
            )
    return {
        key: {indicator: float(np.mean(values)) for indicator, values in cell.items()}
        for key, cell in cells.items()
    }


def _write_raw_heatmap(
    indicator: str,
    values: dict[tuple[str, str], float],
    root: Path,
) -> Path:
    import matplotlib.pyplot as plt

    scenarios = sorted({scenario for scenario, _ in values})
    moeas = sorted({moea for _, moea in values})
    matrix = np.full((len(scenarios), len(moeas)), np.nan)
    for (scenario, moea), value in values.items():
        matrix[scenarios.index(scenario), moeas.index(moea)] = value
    output = root / indicator / "heatmap.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(
        figsize=(max(7, len(moeas) * 1.2), max(5, len(scenarios) * 0.35))
    )
    image = axis.imshow(matrix, aspect="auto", cmap="viridis")
    axis.set_title(f"Mean raw {indicator} by scenario and MOEA")
    axis.set_xticks(range(len(moeas)), moeas, rotation=45, ha="right")
    axis.set_yticks(range(len(scenarios)), scenarios)
    axis.set_xlabel("MOEA")
    axis.set_ylabel("Scenario (MOP | m | N)")
    fig.colorbar(image, ax=axis, label=f"Mean raw {indicator}")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _write_raw_bubble(
    indicator: str,
    values: dict[tuple[str, str], float],
    root: Path,
) -> Path:
    import matplotlib.pyplot as plt

    scenarios = sorted({scenario for scenario, _ in values})
    moeas = sorted({moea for _, moea in values})
    output = root / indicator / "bubble.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(10, 5))
    for moea_index, moea in enumerate(moeas):
        points = [
            (scenarios.index(scenario), value)
            for (scenario, name), value in values.items()
            if name == moea
        ]
        if points:
            x, y = zip(*points, strict=False)
            axis.scatter(x, y, s=90, alpha=0.65, label=moea)
    axis.set_title(f"Mean raw {indicator} bubble view")
    axis.set_xlabel("Scenario")
    axis.set_ylabel(f"Mean raw {indicator}")
    axis.set_xticks(range(len(scenarios)), scenarios, rotation=45, ha="right")
    axis.legend(fontsize="small")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _write_raw_radar(
    means: dict[tuple[str, str], dict[str, float]], root: Path
) -> Path | None:
    import matplotlib.pyplot as plt

    moeas = sorted({moea for _, moea in means})
    if not moeas:
        return None
    indicators = list(INDICATORS)
    angles = np.linspace(0, 2 * np.pi, len(indicators), endpoint=False).tolist()
    angles.append(angles[0])
    output = root / "radar.png"
    root.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    for moea in moeas:
        values = []
        for indicator in indicators:
            values.append(
                float(
                    np.mean(
                        [
                            cell[indicator]
                            for (_, name), cell in means.items()
                            if name == moea
                        ]
                    )
                )
            )
        values.append(values[0])
        axis.plot(angles, values, label=moea)
        axis.fill(angles, values, alpha=0.08)
    axis.set_xticks(angles[:-1], indicators)
    axis.set_title("Mean raw indicator profile")
    axis.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize="small")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _write_raw_parallel(
    medians: Iterable[BenchmarkRawMedian], root: Path
) -> Path | None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    items = list(medians)
    if not items:
        return None
    dimensions = max(item.pof.n_obj for item in items)
    if dimensions < 2:
        return None
    output = root / "parallel-coordinates.png"
    root.mkdir(parents=True, exist_ok=True)
    colors = _moea_colors(items)
    axes = np.arange(dimensions)
    fig, axis = plt.subplots(figsize=(11, 6))
    for item in items:
        metadata = item.pof.metadata
        assert metadata is not None
        points = item.pof.points
        for row in points:
            axis.plot(axes[: row.size], row, color=colors[metadata.moea], alpha=0.18)
    axis.set_xticks(axes, [f"Objective {index + 1}" for index in axes])
    axis.set_title("Raw median POFs in parallel coordinates")
    axis.set_ylabel("Raw objective value")
    handles = [
        Line2D([], [], color=colors[name], label=name) for name in sorted(colors)
    ]
    axis.legend(handles=handles, fontsize="small")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def write_raw_report(
    records: Iterable[BenchmarkRawRecord],
    references: dict[RawScenarioKey, NDArray[np.float64]],
    directory: str | Path,
    *,
    candidate_id: str,
    configuration_id: str,
) -> dict[str, object]:
    """Write the raw protocol's values, references, medians, tables and CD plots."""
    materialized = list(records)
    groupings = {record.grouping for record in materialized}
    if len(groupings) > 1:
        raise ValueError("raw report cannot mix analysis grouping modes")
    grouping: GroupingMode = next(iter(groupings), DEFAULT_GROUPING)
    root = Path(directory)
    values_path = write_raw_values(materialized, root / "per-run-values")
    references_path = write_raw_references(
        references, root / "references", grouping=grouping
    )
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
    scoped_records = [
        record
        for record in materialized
        if record.pof.metadata is not None
        and record.pof.metadata.candidate_id == candidate_id
        and record.pof.metadata.configuration_id == configuration_id
    ]
    budget_ids = {
        record.pof.metadata.budget_id
        for record in scoped_records
        if record.pof.metadata is not None
    }
    table_paths = write_performance_tables(
        tables,
        root / "tables",
        caption_context=f"MOEA comparison; Budget: {', '.join(sorted(budget_ids))}",
    )
    runs = indicator_runs(scoped_records)
    rank_paths = write_global_rank_reports(runs, root / "global-ranks")
    figure_paths = write_raw_figures(
        scoped_records,
        medians,
        tables,
        root / "figures",
    )
    return {
        "protocol": DESIGN_PROTOCOL_ID if grouping == "design" else PROTOCOL_ID,
        "values": values_path,
        "references": references_path,
        "medians": median_paths,
        "tables": table_paths,
        "global_ranks": rank_paths,
        "figures": figure_paths,
    }


__all__ = [
    "BenchmarkRawMedian",
    "BenchmarkRawRecord",
    "EXPECTED_REPETITIONS",
    "INDICATORS",
    "PROTOCOL_ID",
    "evaluate_raw",
    "pofs_from_final_observations",
    "candidate_indicator_runs",
    "write_candidate_comparison_report",
    "build_raw_performance_tables",
    "indicator_runs",
    "read_pof_directory",
    "select_raw_medians",
    "validate_raw_inputs",
    "write_prepared_pofs",
    "write_raw_references",
    "write_raw_medians",
    "write_raw_figures",
    "write_raw_report",
    "write_raw_values",
]
