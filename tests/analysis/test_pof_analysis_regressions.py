"""Regressions of the POF analysis module against the reference protocol.

Covers: per-run significance samples, hyphenated budget ids in the semantic
ordering, warnings for skipped POFs, an exact fixed HV reference point and ONE
HV reference per (MOP, m, source POF row count) scenario computed over its runs.
"""

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import mannwhitneyu

from mohh.analysis.pof.indicators import (
    IndicatorResult,
    compute_hv,
    compute_hv_reference,
    evaluate_front,
    rescope_hv,
    scenario_references,
)
from mohh.analysis.pof.io import PofFile, read_pof_directory
from mohh.analysis.pof.ordering import (
    _BUDGET_EVALUATIONS,
    _BUDGET_HASHES,
    pof_order_key,
    register_budget,
    register_budgets,
    sort_pofs,
)
from mohh.analysis.pof.performance_table import IndicatorRun, significance
from mohh.analysis.pof.report import build_indicator_table
from mohh.core.pof_format import PofMetadata


@pytest.fixture(autouse=True)
def _clean_budget_registry():
    """Keep the module-level budget registry from leaking between tests."""
    hashes, evaluations = dict(_BUDGET_HASHES), dict(_BUDGET_EVALUATIONS)
    yield
    _BUDGET_HASHES.clear()
    _BUDGET_HASHES.update(hashes)
    _BUDGET_EVALUATIONS.clear()
    _BUDGET_EVALUATIONS.update(evaluations)


def _run(moea: str, values: tuple[float, ...], indicator: str = "HV") -> IndicatorRun:
    return IndicatorRun("P1", 2, 10, moea, indicator, values)


def _pof(
    name: str,
    points: list[list[float]],
    metadata: PofMetadata | None = None,
) -> PofFile:
    array = np.asarray(points, dtype=np.float64)
    return PofFile(Path(name), array.shape[0], array.shape[1], array, metadata)


def _metadata(moea: str, run: str = "0") -> PofMetadata:
    return PofMetadata("P1", 2, 10, moea, run, "frame", "budget", "candidate")


def test_significance_accumulates_every_run_of_an_moea() -> None:
    runs = [
        _run("A", (0.9, 0.8)),
        _run("A", (0.85, 0.95)),
        _run("B", (0.5, 0.4)),
        _run("B", (0.45, 0.55)),
    ]
    rows = significance(runs)
    assert len(rows) == 1
    expected = float(
        mannwhitneyu(
            [0.9, 0.8, 0.85, 0.95], [0.5, 0.4, 0.45, 0.55], alternative="greater"
        ).pvalue
    )
    assert rows[0]["p_value"] == pytest.approx(expected)
    # The old overwrite kept only the last run of each MOEA, giving a
    # different p-value for these samples.
    overwritten = float(
        mannwhitneyu([0.85, 0.95], [0.45, 0.55], alternative="greater").pvalue
    )
    assert rows[0]["p_value"] != pytest.approx(overwritten)


def test_ordering_parses_a_hyphenated_budget_id() -> None:
    register_budgets({"nominal-evaluations-10500": 10500})
    register_budgets({"nominal-evaluations-52500": 52500})
    name = "frame-nominal-evaluations-52500-P1-median-cand-NSGAII-1.pof"
    key = pof_order_key(Path(f"budgets/x/raw/P1/{name}"))
    assert key.budget == 52500
    assert key.instance == "P1"
    assert key.moea == "NSGAII"
    assert key.repetition == 1


def test_ordering_sorts_hyphenated_budgets_by_evaluations() -> None:
    register_budgets(
        {"nominal-evaluations-52500": 52500, "nominal-evaluations-10500": 10500}
    )
    paths = [
        Path("f-nominal-evaluations-52500-P1.pof"),
        Path("f-nominal-evaluations-10500-P1.pof"),
    ]
    assert [path.name for path in sort_pofs(paths)] == [
        "f-nominal-evaluations-10500-P1.pof",
        "f-nominal-evaluations-52500-P1.pof",
    ]


def test_ordering_keeps_legacy_budget_hashes() -> None:
    register_budget("legacy-budget", 7000)
    digest = next(iter(_BUDGET_HASHES))
    key = pof_order_key(Path(f"frame-{digest}-P1.pof"))
    assert key.budget == 7000


def test_read_pof_directory_warns_for_each_skipped_pof(tmp_path, capsys) -> None:
    valid = tmp_path / "frame-budget-P1.pof"
    valid.write_text("# 2 2\n0.0 0.0\n1.0 1.0\n", encoding="utf-8")
    invalid = tmp_path / "frame-budget-P2.pof"
    invalid.write_text("not a pof\n", encoding="utf-8")
    pofs = read_pof_directory(tmp_path)
    assert [pof.path.name for pof in pofs] == ["frame-budget-P1.pof"]
    err = capsys.readouterr().err
    assert str(invalid) in err
    assert "POF header must be" in err


def test_compute_hv_honors_an_explicit_fixed_reference() -> None:
    points = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    fixed = np.array([2.0, 2.0])
    from pymoo.indicators.hv import HV  # type: ignore[import-untyped]

    exact = float(HV(ref_point=fixed)(points))
    assert compute_hv(points, reference=fixed) == pytest.approx(exact)
    assert compute_hv(points, hv_modo="fijo", hv_punto_fijo=fixed) == pytest.approx(
        exact
    )


def test_compute_hv_warns_instead_of_clamping_a_nondominating_fixed_point(
    capsys,
) -> None:
    points = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    clipped = np.array([0.2, 2.0])  # below the nadir in the first objective
    from pymoo.indicators.hv import HV  # type: ignore[import-untyped]

    value = compute_hv(points, reference=clipped)
    assert value == pytest.approx(float(HV(ref_point=clipped)(points)))
    err = capsys.readouterr().err
    assert "does not dominate" in err
    # The old silent clamp raised it to the nadir and reported a larger value.
    assert value != pytest.approx(float(HV(ref_point=np.maximum(clipped, 1.0))(points)))


def test_scenario_reference_is_one_point_over_the_union_of_runs() -> None:
    low = _pof(
        "frame-budget-P1-median-c-HV-0.pof", [[0.0, 1.0], [1.0, 0.0]], _metadata("HV")
    )
    high = _pof(
        "frame-budget-P1-median-c-Riesz-0.pof",
        [[10.0, 11.0], [11.0, 10.0]],
        _metadata("Riesz"),
    )
    pofs = [low, high]
    references = scenario_references(pofs)
    union = np.vstack([low.points, high.points])
    assert set(references) == {("P1", 2, 2)}
    assert references[("P1", 2, 2)] == pytest.approx(
        compute_hv_reference(union, "nadir_x1.1")
    )
    per_file = [evaluate_front(pof, filter_nondominated=False) for pof in pofs]
    assert not np.allclose(per_file[0].hv_reference, per_file[1].hv_reference)
    rescoped = rescope_hv(pofs, per_file)
    assert np.allclose(rescoped[0].hv_reference, rescoped[1].hv_reference)
    assert rescoped[0].hv_reference == pytest.approx(references[("P1", 2, 2)])
    for pof, result in zip(pofs, rescoped, strict=True):
        assert result.hv == pytest.approx(
            compute_hv(pof.points, reference=references[("P1", 2, 2)])
        )


def test_scenario_reference_leaves_legacy_and_single_file_groups_alone() -> None:
    legacy = _pof("frame-budget-P1.pof", [[0.0, 1.0], [1.0, 0.0]])
    single = _pof("frame-budget-P2.pof", [[0.0, 2.0], [2.0, 0.0]], _metadata("A"))
    pofs = [legacy, single]
    results = [evaluate_front(pof, filter_nondominated=False) for pof in pofs]
    rescoped = rescope_hv(pofs, results)
    assert rescoped == results


def test_indicator_table_uses_the_scenario_reference() -> None:
    first = _pof(
        "f-b-P1-median-c-A-0.pof", [[0.0, 1.0], [1.0, 0.0]], _metadata("A", "0")
    )
    second = _pof(
        "f-b-P1-median-c-B-0.pof", [[10.0, 11.0], [11.0, 10.0]], _metadata("B", "0")
    )
    pofs = [first, second]
    results = [evaluate_front(pof, filter_nondominated=False) for pof in pofs]
    rows = build_indicator_table(pofs, results)
    reference = scenario_references(pofs)[("P1", 2, 2)]
    assert rows[0].hv == pytest.approx(compute_hv(first.points, reference=reference))
    assert rows[0].hv != pytest.approx(results[0].hv)
    untouched = build_indicator_table(pofs, results, scenario_reference=False)
    assert [row.hv for row in untouched] == pytest.approx([r.hv for r in results])


def test_indicator_result_keeps_the_reference_it_used() -> None:
    pof = _pof("f-b-P1.pof", [[0.0, 1.0], [1.0, 0.0]], _metadata("A"))
    result = evaluate_front(pof, hv_modo="fijo", hv_punto_fijo=np.array([2.0, 2.0]))
    assert isinstance(result, IndicatorResult)
    assert result.hv_reference == pytest.approx([2.0, 2.0])
