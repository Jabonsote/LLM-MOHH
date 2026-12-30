"""Tests for GE progress status diagnostics."""

from dataclasses import replace
from pathlib import Path

from mohh.experiments import ge_artifacts
from mohh.experiments.ge_artifacts import _record_ge_cost, _write_ge_progress_status
from mohh.grammar.mapping_support import MappingResult
from mohh.search.ge.configuration import GESearchConfig
from mohh.search.ge.core import Individual
from mohh.search.ge.models import GEGenerationSnapshot, GEVariationEvent


def _snapshot() -> GEGenerationSnapshot:
    genome = (1, 2, 3)
    mapping = MappingResult(
        phenotype=("move_right", "x"),
        genome=genome,
        used_codons=2,
        codon_cursor=2,
        unique_codon_positions_used=(0, 1),
        expansions=2,
        nodes=2,
        wraps=0,
        depth=2,
        invalid=False,
    )
    best = Individual(
        genome=genome,
        mapping=mapping,
        fitness=1.25,
        candidate_id="best-1",
    )
    second_genome = (2, 3, 4)
    second = Individual(
        genome=second_genome,
        mapping=MappingResult(
            phenotype=("reverse", "y"),
            genome=second_genome,
            used_codons=2,
            codon_cursor=2,
            unique_codon_positions_used=(0, 1),
            expansions=2,
            nodes=2,
            wraps=0,
            depth=2,
            invalid=False,
        ),
        fitness=2.0,
        candidate_id="second-1",
    )
    state = {
        "schema": "test",
        "context": {"instance_ids": ["i1", "i2"]},
        "ranking_indicator": "hypervolume",
        "active_cohort": ["best-1", "old-extreme"],
        "archives": {
            "i1": {
                "fronts": {
                    "best-1": [[10.0, 3.0]],
                    "old-extreme": [[1.0, 9.0], [9.0, 1.0]],
                },
                "nadir": [9.0, 9.0],
                "consolidated": [[1.0, 9.0], [9.0, 1.0]],
                "context_id": "ctx/i1",
            },
            "i2": {
                "fronts": {"best-1": [[2.0, 2.0]], "old-extreme": [[2.0, 2.0]]},
                "nadir": [2.0, 2.0],
                "consolidated": [[2.0, 2.0]],
                "context_id": "ctx/i2",
            },
        },
    }
    return GEGenerationSnapshot(
        generation=1,
        population=(best, second),
        evaluations=8,
        rng_state={},
        variation_events=(
            GEVariationEvent(0, ((1, 2, 3), (2, 3, 4)), ((1, 2, 3), (2, 3, 4))),
        ),
        search_config=GESearchConfig(generations=30, population_size=2),
        evaluation_state=state,
    )


def _read_status(directory: Path) -> dict[str, str]:
    text = (directory / "progress.status.txt").read_text(encoding="utf-8")
    return dict(item.split("=", 1) for item in text.strip().split(" "))


def test_ge_status_includes_phenotype_hash_and_nadir_diagnostics(
    tmp_path: Path,
) -> None:
    _write_ge_progress_status(tmp_path, _snapshot(), evaluations=42)
    fields = _read_status(tmp_path)
    view = (tmp_path / "progress.view.txt").read_text(encoding="utf-8")
    assert (tmp_path / "progress.txt").read_text(encoding="utf-8") == view
    assert fields["best_genome"] == "1,2,3"
    assert fields["best_phenotype"] == "move_right,x"
    assert len(fields["best_operator_sha256"]) == 64
    assert fields["archive_nadir"] == "9.0,9.0;2.0,2.0"
    assert fields["cohort_nadir"] == "9.0,9.0;2.0,2.0"
    assert fields["hv_zero_count"] == "1;0"
    assert fields["reference_source"] == "cohort"
    assert "MOHH | GE SEARCH" in view
    assert "generation   : 1 / 30" in view
    assert "(3.3%)" in view
    assert "best score" in view
    assert fields["cohort_size"] == "2"
    assert fields["active_cohort"] == "best-1,old-extreme"
    assert fields["reference_multiplier"] == "1.1"
    assert fields["reference_source"] == "cohort"


def test_ge_status_when_state_missing(tmp_path: Path) -> None:
    snapshot = replace(_snapshot(), evaluation_state=None)
    _write_ge_progress_status(tmp_path, snapshot, evaluations=0)
    fields = _read_status(tmp_path)
    assert fields["best_phenotype"] == "move_right,x"
    assert fields["reference_source"] == "cohort"
    assert "archive_nadir" not in fields


def test_ge_progress_survives_cost_tracker_failure(tmp_path: Path, monkeypatch) -> None:
    class BrokenTracker:
        def record(self, *args, **kwargs):
            raise RuntimeError("telemetry unavailable")

    monkeypatch.setitem(ge_artifacts._GE_COSTS, str(tmp_path.resolve()), BrokenTracker())
    _record_ge_cost(tmp_path, _snapshot())
    assert (tmp_path / "progress.txt").exists()
    assert "generation   : 1 / 30" in (tmp_path / "progress.txt").read_text()
