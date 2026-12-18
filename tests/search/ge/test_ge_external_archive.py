"""Tests for the reporting-only GE external archive."""

import json
from dataclasses import replace

import numpy as np

from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import CandidateInstanceResult
from mohh.experiments.ge_external_archive import GEExternalArchive
from mohh.grammar import map_genome, parse_bnf
from mohh.ranking import RankingSnapshot
from mohh.search.ge.core import Individual


def _individual(grammar, candidate_id: str, codon: int) -> Individual:
    genome = (codon,)
    return Individual(
        genome,
        map_genome(grammar, genome),
        fitness=1.0,
        candidate_id=candidate_id,
    )


def test_archive_records_all_observed_candidates_and_publishes_top_k(tmp_path):
    grammar = parse_bnf("<start> ::= cx | pmx | ox")
    context = EvaluationContext("ctx", ("instance",), "moead", 7, "budget")
    candidates = tuple(
        _individual(grammar, candidate_id, codon)
        for candidate_id, codon in (("initial:0", 0), ("child:0", 1), ("child:1", 2))
    )
    ranking = RankingSnapshot(
        tuple(item.candidate_id for item in candidates),
        np.empty((0, 0)),
        np.empty((0,)),
        {},
        {"initial:0": 3.0, "child:0": 1.0, "child:1": 2.0},
        {"initial:0": 3.0, "child:0": 1.0, "child:1": 2.0},
        evaluation_context=context,
        indicator="hypervolume",
        indicator_values={"initial:0": 3.0, "child:0": 1.0, "child:1": 2.0},
        instance_ranks={"instance": {"initial:0": 3.0, "child:0": 1.0, "child:1": 2.0}},
        instance_indicator_values={
            "instance": {"initial:0": 3.0, "child:0": 1.0, "child:1": 2.0}
        },
        instance_nadirs={"instance": np.array([1.0, 1.0])},
        instance_archive_ids={"instance": "archive"},
    )
    evidence = {
        item.candidate_id: {
            "instance": CandidateInstanceResult(np.array([[1.0, 2.0]]), 1, 1, 1)
        }
        for item in candidates
    }
    archive = GEExternalArchive(tmp_path / "archive", size=2, seed=7, generations=1)

    archive.update(0, candidates, ranking, evidence, 3, context)
    assert archive.selection_ids == archive.finalist_ids

    records = sorted((tmp_path / "archive" / "records").glob("**/*.json"))
    assert len(records) == 3
    top = json.loads((tmp_path / "archive" / "generation-0000-top2.json").read_text())
    assert top["candidate_ids"] == ["child:0", "child:1"]
    assert top["ranking_indicator"] == "hypervolume"
    record = json.loads(records[0].read_text())
    assert record["evaluation_context"]["context_id"] == "ctx"

    final = replace(
        ranking,
        candidate_ids=("child:0", "child:1"),
        hypervolumes={"child:0": 1.0, "child:1": 2.0},
        ranks={"child:0": 1.0, "child:1": 2.0},
        fitness={"child:0": 1.0, "child:1": 2.0},
        indicator_values={"child:0": 1.0, "child:1": 2.0},
        instance_ranks={"instance": {"child:0": 1.0, "child:1": 2.0}},
        instance_indicator_values={
            "instance": {"child:0": 1.0, "child:1": 2.0}
        },
    )
    archive.publish_final_ranking(final, context)
    summary = json.loads(
        (tmp_path / "archive" / "historical-final-ranking.json").read_text()
    )
    assert summary["selection"] == "top-k-per-generation"
    assert summary["fronts_reused"] is True
    assert summary["reevaluation"] is False


def test_selection_ids_deduplicates_identical_operators(tmp_path) -> None:
    grammar = parse_bnf("<start> ::= cx | pmx | ox")
    context = EvaluationContext("ctx", ("instance",), "moead", 7, "budget")
    first = _individual(grammar, "a:0", 0)
    duplicate = _individual(grammar, "b:0", 0)
    candidates = (first, duplicate)
    ranking = RankingSnapshot(
        ("a:0", "b:0"),
        np.empty((0, 0)),
        np.empty((0,)),
        {},
        {"a:0": 1.0, "b:0": 2.0},
        {"a:0": 1.0, "b:0": 2.0},
        evaluation_context=context,
        indicator="hypervolume",
        indicator_values={"a:0": 1.0, "b:0": 2.0},
        instance_ranks={"instance": {"a:0": 1.0, "b:0": 2.0}},
        instance_indicator_values={"instance": {"a:0": 1.0, "b:0": 2.0}},
        instance_nadirs={"instance": np.array([1.0, 1.0])},
        instance_archive_ids={"instance": "archive"},
    )
    evidence = {
        item.candidate_id: {
            "instance": CandidateInstanceResult(np.array([[1.0, 2.0]]), 1, 1, 1)
        }
        for item in candidates
    }
    archive = GEExternalArchive(tmp_path / "archive", size=2, seed=7, generations=0)
    archive.update(0, candidates, ranking, evidence, 2, context)

    assert archive.finalist_ids == ("a:0", "b:0")
    assert archive.selection_ids == ("a:0",)
