"""Structural integrity checks for persisted GE experiment runs."""

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

from mohh.experiments.ge_checkpoint_verification import verify_checkpoint
from mohh.experiments.ge_legacy_verification import verify_legacy_run_documents
from mohh.experiments.ge_operator_artifacts import verify_ge_operator_artifacts
from mohh.experiments.ge_run_documents import (
    contained_file,
    read_object,
    verify_run_documents,
)
from mohh.experiments.ge_run_validation import (
    _valid_checkpoint_record,
    _valid_result_record,
)


def verify_run(directory: Path) -> bool:
    try:
        if directory.is_symlink() or not contained_file(directory, "run.json"):
            return False
        document = read_object(directory / "run.json")
        schema = document.get("schema")
        extra_fields = set(document) - _RUN_FIELDS
        if (
            not _RUN_FIELDS <= set(document)
            or not extra_fields.issubset(_OPTIONAL_RUN_FIELDS)
            or schema
            not in {
                "ge-run-1",
                "ge-run-2",
                "ge-run-3",
                "ge-run-4",
                "ge-run-5",
                "ge-run-6",
                "ge-run-7",
            }
        ):
            return False
        if document.get("content_sha256") != artifact_hash(document):
            return False
        if "historical_selection" in document and not _valid_historical_selection(
            document["historical_selection"], document["result"]
        ):
            return False
        if "moea_strategy_report" in document and not _valid_strategy_report(
            document["moea_strategy_report"]
        ):
            return False
        return _verify_references(directory, document)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        json.JSONDecodeError,
    ):
        return False


def artifact_hash(document: dict[str, Any]) -> str:
    unsigned = {
        key: value for key, value in document.items() if key != "content_sha256"
    }
    encoded = json.dumps(
        unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _verify_references(directory: Path, document: dict[str, Any]) -> bool:
    checkpoint = document["checkpoint"]
    if not _valid_checkpoint_record(checkpoint):
        return False
    if not _valid_result_record(document["result"], document["schema"]):
        return False
    relative = PurePosixPath(checkpoint["path"])
    if relative.is_absolute() or ".." in relative.parts:
        return False
    checkpoint_path = directory.joinpath(*relative.parts)
    current = directory
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            return False
    if not checkpoint_path.resolve().is_relative_to(directory.resolve()):
        return False
    config = verify_run_documents(directory, document)
    if config is None:
        config = verify_legacy_run_documents(directory, checkpoint_path, document)
    return (
        config is not None
        and verify_checkpoint(directory, checkpoint_path, checkpoint, document, config)
        and (
            document["schema"] != "ge-run-7"
            or verify_ge_operator_artifacts(directory, document["result"])
        )
    )


def _valid_historical_selection(value: object, result: object) -> bool:
    """Check the finalist tournament metadata against the published result."""
    if not isinstance(value, dict) or not isinstance(result, dict):
        return False
    expected = {
        "selection",
        "reference",
        "fronts_reused",
        "reevaluation",
        "ranking_snapshot_id",
        "candidate_ids",
        "ranks",
        "fitness",
        "instance_nadirs",
        "instance_hypervolumes",
        "representative_ids",
    }
    if set(value) != expected:
        return False
    if value["selection"] != "top-k-per-generation":
        return False
    if value["reference"] != "1.1 x nadir(CNDF(finalists))":
        return False
    if value["fronts_reused"] is not True or value["reevaluation"] is not False:
        return False
    representatives = result.get("representatives")
    if not isinstance(representatives, dict):
        return False
    return bool(value["representative_ids"] == {
        "Best": representatives.get("best"),
        "Middle": representatives.get("middle"),
        "Worst": representatives.get("worst"),
    })


def _valid_strategy_report(value: object) -> bool:
    """Validate the optional rotating-strategy audit without redoing science."""
    if not isinstance(value, dict):
        return False
    required = {
        "schema",
        "strategy",
        "final_generation",
        "selection",
        "global",
        "by_moea",
    }
    return (
        set(value) == required
        and value["schema"] == "ge-rotating-moea-robust-1"
        and isinstance(value["strategy"], dict)
        and type(value["final_generation"]) is int
        and value["final_generation"] >= 0
        and value["selection"] == "minimum_mean_rank_across_moeas"
        and isinstance(value["global"], dict)
        and isinstance(value["by_moea"], dict)
        and bool(value["by_moea"])
    )


_RUN_FIELDS = {
    "schema",
    "experiment_id",
    "configuration",
    "provenance",
    "grammar_sha256",
    "result",
    "checkpoint",
    "content_sha256",
}
_OPTIONAL_RUN_FIELDS = {"historical_selection", "moea_strategy_report"}
