"""Verify a persisted GE checkpoint against its run document and config."""

from pathlib import Path
from typing import Any

from mohh.experiments.ge_legacy_verification import LEGACY_CHECKPOINTS
from mohh.experiments.ge_result_validation import validate_result_summary
from mohh.experiments.ge_run_documents import read_object
from mohh.grammar import fingerprint_grammar, parse_bnf
from mohh.infrastructure.checkpoints import CheckpointIdentity, load_checkpoint
from mohh.infrastructure.checkpoints.ge import load_checkpoint_for_verification


def verify_checkpoint(
    directory: Path,
    checkpoint_path: Path,
    checkpoint: dict[str, Any],
    document: dict[str, Any],
    config: dict[str, Any],
) -> bool:
    saved = read_object(checkpoint_path)
    if saved.get("checkpoint_sha256") != checkpoint["sha256"]:
        return False
    identity_document = saved.get("identity")
    if not isinstance(identity_document, dict):
        return False
    protocol = identity_document.get("protocol_version")
    if not isinstance(protocol, str) or not protocol:
        return False
    schema = saved.get("schema")
    pair = (schema, protocol)
    current_pair = ("ge-checkpoint-14", "ge-search-7")
    legacy = pair in LEGACY_CHECKPOINTS
    if (
        legacy
        and config.get("search", {}).get("variation_profile", "modern") != "modern"
    ):
        return False
    if pair != current_pair and not legacy:
        return False
    identity = CheckpointIdentity(document["experiment_id"], protocol)
    loader = load_checkpoint_for_verification if legacy else load_checkpoint
    _, state = loader(
        checkpoint_path,
        expected_identity=identity,
        **(
            {
                "legacy_variation_profile": config["search"].get(
                    "variation_profile", "modern"
                )
            }
            if legacy
            else {}
        ),
    )
    grammar = parse_bnf((directory / "grammar.bnf").read_text(encoding="utf-8"))
    return state.grammar_fingerprint == fingerprint_grammar(
        grammar
    ) and validate_result_summary(
        state,
        checkpoint,
        document["result"],
        config,
        require_representatives=document["schema"] != "ge-run-1",
        require_extended_results=document["schema"]
        in {"ge-run-3", "ge-run-4", "ge-run-5", "ge-run-6", "ge-run-7"},
        allow_legacy_verification=legacy,
    )
