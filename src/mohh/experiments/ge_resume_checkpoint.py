"""Resolve the latest valid GE checkpoint from a run directory."""

from pathlib import Path

from mohh.grammar import Grammar, fingerprint_grammar
from mohh.infrastructure.checkpoints import (
    CheckpointIdentity,
    generation_snapshot,
    load_checkpoint,
)
from mohh.infrastructure.checkpoints.ge import load_checkpoint_for_verification
from mohh.search.ge.models import GEGenerationSnapshot

from .ge_run_documents import read_object


def latest_snapshot(
    source: Path, source_experiment_id: str, grammar: Grammar
) -> GEGenerationSnapshot:
    paths = (source / "checkpoints").glob("generation-*.json")
    candidates = sorted(paths, key=lambda path: _generation_number(path))
    for path in reversed(candidates):
        if path.is_symlink() or not path.is_file():
            continue
        checkpoint = read_object(path)
        identity_document = checkpoint.get("identity")
        protocol = (
            identity_document.get("protocol_version")
            if isinstance(identity_document, dict)
            else None
        )
        if not isinstance(protocol, str) or not protocol:
            protocol = "ge-search-7"
        schema = checkpoint.get("schema")
        identity = CheckpointIdentity(source_experiment_id, protocol)
        if (schema, protocol) == ("ge-checkpoint-14", "ge-search-7"):
            _, state = load_checkpoint(path, expected_identity=identity)
        else:
            _, state = load_checkpoint_for_verification(
                path, expected_identity=identity
            )
        if path.name != f"generation-{state.generation:04}.json":
            raise ValueError("checkpoint filename and generation disagree")
        snapshot = generation_snapshot(state)
        if snapshot.grammar_fingerprint != fingerprint_grammar(grammar):
            raise ValueError("checkpoint grammar does not match the run")
        return snapshot
    raise ValueError("no valid GE checkpoint is available")


def _generation_number(path: Path) -> int:
    suffix = path.stem.removeprefix("generation-")
    if not suffix.isdecimal():
        raise ValueError("invalid generation checkpoint filename")
    return int(suffix)
