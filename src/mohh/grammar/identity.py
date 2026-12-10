"""Stable identities for grammar resources and effective mapping settings."""

import json
from dataclasses import dataclass
from hashlib import sha256

from mohh.grammar.parser import Grammar


@dataclass(frozen=True)
class GrammarIdentity:
    grammar_id: str
    grammar_sha256: str
    start_symbol: str
    representation: str
    mapper_version: str
    primitive_registry_id: str


def identify_grammar(
    source: str,
    grammar: Grammar,
    *,
    representation: str,
    mapper_version: str,
    primitive_registry_id: str,
) -> GrammarIdentity:
    """Create a content identity without depending on filesystem paths."""
    if not representation or not mapper_version or not primitive_registry_id:
        raise ValueError("grammar identity metadata must be non-empty")
    content = source.encode("utf-8")
    grammar_sha256 = sha256(content).hexdigest()
    payload = {
        "grammar_sha256": grammar_sha256,
        "start_symbol": grammar.start,
        "representation": representation,
        "mapper_version": mapper_version,
        "primitive_registry_id": primitive_registry_id,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return GrammarIdentity(
        grammar_id=sha256(canonical.encode("utf-8")).hexdigest(),
        grammar_sha256=grammar_sha256,
        start_symbol=grammar.start,
        representation=representation,
        mapper_version=mapper_version,
        primitive_registry_id=primitive_registry_id,
    )


def fingerprint_grammar(grammar: Grammar) -> str:
    """Hash parsed grammar semantics, preserving production alternative order."""
    payload = {
        "start": grammar.start,
        "productions": [
            [symbol, [list(alternative) for alternative in grammar.productions[symbol]]]
            for symbol in sorted(grammar.productions)
        ],
    }
    canonical = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return sha256(canonical.encode("utf-8")).hexdigest()
