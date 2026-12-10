"""Stable identities attached to passive mapper observations."""

from collections.abc import Callable
from dataclasses import replace

from mohh.core.identity import config_id
from mohh.grammar.identity import fingerprint_grammar
from mohh.grammar.observability import MappingEvent
from mohh.grammar.parser import Grammar


def validate_optional_identity(identity: str | None, label: str) -> None:
    if identity is not None and (not isinstance(identity, str) or not identity.strip()):
        raise ValueError(f"{label} identity must be a nonempty string")


def identify_phenotype(tokens: tuple[str, ...]) -> str:
    return config_id({"schema": "ge-phenotype-v1", "tokens": list(tokens)})


def identified_observer(
    observer: Callable[[MappingEvent], None] | None,
    grammar: Grammar,
    genome: tuple[int, ...],
    mapping_id: str | None,
    grammar_id: str | None,
) -> tuple[Callable[[MappingEvent], None] | None, str | None, str | None]:
    if observer is None:
        return None, None, None
    grammar_fingerprint = fingerprint_grammar(grammar)
    genotype_id = config_id({"schema": "ge-genotype-v1", "codons": list(genome)})

    def identify(event: MappingEvent) -> None:
        observer(
            replace(
                event,
                mapping_id=mapping_id,
                grammar_id=grammar_id,
                grammar_fingerprint=grammar_fingerprint,
                genotype_id=genotype_id,
            )
        )

    return identify, grammar_fingerprint, genotype_id
