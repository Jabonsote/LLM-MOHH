"""CLI use cases for grammar inspection and validation."""

import argparse
import json
from dataclasses import asdict

from mohh.characterization.grammar import analyze_grammar
from mohh.characterization.probabilities import modulo_probabilities
from mohh.characterization.random_walk import random_walk
from mohh.characterization.sampling import (
    sample_genomes,
    sampling_payload,
    save_sampling,
)
from mohh.grammar import parse_bnf
from mohh.grammar.identity import identify_grammar
from mohh.grammar.parser import Grammar
from mohh.grammar.validation import validate_grammar
from mohh.storage import write_new_text


def run_grammar_command(args: argparse.Namespace) -> None:
    """Execute one grammar command using the public grammar API."""
    grammar = parse_bnf(args.grammar.read_text(encoding="utf-8"))
    validate_grammar(grammar)
    if args.grammar_command == "validate":
        print("OK")
        return
    if args.grammar_command == "sample":
        source = args.grammar.read_text(encoding="utf-8")
        observations, summary = sample_genomes(
            grammar,
            samples=args.samples,
            genome_length=args.genome_length,
            seed=args.seed,
        )
        payload = sampling_payload(
            observations,
            summary,
            grammar_id=identify_grammar(
                source,
                grammar,
                representation="permutation",
                mapper_version="bounded-v1",
                primitive_registry_id="default",
            ).grammar_id,
            seed=args.seed,
            genome_length=args.genome_length,
        )
        if args.output is not None:
            save_sampling(args.output, payload)
        print(json.dumps(payload, sort_keys=True, default=asdict))
        return
    if args.grammar_command == "compare":
        other = parse_bnf(args.other.read_text(encoding="utf-8"))
        validate_grammar(other)
        print(json.dumps(_comparison(grammar, other), sort_keys=True))
        return
    if args.grammar_command == "random-walk":
        walk_steps = random_walk(
            grammar,
            tuple(args.genome),
            steps=args.steps,
            seed=args.seed,
        )
        payload = {
            "schema_version": 1,
            "grammar_id": identify_grammar(
                args.grammar.read_text(encoding="utf-8"),
                grammar,
                representation="permutation",
                mapper_version="bounded-v1",
                primitive_registry_id="default",
            ).grammar_id,
            "seed": args.seed,
            "initial_genome": list(args.genome),
            "steps": args.steps,
            "observations": [asdict(item) for item in walk_steps],
        }
        serialized = json.dumps(payload, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_new_text(args.output, serialized + "\n")
        print(serialized)
        return
    print(json.dumps(asdict(analyze_grammar(grammar)), sort_keys=True))


def _comparison(first: Grammar, second: Grammar) -> dict[str, object]:
    first_metrics = asdict(analyze_grammar(first))
    second_metrics = asdict(analyze_grammar(second))
    symbols = sorted(set(first.productions) | set(second.productions))
    probabilities = {
        symbol: {
            "first": _probabilities(first, symbol),
            "second": _probabilities(second, symbol),
        }
        for symbol in symbols
    }
    return {
        "first": first_metrics,
        "second": second_metrics,
        "probabilities": probabilities,
    }


def _probabilities(grammar: Grammar, symbol: str) -> list[float] | None:
    choices = grammar.productions.get(symbol)
    if choices is None:
        return None
    return list(modulo_probabilities(len(choices)).probabilities)
