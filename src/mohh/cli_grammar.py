"""CLI use cases for grammar inspection and validation."""

import argparse
import json
from dataclasses import asdict

from mohh.characterization.grammar import analyze_grammar
from mohh.grammar import parse_bnf
from mohh.grammar.validation import validate_grammar


def run_grammar_command(args: argparse.Namespace) -> None:
    """Execute one grammar command using the public grammar API."""
    grammar = parse_bnf(args.grammar.read_text(encoding="utf-8"))
    validate_grammar(grammar)
    if args.grammar_command == "validate":
        print("OK")
        return
    print(json.dumps(asdict(analyze_grammar(grammar)), sort_keys=True))
