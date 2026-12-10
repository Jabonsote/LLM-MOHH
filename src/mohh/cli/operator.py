"""CLI use cases for semantic operator characterization."""

import argparse
import json
from dataclasses import asdict

from mohh.characterization.semantics import (
    characterize_operator,
    small_parent_bank,
)
from mohh.core.storage import write_new_text
from mohh.operators.permutation import permutation_pair


def run_operator_command(args: argparse.Namespace) -> None:
    """Characterize a trusted permutation operator using the shared benchmark."""
    if args.operator_command != "characterize":
        raise ValueError(f"unknown operator command: {args.operator_command}")
    result = characterize_operator(
        args.operator,
        permutation_pair(args.operator),
        small_parent_bank(),
        repetitions=args.repetitions,
        seed=args.seed,
    )
    payload = json.dumps(asdict(result), sort_keys=True)
    if args.output is None:
        print(payload)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_new_text(args.output, payload + "\n")
    print(args.output)
