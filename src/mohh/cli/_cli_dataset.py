"""Dataset manifest commands for the CLI facade."""

import argparse
import json
from pathlib import Path
from typing import Any

from mohh.cli.io import load_json


def run_dataset(args: argparse.Namespace) -> None:
    """Generate or verify a dataset manifest."""
    source = args.entries if args.command == "dataset-manifest" else args.manifest
    document = load_json(source)
    if args.command == "dataset-manifest":
        _print_dataset_manifest(args.root, document)
        return
    _verify_dataset_manifest(args, document)


def _print_dataset_manifest(root: Path, document: Any) -> None:
    from mohh.data.datasets import build_manifest

    if not isinstance(document, list) or not all(
        isinstance(entry, dict) for entry in document
    ):
        raise ValueError("dataset entries must be a list of objects")
    print(json.dumps(build_manifest(root, document), indent=2))


def _verify_dataset_manifest(args: argparse.Namespace, document: Any) -> None:
    from mohh.data.datasets import matches_split_counts, verify_manifest

    if not isinstance(document, dict) or not verify_manifest(args.root, document):
        raise ValueError("dataset manifest verification failed")
    if (args.train_count is None) != (args.test_count is None):
        raise ValueError("both expected split counts must be specified")
    if args.train_count is not None and not matches_split_counts(
        document, train=args.train_count, test=args.test_count
    ):
        raise ValueError("dataset split counts do not match")
    print("OK")
