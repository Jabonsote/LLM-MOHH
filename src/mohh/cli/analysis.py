"""CLI use case for reports built from persisted observations."""

import argparse
import json

from mohh.analysis import build_report, summarize_numeric
from mohh.cli_io import load_json


def run_analysis_report(args: argparse.Namespace) -> None:
    """Read observations and print a reproducible JSON report."""
    document = load_json(args.observations)
    if not isinstance(document, dict) or not all(
        isinstance(values, list) for values in document.values()
    ):
        raise ValueError("observations must map metric names to lists")
    report = build_report(
        args.experiment_id,
        args.commit,
        {name: summarize_numeric(values) for name, values in document.items()},
    )
    print(json.dumps(report, sort_keys=True))
