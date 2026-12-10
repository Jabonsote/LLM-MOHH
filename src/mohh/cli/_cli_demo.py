"""Demo and configuration commands for the CLI facade."""

import argparse
import json
from pathlib import Path
from typing import Any

from mohh.cli.io import load_json
from mohh.core.identity import config_id


def configuration(path: Path) -> dict[str, Any]:
    """Load a configuration object as a JSON mapping."""
    data = load_json(path)
    if not isinstance(data, dict):
        raise ValueError("configuration must be a JSON object")
    return data


def identify(args: argparse.Namespace) -> None:
    """Print the content-addressed configuration identity."""
    print(config_id(configuration(args.configuration)))


def demo(args: argparse.Namespace) -> None:
    """Run and persist the synthetic demo experiment."""
    from mohh.demo.demo import run_demo, save_run

    print(save_run(args.output_dir, run_demo(args.operator, args.seed)))


def verify(args: argparse.Namespace) -> None:
    """Verify a persisted demo manifest."""
    from mohh.demo.demo import verify_run

    if not verify_run(args.manifest):
        raise ValueError("manifest integrity verification failed")
    print("OK")


def run_configuration(args: argparse.Namespace) -> None:
    """Validate or execute a demo configuration."""
    from mohh.configuration import DemoConfig

    settings = DemoConfig.from_mapping(configuration(args.configuration))
    if args.command == "validate":
        print(json.dumps(settings.to_dict(), sort_keys=True))
        return
    from mohh.demo.demo import run_experiment, save_run

    print(save_run(args.output_dir, run_experiment(settings)))
