"""Minimal CLI for inspecting a resolved scientific configuration."""

import argparse
import json
from pathlib import Path
from typing import Sequence

from mohh.identity import config_id


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mohh")
    commands = parser.add_subparsers(dest="command", required=True)
    identify = commands.add_parser(
        "identify", help="hash a resolved scientific JSON object"
    )
    identify.add_argument("configuration", type=Path)
    demo = commands.add_parser(
        "demo", help="run a small synthetic classical experiment"
    )
    demo.add_argument("--operator", choices=["cx", "pmx"], default="cx")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--output-dir", type=Path, required=True)
    verify = commands.add_parser("verify", help="verify a synthetic run manifest")
    verify.add_argument("manifest", type=Path)
    validate = commands.add_parser(
        "validate", help="validate synthetic run configuration"
    )
    validate.add_argument("configuration", type=Path)
    run = commands.add_parser("run", help="run a configured synthetic experiment")
    run.add_argument("configuration", type=Path)
    run.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            from mohh.demo import run_demo, save_run

            print(save_run(args.output_dir, run_demo(args.operator, args.seed)))
            return 0
        if args.command == "verify":
            from mohh.demo import verify_run

            if not verify_run(args.manifest):
                parser.error("manifest integrity verification failed")
            print("OK")
            return 0
        with args.configuration.open(encoding="utf-8") as stream:
            data = json.load(stream, object_pairs_hook=_unique_object)
        if not isinstance(data, dict):
            raise ValueError("configuration must be a JSON object")
        if args.command in {"validate", "run"}:
            from mohh.configuration import DemoConfig

            settings = DemoConfig.from_mapping(data)
            if args.command == "validate":
                print(json.dumps(settings.to_dict(), sort_keys=True))
                return 0
            from mohh.demo import run_experiment, save_run

            print(save_run(args.output_dir, run_experiment(settings)))
            return 0
        print(config_id(data))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0
