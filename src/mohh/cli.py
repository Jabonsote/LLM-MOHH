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
        print(config_id(data))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0
