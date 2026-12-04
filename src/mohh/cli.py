"""Minimal CLI for inspecting a resolved scientific configuration."""

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from mohh.identity import config_id
from mohh.operators.permutation import available_operators


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def _load(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=_unique_object)


def _add_demo_commands(commands: Any) -> None:
    demo = commands.add_parser(
        "demo", help="run a small synthetic classical experiment"
    )
    demo.add_argument("--operator", choices=available_operators(), default="cx")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--output-dir", type=Path, required=True)


def _add_dataset_commands(commands: Any) -> None:
    dataset = commands.add_parser(
        "dataset-manifest", help="inspect a local dataset split"
    )
    dataset.add_argument("entries", type=Path)
    dataset.add_argument("--root", type=Path, required=True)
    dataset_verify = commands.add_parser(
        "dataset-verify", help="verify a dataset manifest"
    )
    dataset_verify.add_argument("manifest", type=Path)
    dataset_verify.add_argument("--root", type=Path, required=True)
    dataset_verify.add_argument("--train-count", type=int)
    dataset_verify.add_argument("--test-count", type=int)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mohh")
    commands = parser.add_subparsers(dest="command", required=True)
    identify = commands.add_parser(
        "identify", help="hash a resolved scientific JSON object"
    )
    identify.add_argument("configuration", type=Path)
    _add_demo_commands(commands)
    verify = commands.add_parser("verify", help="verify a synthetic run manifest")
    verify.add_argument("manifest", type=Path)
    validate = commands.add_parser(
        "validate", help="validate synthetic run configuration"
    )
    validate.add_argument("configuration", type=Path)
    run = commands.add_parser("run", help="run a configured synthetic experiment")
    run.add_argument("configuration", type=Path)
    run.add_argument("--output-dir", type=Path, required=True)
    _add_dataset_commands(commands)
    return parser


def _run_demo(args: argparse.Namespace) -> None:
    from mohh.demo import run_demo, save_run

    print(save_run(args.output_dir, run_demo(args.operator, args.seed)))


def _verify_run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from mohh.demo import verify_run

    if not verify_run(args.manifest):
        parser.error("manifest integrity verification failed")
    print("OK")


def _run_dataset(args: argparse.Namespace) -> None:
    source = args.entries if args.command == "dataset-manifest" else args.manifest
    document = _load(source)
    if args.command == "dataset-manifest":
        _print_dataset_manifest(args.root, document)
        return
    _verify_dataset_manifest(args, document)


def _print_dataset_manifest(root: Path, document: Any) -> None:
    from mohh.datasets import build_manifest

    if not isinstance(document, list) or not all(
        isinstance(entry, dict) for entry in document
    ):
        raise ValueError("dataset entries must be a list of objects")
    print(json.dumps(build_manifest(root, document), indent=2))


def _verify_dataset_manifest(args: argparse.Namespace, document: Any) -> None:
    from mohh.datasets import matches_split_counts, verify_manifest

    if not isinstance(document, dict) or not verify_manifest(args.root, document):
        raise ValueError("dataset manifest verification failed")
    if (args.train_count is None) != (args.test_count is None):
        raise ValueError("both expected split counts must be specified")
    if args.train_count is not None and not matches_split_counts(
        document, train=args.train_count, test=args.test_count
    ):
        raise ValueError("dataset split counts do not match")
    print("OK")


def _run_configuration(args: argparse.Namespace) -> None:
    from mohh.configuration import DemoConfig

    data = _load(args.configuration)
    if not isinstance(data, dict):
        raise ValueError("configuration must be a JSON object")
    settings = DemoConfig.from_mapping(data)
    if args.command == "validate":
        print(json.dumps(settings.to_dict(), sort_keys=True))
        return
    from mohh.demo import run_experiment, save_run

    print(save_run(args.output_dir, run_experiment(settings)))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "identify":
            data = _load(args.configuration)
            if not isinstance(data, dict):
                raise ValueError("configuration must be a JSON object")
            print(config_id(data))
        elif args.command == "demo":
            _run_demo(args)
        elif args.command == "verify":
            _verify_run(args, parser)
        elif args.command in {"dataset-manifest", "dataset-verify"}:
            _run_dataset(args)
        else:
            _run_configuration(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0
