"""Thin command-line facade over framework use cases."""

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from mohh.cli_io import load_json
from mohh.cli_parser import build_parser
from mohh.identity import config_id


def _configuration(path: Path) -> dict[str, Any]:
    data = load_json(path)
    if not isinstance(data, dict):
        raise ValueError("configuration must be a JSON object")
    return data


def _run_configuration(args: argparse.Namespace) -> None:
    from mohh.configuration import DemoConfig

    settings = DemoConfig.from_mapping(_configuration(args.configuration))
    if args.command == "validate":
        print(json.dumps(settings.to_dict(), sort_keys=True))
        return
    from mohh.demo import run_experiment, save_run

    print(save_run(args.output_dir, run_experiment(settings)))


def _run_dataset(args: argparse.Namespace) -> None:
    source = args.entries if args.command == "dataset-manifest" else args.manifest
    document = load_json(source)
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _dispatch(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


def _dispatch(args: argparse.Namespace) -> None:
    handlers = {
        "identify": _identify,
        "demo": _demo,
        "verify": _verify,
        "dataset-manifest": _run_dataset,
        "dataset-verify": _run_dataset,
        "analysis-report": _analysis,
        "grammar": _grammar,
        "operator": _operator,
        "search": _search,
        "evaluate": _evaluate,
    }
    if args.command in handlers:
        handlers[args.command](args)
    else:
        _run_configuration(args)


def _identify(args: argparse.Namespace) -> None:
    print(config_id(_configuration(args.configuration)))


def _demo(args: argparse.Namespace) -> None:
    from mohh.demo import run_demo, save_run

    print(save_run(args.output_dir, run_demo(args.operator, args.seed)))


def _verify(args: argparse.Namespace) -> None:
    from mohh.demo import verify_run

    if not verify_run(args.manifest):
        raise ValueError("manifest integrity verification failed")
    print("OK")


def _analysis(args: argparse.Namespace) -> None:
    from mohh.cli_analysis import run_analysis_report

    run_analysis_report(args)


def _grammar(args: argparse.Namespace) -> None:
    from mohh.cli_grammar import run_grammar_command

    run_grammar_command(args)


def _operator(args: argparse.Namespace) -> None:
    from mohh.cli_operator import run_operator_command

    run_operator_command(args)


def _search(args: argparse.Namespace) -> None:
    if args.search_method == "llamea":
        from mohh.cli_llamea import run_llamea_command

        run_llamea_command(args)
        return
    from mohh.cli_ge import run_ge_command

    run_ge_command(args)


def _evaluate(args: argparse.Namespace) -> None:
    from mohh.cli_final import run_final_command

    run_final_command(args)
