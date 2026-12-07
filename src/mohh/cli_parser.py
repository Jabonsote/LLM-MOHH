"""Argument parser construction for the public CLI."""

import argparse
from pathlib import Path
from typing import Any

from mohh.operators.permutation import available_operators


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mohh")
    commands = parser.add_subparsers(dest="command", required=True)
    identify = commands.add_parser(
        "identify", help="hash a resolved scientific JSON object"
    )
    identify.add_argument("configuration", type=Path)
    demo = commands.add_parser(
        "demo", help="run a small synthetic classical experiment"
    )
    demo.add_argument("--operator", choices=available_operators(), default="cx")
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
    _add_dataset_commands(commands)
    _add_operator_commands(commands)
    report = commands.add_parser("analysis-report", help="build a JSON analysis report")
    report.add_argument("observations", type=Path)
    report.add_argument("--experiment-id", required=True)
    report.add_argument("--commit", required=True)
    _add_grammar_commands(commands)
    _add_search_commands(commands)
    _add_evaluation_commands(commands)
    return parser


def _add_search_commands(commands: Any) -> None:
    search = commands.add_parser("search", help="run configured scientific search")
    methods = search.add_subparsers(dest="search_method", required=True)
    ge = methods.add_parser("ge", help="run grammatical evolution")
    actions = ge.add_subparsers(dest="search_action", required=True)
    for name in ("validate", "run"):
        command = actions.add_parser(name)
        command.add_argument("configuration", type=Path)
        if name == "run":
            command.add_argument("--output-dir", type=Path, required=True)
    resume = actions.add_parser("resume", help="continue an interrupted GE run")
    resume.add_argument("run_dir", type=Path)
    resume.add_argument("--output-dir", type=Path, required=True)
    verify = actions.add_parser("verify")
    verify.add_argument("run_dir", type=Path)

    llamea = methods.add_parser("llamea", help="run LLaMEA operator search")
    llamea_actions = llamea.add_subparsers(dest="llamea_action", required=True)
    validate = llamea_actions.add_parser(
        "validate", help="validate a LLaMEA experiment configuration"
    )
    validate.add_argument("configuration", type=Path)
    run = llamea_actions.add_parser("run", help="execute a LLaMEA experiment")
    run.add_argument("configuration", type=Path)
    run.add_argument("--output-dir", type=Path, required=True)
    resume = llamea_actions.add_parser(
        "resume", help="restart an interrupted strong-prior screening"
    )
    resume.add_argument("run_dir", type=Path)
    resume.add_argument("--configuration", type=Path, required=True)
    resume.add_argument("--output-dir", type=Path, required=True)


def _add_evaluation_commands(commands: Any) -> None:
    evaluate = commands.add_parser("evaluate", help="run scientific evaluations")
    evaluation_types = evaluate.add_subparsers(dest="evaluation_type", required=True)
    final = evaluation_types.add_parser("final", help="run final evaluation")
    actions = final.add_subparsers(dest="final_action", required=True)
    validate = actions.add_parser("validate", help="validate final evaluation config")
    validate.add_argument("configuration", type=Path)
    run = actions.add_parser("run", help="execute final evaluation")
    run.add_argument("configuration", type=Path)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument(
        "--operator-artifact-dir",
        type=Path,
        action="append",
        default=[],
        help="GE/LLaMEA run directory containing content-addressed operators",
    )
    resume = actions.add_parser("resume", help="resume a partial final evaluation")
    resume.add_argument("run_dir", type=Path)
    resume.add_argument("--output-dir", type=Path, required=True)
    resume.add_argument(
        "--operator-artifact-dir",
        type=Path,
        action="append",
        default=[],
        help="GE/LLaMEA run directory containing content-addressed operators",
    )


def _add_grammar_commands(commands: Any) -> None:
    grammar = commands.add_parser("grammar", help="inspect BNF grammars")
    subcommands = grammar.add_subparsers(dest="grammar_command", required=True)
    for name in ("inspect", "validate", "sample", "compare", "random-walk"):
        command = subcommands.add_parser(name)
        command.add_argument("grammar", type=Path)
        if name == "compare":
            command.add_argument("other", type=Path)
        if name == "sample":
            command.add_argument("--samples", type=int, default=100)
            command.add_argument("--genome-length", type=int, default=16)
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--output", type=Path)
        if name == "random-walk":
            command.add_argument("--genome", nargs="+", type=int, required=True)
            command.add_argument("--steps", type=int, default=10)
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--output", type=Path)


def _add_operator_commands(commands: Any) -> None:
    operator = commands.add_parser("operator", help="characterize operators")
    subcommands = operator.add_subparsers(dest="operator_command", required=True)
    characterize = subcommands.add_parser("characterize")
    characterize.add_argument(
        "--operator", choices=available_operators(), required=True
    )
    characterize.add_argument("--repetitions", type=int, default=2)
    characterize.add_argument("--seed", type=int, default=11)
    characterize.add_argument("--output", type=Path)


def _add_dataset_commands(commands: Any) -> None:
    dataset = commands.add_parser(
        "dataset-manifest", help="inspect a local dataset split"
    )
    dataset.add_argument("entries", type=Path)
    dataset.add_argument("--root", type=Path, required=True)
    verify = commands.add_parser("dataset-verify", help="verify a dataset manifest")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("--root", type=Path, required=True)
    verify.add_argument("--train-count", type=int)
    verify.add_argument("--test-count", type=int)
