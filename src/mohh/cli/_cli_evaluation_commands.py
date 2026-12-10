"""Evaluation subcommands for the public CLI parser."""

from pathlib import Path
from typing import Any

_ARTIFACT_HELP = "GE/LLaMEA run directory containing content-addressed operators"


def add_evaluation_commands(commands: Any) -> None:
    evaluate = commands.add_parser("evaluate", help="run scientific evaluations")
    evaluation_types = evaluate.add_subparsers(dest="evaluation_type", required=True)
    final = evaluation_types.add_parser("final", help="run final evaluation")
    actions = final.add_subparsers(dest="final_action", required=True)
    validate = actions.add_parser("validate", help="validate final evaluation config")
    validate.add_argument("configuration", type=Path)
    run = actions.add_parser("run", help="execute final evaluation")
    run.add_argument("configuration", type=Path)
    run.add_argument("--output-dir", type=Path, required=True)
    _add_operator_artifact_dirs(run)
    resume = actions.add_parser("resume", help="resume a partial final evaluation")
    resume.add_argument("run_dir", type=Path)
    resume.add_argument("--output-dir", type=Path, required=True)
    _add_operator_artifact_dirs(resume)


def _add_operator_artifact_dirs(command: Any) -> None:
    command.add_argument(
        "--operator-artifact-dir",
        type=Path,
        action="append",
        default=[],
        help=_ARTIFACT_HELP,
    )
