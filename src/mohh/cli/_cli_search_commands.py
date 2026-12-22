"""Search subcommands for the public CLI parser.

Method names, help texts and handlers live in ``mohh.cli.search_methods``;
this module only attaches each registered method's actions to its subparser.
"""

from pathlib import Path
from typing import Any


def add_ge_method(methods: Any) -> None:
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


def add_llamea_method(methods: Any) -> None:
    llamea = methods.add_parser("llamea", help="run LLaMEA operator search")
    actions = llamea.add_subparsers(dest="llamea_action", required=True)
    validate = actions.add_parser(
        "validate", help="validate a LLaMEA experiment configuration"
    )
    validate.add_argument("configuration", type=Path)
    run = actions.add_parser("run", help="execute a LLaMEA experiment")
    run.add_argument("configuration", type=Path)
    run.add_argument("--output-dir", type=Path, required=True)
    resume = actions.add_parser(
        "resume", help="resume an interrupted prior screening or LLaMEA search"
    )
    resume.add_argument("run_dir", type=Path)
    resume.add_argument("--configuration", type=Path, required=True)
    resume.add_argument("--output-dir", type=Path, required=True)
