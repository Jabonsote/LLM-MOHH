"""Search subcommands for the public CLI parser."""

from pathlib import Path
from typing import Any


def add_search_commands(commands: Any) -> None:
    search = commands.add_parser("search", help="run configured scientific search")
    methods = search.add_subparsers(dest="search_method", required=True)
    _add_ge_method(methods)
    _add_llamea_method(methods)


def _add_ge_method(methods: Any) -> None:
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


def _add_llamea_method(methods: Any) -> None:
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
        "resume", help="restart an interrupted strong-prior screening"
    )
    resume.add_argument("run_dir", type=Path)
    resume.add_argument("--configuration", type=Path, required=True)
    resume.add_argument("--output-dir", type=Path, required=True)
