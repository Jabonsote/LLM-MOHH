"""Command dispatch for the public CLI facade."""

import argparse

from ._cli_dataset import run_dataset
from ._cli_demo import demo, identify, run_configuration, verify


def dispatch(args: argparse.Namespace) -> None:
    """Route a parsed command to its handler."""
    handlers = {
        "identify": identify,
        "demo": demo,
        "verify": verify,
        "dataset-manifest": run_dataset,
        "dataset-verify": run_dataset,
        "analysis-report": _analysis,
        "grammar": _grammar,
        "operator": _operator,
        "search": _search,
        "evaluate": _evaluate,
    }
    if args.command in handlers:
        handlers[args.command](args)
    else:
        run_configuration(args)


def _analysis(args: argparse.Namespace) -> None:
    from mohh.cli.analysis import run_analysis_report

    run_analysis_report(args)


def _grammar(args: argparse.Namespace) -> None:
    from mohh.cli.grammar import run_grammar_command

    run_grammar_command(args)


def _operator(args: argparse.Namespace) -> None:
    from mohh.cli.operator import run_operator_command

    run_operator_command(args)


def _search(args: argparse.Namespace) -> None:
    if args.search_method == "llamea":
        from mohh.cli.llamea import run_llamea_command

        run_llamea_command(args)
        return
    from mohh.cli.ge import run_ge_command

    run_ge_command(args)


def _evaluate(args: argparse.Namespace) -> None:
    from mohh.cli.final import run_final_command

    run_final_command(args)
