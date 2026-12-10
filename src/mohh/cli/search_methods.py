"""Registry of search methods exposed by the CLI.

Each entry declares the subcommand name, the argument that stores the
subcommand, the help text, the parser builder and the handler. Adding a
generator is one registration here plus its parser and handler.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

SearchParserBuilder = Callable[[Any], None]
SearchHandler = Callable[[Any], None]


@dataclass(frozen=True)
class SearchMethodRegistration:
    """One search method: its CLI shape and its handler."""

    name: str
    help: str
    action_argument: str
    add_parser: SearchParserBuilder
    run: SearchHandler

    def __post_init__(self) -> None:
        for value, label in (
            (self.name, "name"),
            (self.help, "help"),
            (self.action_argument, "action argument"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"search method {label} is required")
        if not callable(self.add_parser):
            raise ValueError("search method parser builder must be callable")
        if not callable(self.run):
            raise ValueError("search method handler must be callable")


def _run_ge(args: Any) -> None:
    from mohh.cli.ge import run_ge_command

    run_ge_command(args)


def _run_llamea(args: Any) -> None:
    from mohh.cli.llamea import run_llamea_command

    run_llamea_command(args)


def _add_ge_parser(methods: Any) -> None:
    from mohh.cli._cli_search_commands import add_ge_method

    add_ge_method(methods)


def _add_llamea_parser(methods: Any) -> None:
    from mohh.cli._cli_search_commands import add_llamea_method

    add_llamea_method(methods)


SEARCH_METHODS: Mapping[str, SearchMethodRegistration] = MappingProxyType(
    {
        "ge": SearchMethodRegistration(
            "ge", "run grammatical evolution", "search_action", _add_ge_parser, _run_ge
        ),
        "llamea": SearchMethodRegistration(
            "llamea",
            "run LLaMEA operator search",
            "llamea_action",
            _add_llamea_parser,
            _run_llamea,
        ),
    }
)


def search_method(name: str) -> SearchMethodRegistration:
    """Resolve a registered search method by name."""
    try:
        return SEARCH_METHODS[name]
    except KeyError as error:
        available = ", ".join(sorted(SEARCH_METHODS))
        raise ValueError(
            f"unknown search method {name!r}; available: {available}"
        ) from error


def add_search_commands(commands: Any) -> None:
    """Attach the ``search`` subcommand tree for every registered method."""
    search = commands.add_parser("search", help="run configured scientific search")
    methods = search.add_subparsers(dest="search_method", required=True)
    for registration in SEARCH_METHODS.values():
        registration.add_parser(methods)
