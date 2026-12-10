"""Search-method registry: CLI names, action arguments and dispatch."""

import argparse

import pytest

from mohh.cli.search_methods import SEARCH_METHODS, search_method


def test_registered_methods_are_ge_and_llamea() -> None:
    assert set(SEARCH_METHODS) == {"ge", "llamea"}


def test_each_method_declares_its_action_argument() -> None:
    assert search_method("ge").action_argument == "search_action"
    assert search_method("llamea").action_argument == "llamea_action"


def test_unknown_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown search method"):
        search_method("does-not-exist")


def test_dispatch_uses_the_registered_handler(monkeypatch) -> None:
    from mohh.cli import _cli_dispatch

    calls: list[str] = []
    monkeypatch.setattr(
        "mohh.cli.ge.run_ge_command", lambda args: calls.append(args.search_method)
    )
    args = argparse.Namespace(search_method="ge")
    _cli_dispatch._search(args)
    assert calls == ["ge"]


def test_registry_is_immutable() -> None:
    with pytest.raises(TypeError):
        SEARCH_METHODS["new"] = None  # type: ignore[index]
