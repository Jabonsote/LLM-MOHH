"""SIGTERM must follow LLaMEA's persisted-interruption path."""

import argparse
import signal

import pytest

from mohh.cli import llamea


def test_llamea_cli_translates_sigterm_to_keyboard_interrupt(monkeypatch):
    registered = []

    class StopAfterRegistration(Exception):
        pass

    def stop_loading(_path):
        raise StopAfterRegistration

    monkeypatch.setattr(
        llamea.signal,
        "signal",
        lambda signum, handler: registered.append((signum, handler)),
    )
    monkeypatch.setattr(llamea, "load_llamea_experiment_config", stop_loading)

    with pytest.raises(StopAfterRegistration):
        llamea.run_llamea_command(
            argparse.Namespace(configuration="unused.json", llamea_action="run")
        )

    assert len(registered) == 1
    assert registered[0][0] == signal.SIGTERM
    with pytest.raises(KeyboardInterrupt, match="LLaMEA search received SIGTERM"):
        registered[0][1](signal.SIGTERM, None)
