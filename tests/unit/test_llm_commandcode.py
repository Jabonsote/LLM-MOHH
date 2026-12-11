"""Command Code headless provider: subprocess contract for fast tests."""

import subprocess
from types import SimpleNamespace

import pytest

from mohh.infrastructure.llm_commandcode import CommandCodeProvider
from mohh.infrastructure.llm_contracts import LlmRequest
from mohh.infrastructure.llm_replay import LlmProviderError


def _fake_run_factory(stdout: str, returncode: int = 0):
    def fake_run(command, **kwargs):
        assert command[0] == "cmd"
        assert command[1] == "-p"
        assert command[3:] == ["--model", "meta/muse-ember-1.1:free"]
        return SimpleNamespace(
            returncode=returncode,
            stdout=stdout,
            stderr="" if returncode == 0 else "boom",
        )

    return fake_run


def test_commandcode_provider_completes_and_records(monkeypatch) -> None:
    provider = CommandCodeProvider("meta/muse-ember-1.1:free")
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run_factory("def crossover(a, b, s):\n    return a, b\n"),
    )
    request = LlmRequest("prompt", "meta/muse-ember-1.1:free", request_id="r-0")
    response = provider.complete(request)
    assert "def crossover" in response.text
    assert provider.response_records[0] is response
    assert provider.attempt_records[0].status == "completed"


def test_commandcode_provider_rejects_empty_output(monkeypatch) -> None:
    provider = CommandCodeProvider("meta/muse-ember-1.1:free")
    monkeypatch.setattr(subprocess, "run", _fake_run_factory("   \n"))
    request = LlmRequest("prompt", "meta/muse-ember-1.1:free", request_id="r-1")
    with pytest.raises(LlmProviderError):
        provider.complete(request)
    assert provider.attempt_records[0].status == "error"


def test_commandcode_provider_validates_model_and_timeout() -> None:
    with pytest.raises(ValueError, match="model is required"):
        CommandCodeProvider(" ")
    with pytest.raises(ValueError, match="timeout"):
        CommandCodeProvider("meta/muse-ember-1.1:free", timeout_seconds=0)
