"""Tests for compact progress-status helpers."""

from dataclasses import dataclass
from pathlib import Path

from mohh.experiments.status_observability import (
    classify_failures,
    compact_id_list,
    compact_values,
    derive_accept_reason,
    failure_count,
    id_digest,
    relative_artifact_path,
    source_preview,
    status_float,
    status_int,
)


@dataclass(frozen=True)
class _Source:
    source: str
    function_name: str = "crossover"


@dataclass(frozen=True)
class _Failure:
    stage: str
    cause_type: str


@dataclass(frozen=True)
class _State:
    accepted: tuple[bool, ...]
    accept_equal: bool = False


def test_relative_artifact_path_is_relative_to_run_directory(tmp_path: Path) -> None:
    assert (
        relative_artifact_path(tmp_path, "operators", "best.py") == "operators/best.py"
    )
    assert (
        relative_artifact_path(tmp_path, "operators", "generation-0000/abc.py")
        == "operators/generation-0000/abc.py"
    )


def test_relative_artifact_path_rejects_bad_inputs(tmp_path: Path) -> None:
    cases = (("bad", "x"), ("operators", "/tmp/x"), ("operators", "../x"))
    for category, name in cases:
        try:
            relative_artifact_path(tmp_path, category, name)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {category}/{name}")


def test_compact_values_and_ids() -> None:
    assert compact_values([1.0, 2.5]) == "1.0,2.5"
    assert compact_values([]) == "-"
    assert compact_values(None) == "-"
    assert compact_id_list(["a", "b", "c"], limit=2) == "a,b,+1"
    assert id_digest(["a", "b"]) == id_digest(["a", "b"])
    assert id_digest(["a", "b"]) != id_digest(["b", "a"])


def test_source_preview_uses_in_memory_artifact() -> None:
    artifact = _Source("import numpy\n\ndef crossover(x, y):\n    return x\n")
    assert source_preview(artifact) == "def_crossover(x,_y):"
    assert source_preview(_Source("x = 1")) == "def_crossover(...)"


def test_failure_classification_and_reason() -> None:
    failures = (
        _Failure("validation", "SyntaxError"),
        _Failure("provider", "Timeout"),
        _Failure("validation", "SyntaxError"),
    )
    grouped = classify_failures(failures)
    assert grouped == {"provider:Timeout": 1, "validation:SyntaxError": 2}
    assert failure_count(grouped, "syntax") == 2
    assert derive_accept_reason(_State((True,)), (2.0, 1.0)) == "improved"
    assert derive_accept_reason(_State((True,), True), (1.0, 1.0)) == "equal"
    assert derive_accept_reason(_State((False,)), (2.0, 1.0)) == "rejected"
    assert derive_accept_reason(_State(()), ()) == "unknown"


def test_status_coercion() -> None:
    status = {"n": "3", "bad": "-", "f": "1.5"}
    assert status_int(status, "n") == 3
    assert status_int(status, "missing", 7) == 7
    assert status_int(status, "bad") == 0
    assert status_float(status, "f") == 1.5
    assert status_float(status, "bad", 2.0) == 2.0
