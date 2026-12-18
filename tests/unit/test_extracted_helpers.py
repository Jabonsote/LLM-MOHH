"""Focused regression tests for extracted helper contracts."""

from pathlib import Path

import numpy as np
import pytest

from mohh.characterization._modulo_probabilities import (
    modulo_probabilities,
    validate_codon_values,
)
from mohh.characterization._sampling_validation_helpers import validate_counter
from mohh.evaluation._initial_population_hashing import canonical_json
from mohh.experiments._result_checkpoint_codec import array_payload
from mohh.experiments.result_validation import read_result_payload
from mohh.infrastructure._bubblewrap_command import bubblewrap_command
from mohh.ranking._archive_arrays import front
from mohh.ranking._input_validation import validated_fronts


def test_modulo_probabilities_partition_the_codon_space() -> None:
    result = modulo_probabilities(7, codon_values=256)
    assert sum(result.counts) == 256
    assert sum(result.probabilities) == pytest.approx(1.0)
    assert result.entropy_bits == pytest.approx(
        -sum(p * np.log2(p) for p in result.probabilities if p)
    )


def test_modulo_probabilities_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="alternatives"):
        modulo_probabilities(True)
    with pytest.raises(ValueError, match="codon_values"):
        modulo_probabilities(2, codon_values=0)


def test_validate_codon_values_and_counters_reject_booleans() -> None:
    with pytest.raises(ValueError, match="codon_values"):
        validate_codon_values(True)
    with pytest.raises(ValueError, match="counters"):
        validate_counter(False)


def test_canonical_json_is_deterministic_and_order_independent() -> None:
    first = canonical_json({"b": 1, "a": [2, 3]})
    second = canonical_json({"a": [2, 3], "b": 1})
    assert first == second
    assert first == b'{"a":[2,3],"b":1}'


def test_bubblewrap_command_mounts_read_only_roots_and_runs_source() -> None:
    command = bubblewrap_command("/usr/bin/bwrap", "print(1)")
    assert command[0] == "/usr/bin/bwrap"
    assert "--unshare-all" in command
    assert command.count("--ro-bind") == 4
    assert command[-2:] == ["-c", "print(1)"]


def test_archive_front_and_validated_fronts_preserve_error_contracts() -> None:
    matrix = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert np.array_equal(front(matrix), matrix)
    with pytest.raises(ValueError, match="nonempty finite matrix"):
        front(np.empty((0, 2)))
    with pytest.raises(ValueError, match="matching objective counts"):
        validated_fronts({"a": matrix, "b": np.array([[1.0, 2.0, 3.0]])}, ("a", "b"))


def test_array_payload_and_result_reader_handles_optional_data(
    tmp_path: Path,
) -> None:
    assert array_payload(None) is None
    assert array_payload(np.array([1, 2])) == {
        "dtype": "<i8",
        "shape": [2],
        "data": [1, 2],
    }
    path = tmp_path / "payload.json"
    path.write_text('{"a": 1}', encoding="utf-8")
    assert read_result_payload(path) == {"a": 1}
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_result_payload(path)
