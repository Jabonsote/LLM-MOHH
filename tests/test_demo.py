"""Small end-to-end prototype checks, not historical regression."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from mohh.core.identity import config_id
from mohh.demo.demo import manifest_hash, run_demo, save_run, verify_run


@pytest.mark.parametrize("operator", ["cx", "pmx"])
def test_demo_is_repeatable_and_records_valid_solutions(operator):
    first = run_demo(operator, 42)
    assert first == run_demo(operator, 42)
    assert first["evaluations"] > 0
    assert first["solutions"]
    assert all(sorted(solution) == [0, 1, 2] for solution in first["solutions"])
    assert all(len(point) == 2 for point in first["front"])
    distance = first["configuration"]["distance"]
    flows = first["configuration"]["flows"]
    for solution, point in zip(first["solutions"], first["front"], strict=True):
        expected = [
            sum(
                flow[i][j] * distance[solution[i]][solution[j]]
                for i in range(3)
                for j in range(3)
            )
            for flow in flows
        ]
        assert point == expected
    for point in first["front"]:
        assert not any(
            all(other[i] <= point[i] for i in range(2))
            and any(other[i] < point[i] for i in range(2))
            for other in first["front"]
        )


def test_runs_do_not_overwrite(tmp_path):
    observation = run_demo("cx", 42)
    first = save_run(tmp_path, observation)
    second = save_run(tmp_path, observation)
    assert first != second
    assert verify_run(first)
    assert json.loads(first.read_text())["config_id"] == observation["config_id"]
    assert (
        json.loads(second.read_text())["run_id"]
        != json.loads(first.read_text())["run_id"]
    )
    schema_path = (
        Path(__file__).resolve().parents[1] / "schemas/demo-manifest.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(
        json.loads(first.read_text(encoding="utf-8"))
    )


def test_verify_detects_modified_results(tmp_path):
    path = save_run(tmp_path, run_demo("cx", 42))
    payload = json.loads(path.read_text())
    payload["front"][0][0] += 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not verify_run(path)


def test_manifest_serialization_failure_leaves_no_partial_file(tmp_path):
    observation = run_demo("cx", 42)
    observation["front"] = [[float("nan"), 0]]
    with pytest.raises(ValueError):
        save_run(tmp_path, observation)
    assert list(tmp_path.iterdir()) == []


def test_manifest_without_lock_provenance_is_not_saved(tmp_path):
    observation = run_demo("cx", 42)
    observation["experiment_id"] = None
    with pytest.raises(ValueError, match="lockfile"):
        save_run(tmp_path, observation)
    assert list(tmp_path.iterdir()) == []


def test_verify_rejects_inconsistent_data_provenance(tmp_path):
    path = save_run(tmp_path, run_demo("cx", 42))
    payload = json.loads(path.read_text())
    payload["configuration"]["distance"][0][1] += 1
    payload["config_id"] = config_id(payload["configuration"])
    payload["content_sha256"] = manifest_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not verify_run(path)


def test_verify_rejects_structurally_invalid_manifest_with_valid_checksum(tmp_path):
    path = save_run(tmp_path, run_demo("cx", 42))
    payload = json.loads(path.read_text())
    payload["front"] = []
    payload["content_sha256"] = manifest_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not verify_run(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provenance", {"dataset_sha256": "0" * 64}),
        ("solutions", [[0], [1]]),
    ],
)
def test_verify_rejects_invalid_manifest_shapes_with_valid_checksum(
    tmp_path, field, value
):
    path = save_run(tmp_path, run_demo("cx", 42))
    payload = json.loads(path.read_text())
    payload[field] = value
    payload["content_sha256"] = manifest_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not verify_run(path)


def test_verify_rejects_non_finite_front_with_valid_checksum(tmp_path):
    path = save_run(tmp_path, run_demo("cx", 42))
    payload = json.loads(path.read_text())
    payload["front"][0][0] = "not-a-number"
    payload["content_sha256"] = manifest_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not verify_run(path)


def test_verify_rejects_duplicate_json_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"content_sha256": "a", "content_sha256": "b"}')
    assert not verify_run(path)


def test_cli_writes_a_synthetic_manifest(tmp_path):
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from mohh.cli.main import main; main()",
            "demo",
            "--operator",
            "pmx",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    manifest = json.loads(
        (tmp_path / completed.stdout.strip().split("/")[-1]).read_text()
    )
    assert manifest["configuration"]["operator"] == "pmx"
    assert manifest["front"]


def test_cli_validates_and_runs_config(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"operator":"pmx","generations":2}', encoding="utf-8")
    command = [sys.executable, "-c", "from mohh.cli.main import main; main()"]
    validated = subprocess.run(
        [*command, "validate", str(config)], capture_output=True, text=True, check=True
    )
    assert json.loads(validated.stdout)["seed"] == 42
    completed = subprocess.run(
        [*command, "run", str(config), "--output-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    manifest = json.loads(Path(completed.stdout.strip()).read_text())
    assert manifest["configuration"]["generations"] == 2
