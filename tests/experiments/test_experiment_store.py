"""Hash layout, immutable metadata, and artifact integrity tests."""

import hashlib
import json

import pytest

from mohh.experiments.store import ExperimentStore


def test_store_separates_hash_identity_runs_and_artifact_categories(tmp_path):
    store = ExperimentStore(tmp_path / "experiments")
    configuration = {"method": "ge", "population": 4}
    provenance = {"code_sha256": "a" * 64}

    first = store.create_run(configuration, provenance, seed=11)
    second = store.create_run(configuration, provenance, seed=12)
    other = store.create_run({"method": "llamea"}, provenance, seed=11)

    assert first.experiment_id == second.experiment_id
    assert first.directory.parent.parent.name == first.experiment_id
    assert first.experiment_id != other.experiment_id
    assert first.run_id != second.run_id
    assert first.run_id == "seed-11"
    assert second.run_id == "seed-12"
    assert other.run_id == "seed-11"
    metadata = json.loads((first.directory / "run.json").read_text())
    assert metadata == {
        "schema": "experiment-run-1",
        "experiment_id": first.experiment_id,
        "run_id": "seed-11",
        "seed": 11,
    }
    record = first.write_artifact("raw", "fronts.json", b"[[1,2]]\n")
    index_files = tuple((first.directory / "artifact-index").glob("*.json"))
    assert len(index_files) == 1
    indexed = json.loads(index_files[0].read_text(encoding="utf-8"))
    assert indexed == record
    assert record["sha256"] == hashlib.sha256(b"[[1,2]]\n").hexdigest()
    assert (first.directory / "raw" / "fronts.json").read_bytes() == b"[[1,2]]\n"
    assert first.verify_artifacts() == (record,)
    assert first.verify() == (record,)


def test_store_detects_modified_artifacts(tmp_path):
    run = ExperimentStore(tmp_path).create_run({}, {}, seed=4)
    run.write_artifact("raw", "front.json", b"original")
    (run.directory / "raw/front.json").write_bytes(b"modified")

    with pytest.raises(ValueError, match="integrity check failed"):
        run.verify_artifacts()


def test_identical_artifact_publication_is_idempotent(tmp_path):
    run = ExperimentStore(tmp_path).create_run({"method": "ge"}, {}, seed=4)

    first = run.write_artifact("raw", "front.json", b"same")
    repeated = run.write_artifact("raw", "front.json", b"same")

    assert repeated == first
    assert run.verify_artifacts() == (first,)


def test_mutable_artifact_replacement_prunes_previous_record(tmp_path):
    run = ExperimentStore(tmp_path).create_run({}, {}, seed=4)
    run.write_artifact("operators", "best.py", b"first")

    record = run.artifacts.replace("operators", "best.py", b"second")

    assert (run.directory / "operators/best.py").read_bytes() == b"second"
    assert run.verify() == (record,)


def test_mutable_artifact_replacement_is_idempotent(tmp_path):
    run = ExperimentStore(tmp_path).create_run({}, {}, seed=4)

    first = run.artifacts.replace("operators", "best.py", b"same")
    repeated = run.artifacts.replace("operators", "best.py", b"same")

    assert repeated == first
    assert run.verify() == (first,)


def test_mutable_artifact_replacement_repairs_interrupted_index(tmp_path):
    run = ExperimentStore(tmp_path).create_run({}, {}, seed=4)
    run.write_artifact("operators", "best.py", b"first")
    next((run.directory / "artifact-index").glob("*.json")).unlink()
    (run.directory / "operators/best.py").write_bytes(b"second")
    with pytest.raises(ValueError, match="unindexed"):
        run.verify()

    record = run.artifacts.replace("operators", "best.py", b"second")

    assert run.verify() == (record,)


def test_store_detects_modified_index_contents(tmp_path):
    run = ExperimentStore(tmp_path).create_run({}, {}, seed=4)
    run.write_artifact("raw", "front.json", b"original")
    index = next((run.directory / "artifact-index").glob("*.json"))
    record = json.loads(index.read_text())
    record["size_bytes"] += 1
    index.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid artifact index"):
        run.verify_artifacts()


def test_store_detects_unindexed_artifacts_and_metadata_tampering(tmp_path):
    run = ExperimentStore(tmp_path).create_run({"method": "ge"}, {}, seed=4)
    (run.directory / "raw").mkdir()
    (run.directory / "raw/orphan.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unindexed artifacts"):
        run.verify()

    (run.directory / "raw/orphan.json").unlink()
    configuration = run.directory.parent.parent / "configuration.json"
    configuration.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="metadata identity"):
        run.verify()


def test_store_ignores_python_bytecode_caches(tmp_path):
    run = ExperimentStore(tmp_path).create_run({}, {}, seed=4)
    record = run.write_artifact("operators", "generation-0001/operator.py", b"pass\n")
    cache = run.directory / "operators/generation-0001/__pycache__"
    cache.mkdir()
    (cache / "operator.cpython-312.pyc").write_bytes(b"cache")

    assert run.verify() == (record,)


def test_store_keeps_status_history_append_only(tmp_path):
    run = ExperimentStore(tmp_path).create_run({}, {"revision": "test"}, seed=4)

    run.publish_status("running")
    run.publish_status("completed", {"evaluations": 3})

    statuses = [
        json.loads(path.read_text()) for path in sorted(run.directory.glob("status-*"))
    ]
    assert [item["status"] for item in statuses] == [
        "created",
        "running",
        "completed",
    ]
    assert [item["sequence"] for item in statuses] == [0, 1, 2]


def test_store_records_partial_run_as_distinct_terminal_status(tmp_path):
    run = ExperimentStore(tmp_path).create_run({}, {}, seed=4)

    run.publish_status("running")
    run.publish_status("partial", {"missing_checkpoint_count": 1})

    statuses = [
        json.loads(path.read_text()) for path in sorted(run.directory.glob("status-*"))
    ]
    assert statuses[-1]["status"] == "partial"
    assert statuses[-1]["details"]["missing_checkpoint_count"] == 1


def test_store_rejects_metadata_changes_and_path_traversal(tmp_path):
    store = ExperimentStore(tmp_path)
    run = store.create_run({"method": "ge"}, {}, seed=1)

    metadata = run.directory.parent.parent / "configuration.json"
    metadata.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        store.create_run({"method": "ge"}, {}, seed=2)
    with pytest.raises(ValueError, match="safe relative path"):
        run.write_artifact("raw", "../outside.json", b"data")
    with pytest.raises(ValueError, match="category"):
        run.write_artifact("unknown", "file", b"data")
    with pytest.raises(FileExistsError):
        run.write_artifact("raw", "same.bin", b"one")
        run.write_artifact("raw", "same.bin", b"two")
