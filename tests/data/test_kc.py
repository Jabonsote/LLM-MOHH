"""Tests for the repository-owned KC loader and split manifest tool."""

from pathlib import Path

import numpy as np
import pytest

from mohh.problems.kc import load_kc
from scripts.datasets.build_manifest import entries


def test_kc_loader_reads_realistic_header_and_matrices(tmp_path: Path):
    path = tmp_path / "sample.txt"
    path.write_text(
        "facilities = 2 objectives = 2 max flows = 10 seed = 1\n"
        "0 1\n1 0\n\n0 2\n2 0\n\n0 3\n3 0\n",
        encoding="utf-8",
    )
    problem = load_kc(path)
    assert problem.n_var == 2
    assert problem.n_obj == 2
    assert problem.evaluate(np.array([0, 1])).tolist() == [4, 6]


def test_kc_loader_reads_objective_markers_between_real_matrix_blocks(tmp_path: Path):
    path = tmp_path / "marked.txt"
    path.write_text(
        "facilities= 2 objectives= 2 max_flows= 3 seed= 8\n"
        "0 1\n1 0\nk=0\n0 2\n2 0\nk=1\n0 3\n3 0\n",
        encoding="utf-8",
    )

    problem = load_kc(path)

    assert problem.evaluate(np.array([0, 1])).tolist() == [4, 6]


@pytest.mark.parametrize(
    ("markers", "message"),
    [
        (("k=1", "k=0"), "marker must be k=0"),
        (("k=0", ""), "missing its marker"),
        (("k=0", "k=2"), "marker must be k=1"),
    ],
)
def test_kc_loader_rejects_mixed_or_misordered_objective_markers(
    tmp_path: Path, markers: tuple[str, str], message: str
):
    path = tmp_path / "invalid-markers.txt"
    path.write_text(
        "facilities=2 objectives=2\n0 1\n1 0\n"
        f"{markers[0]}\n0 2\n2 0\n{markers[1]}\n0 3\n3 0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        load_kc(path)


def test_kc_loader_reads_every_original_test_instance_without_modifying_files():
    directory = Path("plan/ref-cluster/datasets/mqap_original/test")
    if not directory.is_dir():
        pytest.skip("reference cluster checkout is not available")
    files = sorted(directory.glob("*.txt"))
    before = {path: path.read_bytes() for path in files}

    problems = [load_kc(path) for path in files]

    assert len(problems) == 16
    assert all(problem.n_obj >= 2 for problem in problems)
    assert all(path.read_bytes() == content for path, content in before.items())


def test_repository_test_split_has_unique_verified_instances():
    root = Path(".")
    manifest_path = root / "data/mqap/test-manifest.json"
    if not manifest_path.is_file():
        pytest.skip("repository test manifest is not available")
    import json as _json

    from mohh.data.datasets import verify_manifest

    manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
    assert verify_manifest(root.resolve(), manifest)
    records = manifest["instances"]
    expected = list((root / "data/mqap/kc/original").glob("*.txt"))
    expected += list((root / "data/mqap/generated/test").glob("*.txt"))
    assert len(records) == len(expected)
    assert all(record["split"] == "test" for record in records)
    ids = [record["id"] for record in records]
    assert len(set(ids)) == len(records)
    assert all(Path(record["path"]).is_file() for record in records)


def test_manifest_entries_are_split_and_sorted(tmp_path: Path):
    for split in ("train", "test"):
        (tmp_path / split).mkdir()
        (tmp_path / split / "b.txt").write_text("b", encoding="utf-8")
        (tmp_path / split / "a.txt").write_text("a", encoding="utf-8")
    records = entries(tmp_path)
    assert [(record["split"], record["id"]) for record in records] == [
        ("train", "train:a"),
        ("train", "train:b"),
        ("test", "test:a"),
        ("test", "test:b"),
    ]


def test_kc_loader_rejects_extra_matrix_values(tmp_path: Path):
    path = tmp_path / "invalid.txt"
    path.write_text(
        "facilities = 2 objectives = 2\n0 1\n1 0\n\n0 2\n2 0\n\n0 3\n3 0\n4\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unexpected data"):
        load_kc(path)


@pytest.mark.parametrize("token", ["1.0", "1e0", "nan"])
def test_kc_loader_rejects_non_integer_matrix_tokens(tmp_path: Path, token: str):
    path = tmp_path / "invalid-token.txt"
    path.write_text(f"facilities = 1 objectives = 1\n{token}\n0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="matrix row"):
        load_kc(path)


def test_kc_loader_requires_header_as_first_nonempty_record(tmp_path: Path):
    path = tmp_path / "invalid-header.txt"
    path.write_text(
        "metadata 1\nfacilities = 2 objectives = 2\n0 1\n1 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="header"):
        load_kc(path)


@pytest.mark.parametrize(
    "header",
    (
        "facilities = 0 objectives = 1",
        "facilities = 1 objectives = 0",
        "facilities = 1 objectives = 1 extra",
    ),
)
def test_kc_loader_rejects_invalid_header(tmp_path: Path, header: str):
    path = tmp_path / "invalid-header-values.txt"
    path.write_text(header + "\n0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        load_kc(path)
