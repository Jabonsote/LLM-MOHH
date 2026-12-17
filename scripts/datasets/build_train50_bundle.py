#!/usr/bin/env python3
"""Create a local, untracked 50-instance training bundle.

The command creates a sibling directory containing a fresh 25-uniform +
25-real-like LHS sample, its manifest, and search configurations bound to it.
The tracked repository has the same 50-instance design; the sibling bundle is
useful for backup or alternative seeds without putting generated data in Git.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def _entries(root: Path) -> list[dict[str, str]]:
    return [
        {
            "id": f"train50:{path.stem}",
            "path": str(path.relative_to(root)),
            "split": "train",
        }
        for path in sorted((root / "train").glob("*.txt"))
    ]


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _config_with_instances(
    source: Path, paths: list[Path], root: Path, repository_root: Path
) -> dict:
    config = json.loads(source.read_text(encoding="utf-8"))
    instances = []
    for path in paths:
        # The configuration is consumed from the repository root.  Keep the
        # external bundle portable between machines that preserve the sibling
        # layout instead of embedding this checkout's absolute path.
        config_path = os.path.relpath(path.resolve(), repository_root.resolve())
        instances.append(
            {
                "id": path.stem,
                "problem": {
                    "name": "mqap",
                    "parameters": {"path": config_path.replace(os.sep, "/")},
                },
            }
        )
    config["instances"] = instances
    config["train_dataset"] = {
        "id": "lhs-train-50-v1",
        "root": str(root.resolve()),
        "count": len(instances),
        "families": {"uni": 25, "rl": 25},
        "sampling": "latin-hypercube",
    }
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("../LLM-MOHH-data/train-50"),
        help="untracked sibling directory for the bundle",
    )
    parser.add_argument("--seed", type=int, default=23453464)
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[2]
    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = (repository_root / output_root).resolve()
    train_root = output_root / "train"
    train_root.mkdir(parents=True, exist_ok=True)

    generator = repository_root / "scripts/datasets/make_qap_dataset.py"
    subprocess.run(
        [
            sys.executable,
            str(generator),
            "--samples-per-type",
            "25",
            "--seed",
            str(args.seed),
            "--outdir",
            str(train_root),
        ],
        cwd=repository_root,
        check=True,
    )

    files = sorted(train_root.glob("*.txt"))
    if len(files) != 50:
        raise RuntimeError(f"expected 50 generated instances, found {len(files)}")
    if sum(path.name.startswith("uni_") for path in files) != 25:
        raise RuntimeError("train-50 must contain 25 uni instances")
    if sum(path.name.startswith("rl_") for path in files) != 25:
        raise RuntimeError("train-50 must contain 25 rl instances")

    from mohh.data.datasets import build_manifest

    manifest = build_manifest(output_root, _entries(output_root))
    _write_json(output_root / "train-manifest.json", manifest)

    config_root = output_root / "configs"
    _write_json(
        config_root / "train-50-ge.json",
        _config_with_instances(
            repository_root / "configs/train-50-ge.json",
            files,
            output_root,
            repository_root,
        ),
    )
    _write_json(
        config_root / "cluster-50-experiment.json",
        _config_with_instances(
            repository_root / "configs/llamea/cluster-50-experiment.json",
            files,
            output_root,
            repository_root,
        ),
    )
    print(f"created untracked train-50 bundle: {output_root}")
    print(f"instances: {len(files)} (uni=25, rl=25)")
    print(f"manifest: {output_root / 'train-manifest.json'}")
    print(f"GE config: {config_root / 'train-50-ge.json'}")
    print(f"LLaMEA config: {config_root / 'cluster-50-experiment.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
