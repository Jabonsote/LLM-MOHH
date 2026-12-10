"""Capture repeatable ranking observations from an authorized Morales checkout.

This program executes third-party source code. Run it only after confirming
the applicable permission and reviewing the reference and its dependencies.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REFERENCE_COMMIT = "e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1"
WORKSPACE = Path(__file__).resolve().parents[2]
RANK_INPUTS = [[8, 8, 3], [850, 720, 910, 650], [12, 18, 10, 15]]

# This program is passed to a fresh Python process, not imported into the
# trusted test runner. The reference itself is not copied into this project.
ORACLE = r"""
import importlib.metadata
from importlib.machinery import BuiltinImporter, FrozenImporter, PathFinder
import json
import random
import sys
from pathlib import Path
import numpy as np

source = Path(sys.argv[2]).resolve()
if any(name == "mohh" or name.startswith("mohh.") for name in sys.modules):
    raise RuntimeError("mohh was imported before provenance verification")
sys.meta_path = [BuiltinImporter, FrozenImporter, PathFinder]
search = [str(source)]
names = ["mohh", "mohh.generation", "mohh.generation.utilities",
         "mohh.generation.utilities.algorithm",
         "mohh.generation.utilities.algorithm.HH_auxiliars"]
for name in names:
    spec = PathFinder.find_spec(name.rsplit(".", 1)[-1], search)
    if spec is None:
        raise RuntimeError(f"reference module not found: {name}")
    if name == "mohh" and spec.origin is None:
        raise RuntimeError("reference root must be a regular package")
    locations = ([spec.origin] if spec.origin else
                 list(spec.submodule_search_locations or []))
    if not locations or any(not Path(p).resolve().is_relative_to(source)
                            for p in locations):
        raise RuntimeError(f"reference module resolves outside source: {name}")
    search = list(spec.submodule_search_locations or [])
sys.path.insert(0, str(source))
from mohh.generation.utilities.algorithm.HH_auxiliars import compute_rank

inputs = json.loads(sys.argv[1])
random.seed(42)
np.random.seed(42)
def state():
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [name, keys.tolist(), pos, has_gauss, cached],
    }
before = state()
outputs = [compute_rank(values) for values in inputs]
try:
    pymoo = importlib.metadata.version("pymoo")
except importlib.metadata.PackageNotFoundError:
    pymoo = None
print(json.dumps({"python": sys.version, "numpy": np.__version__,
                  "pymoo": pymoo, "seed": 42, "inputs": inputs,
                  "outputs": outputs, "rng_before": before,
                  "rng_after": state()}, allow_nan=False, sort_keys=True))
"""


def reference_commit(reference: Path) -> str:
    """Verify the tracked checkout without changing it."""
    top = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=reference, text=True
    ).strip()
    if Path(top).resolve() != reference.resolve():
        raise ValueError("reference must be the checkout root")
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=reference, text=True
    ).strip()
    if commit != REFERENCE_COMMIT:
        raise ValueError(f"reference commit mismatch: {commit}")
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=reference,
        text=True,
    )
    if status:
        raise ValueError("reference checkout has modified or untracked files")
    ignored = subprocess.check_output(
        [
            "git",
            "ls-files",
            "--others",
            "--ignored",
            "--exclude-standard",
            "--",
            "src/mohh",
        ],
        cwd=reference,
        text=True,
    )
    if ignored:
        raise ValueError("reference source contains ignored files")
    return commit


def capture(reference: Path, python: str) -> dict:
    """Run one observation with isolated Python and a minimal environment."""
    env = {
        "PATH": os.defpath,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    result = subprocess.run(
        [
            python,
            "-I",
            "-B",
            "-c",
            ORACLE,
            json.dumps(RANK_INPUTS),
            str(reference / "src"),
        ],
        cwd=WORKSPACE,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return json.loads(result.stdout)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--permission-confirmed", action="store_true")
    args = parser.parse_args(argv)
    if not args.permission_confirmed:
        parser.error("execution requires confirmed permission for the reference")

    reference = args.reference.resolve(strict=True)
    try:
        reference.relative_to(WORKSPACE / "plan")
    except ValueError:
        parser.error("reference must be inside the workspace plan directory")
    output = args.output.resolve()
    try:
        output.relative_to(WORKSPACE / "tests" / "fixtures")
    except ValueError:
        parser.error("output must be inside tests/fixtures")
    if not output.parent.is_dir():
        parser.error("output parent directory does not exist")
    if output.exists():
        parser.error("output already exists; refusing to overwrite")

    commit = reference_commit(reference)
    first = capture(reference, args.python)
    second = capture(reference, args.python)
    if first != second:
        raise RuntimeError("reference observations differ between clean processes")
    payload = {
        "schema_version": 1,
        "reference_commit": commit,
        "repetitions": 2,
        "observation": first,
    }
    canonical = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    payload["sha256"] = hashlib.sha256(canonical).hexdigest()
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
