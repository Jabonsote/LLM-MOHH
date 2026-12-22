"""Build the 48-instance final mQAP test split.

The split is deliberately separate from the 100-instance training set:
22 original KC instances, 22 generated LHS instances (11 with K=2 and 11
with K=3, mixing the ``uni`` and ``rl`` generators), and four n=100 scaled
stress instances with K in {4, 5, 8, 10} and rho=0.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from scipy.stats import qmc

from mohh.data.datasets import build_manifest

# Allow direct execution from the repository root without making ``scripts`` a
# Python package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_qap_dataset import (  # noqa: E402
    generate_rl,
    generate_uni,
    round_clip,
    write_instance,
)

ROOT = Path(__file__).resolve().parents[2]
GENERATED = ROOT / "data/mqap/generated/test"
KC = ROOT / "data/mqap/kc/original"
MANIFEST = ROOT / "data/mqap/test-manifest.json"


def _lhs(seed: int, count: int):
    sampler = qmc.LatinHypercube(d=2, seed=seed)
    return sampler.random(count)


def _generated_records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    # Alternating families gives every objective-count block both generators.
    families = ("uni", "rl")
    generators = {"uni": generate_uni, "rl": generate_rl}
    for objective_count, seed in ((2, 910000), (3, 920000)):
        for index, (sn, srho) in enumerate(_lhs(seed, 11), start=1):
            family = families[(index - 1) % len(families)]
            n = round_clip(10 + 90 * sn, 10, 100)
            rho = round(-1.0 + 2.0 * srho, 4)
            instance_seed = seed + index - 1
            distance, flows = generators[family](n, objective_count, rho, instance_seed)
            name = f"lhs_k{objective_count}_{family}_{index:02d}_n{n}_rho{rho:+.4f}.txt"
            write_instance(
                GENERATED / name,
                family,
                n,
                objective_count,
                rho,
                instance_seed,
                distance,
                flows,
            )
            records.append(
                {
                    "class": f"lhs-k{objective_count}",
                    "file": name,
                    "family": family,
                    "n": n,
                    "K": objective_count,
                    "rho": rho,
                    "seed": instance_seed,
                }
            )
    return records


def _scaled_records() -> list[dict[str, object]]:
    distance, flows = generate_uni(100, 10, 0.0, 930000)
    records: list[dict[str, object]] = []
    for objective_count in (4, 5, 8, 10):
        name = f"scaled_n100_uni_k{objective_count}_rho+0.0000.txt"
        write_instance(
            GENERATED / name,
            "uni",
            100,
            objective_count,
            0.0,
            930000,
            distance,
            flows[:objective_count],
        )
        records.append(
            {
                "class": "hard-scaled",
                "file": name,
                "family": "uni-scaled",
                "n": 100,
                "K": objective_count,
                "rho": 0.0,
                "seed": 930000,
            }
        )
    return records


def main() -> None:
    GENERATED.mkdir(parents=True, exist_ok=True)
    for path in GENERATED.glob("*.txt"):
        path.unlink()
    records = _generated_records() + _scaled_records()
    metadata_path = GENERATED.parent / "test-metadata.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["class", "file", "family", "n", "K", "rho", "seed"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)

    entries = [
        {"id": f"kc:{path.stem}", "path": str(path.relative_to(ROOT)), "split": "test"}
        for path in sorted(KC.glob("*.txt"))
    ] + [
        {
            "id": f"generated:{record['file'][:-4]}",
            "path": str((GENERATED / str(record["file"])).relative_to(ROOT)),
            "split": "test",
        }
        for record in records
    ]
    if len(entries) != 48 or len(list(KC.glob("*.txt"))) != 22:
        raise RuntimeError("final test split must contain 22 KC and 26 generated files")
    MANIFEST.write_text(
        json.dumps(build_manifest(ROOT, entries), indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
