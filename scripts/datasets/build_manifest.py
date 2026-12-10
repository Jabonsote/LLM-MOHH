"""Build a split manifest from the physical mQAP KC files."""

import argparse
import json
from pathlib import Path

from mohh.data.datasets import build_manifest


def entries(root: Path) -> list[dict[str, str]]:
    records = []
    for split in ("train", "test"):
        directory = root / split
        records.extend(
            {
                "id": f"{split}:{path.stem}",
                "path": str(path.relative_to(root)),
                "split": split,
            }
            for path in sorted(directory.glob("*.txt"))
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = build_manifest(args.root, entries(args.root))
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
