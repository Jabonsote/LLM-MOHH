"""Audit installed dependencies for known vulnerabilities.

pip-audit's requirements mode builds a throwaway virtualenv and runs `pip
install --upgrade pip` inside it, which can hang on restricted networks. This
wrapper audits the already-synced environment instead, excluding only the
editable metadata of this project (it is not published on PyPI).
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    site = Path(sys.prefix) / "lib"
    candidates = sorted(site.glob("python*/site-packages"))
    if not candidates:
        print("cannot locate site-packages", file=sys.stderr)
        return 2
    source = candidates[0]
    with tempfile.TemporaryDirectory(prefix="mohh-audit-") as temporary:
        target = Path(temporary)
        for info in source.glob("*.dist-info"):
            if info.name.lower().startswith("llm_mohh-"):
                continue
            shutil.copytree(info, target / info.name)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip_audit",
                "--strict",
                "--progress-spinner",
                "off",
                "--path",
                str(target),
            ],
            check=False,
        )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
