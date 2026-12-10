"""Safe reading of LLaMEA operator sources from a configuration directory."""

from pathlib import Path

MAX_INITIAL_SOURCE_BYTES = 1_048_576


def read_source_file(
    relative_path: str, configuration_directory: Path, label: str
) -> bytes:
    root = configuration_directory.resolve()
    source = (root / relative_path).resolve()
    if not source.is_relative_to(root):
        raise ValueError(f"{label} path escapes the configuration directory")
    if not source.is_file():
        raise ValueError(f"{label} source must be a regular file")
    if source.stat().st_size > MAX_INITIAL_SOURCE_BYTES:
        raise ValueError(f"{label} source exceeds the 1 MiB limit")
    content = source.read_bytes()
    if not content.strip():
        raise ValueError(f"{label} source must not be empty")
    return content
