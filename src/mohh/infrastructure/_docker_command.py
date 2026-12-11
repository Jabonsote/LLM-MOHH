"""Docker command construction for container-isolated source execution."""

import re
from math import ceil

from mohh.core.parallel import available_workers
from mohh.infrastructure._sandbox_policy import SandboxPolicy

_IMAGE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-/@:]*")


def validate_image(image: str) -> None:
    """Accept only registry-safe image names without shell or path syntax."""
    if not isinstance(image, str) or not _IMAGE_PATTERN.fullmatch(image):
        raise ValueError("docker image name is invalid")


def docker_command(
    executable: str,
    image: str,
    source: str,
    policy: SandboxPolicy,
) -> list[str]:
    """Build a network-less, read-only container command for one payload."""
    validate_image(image)
    return [
        executable,
        "run",
        "--rm",
        "--network",
        "none",
        "--memory",
        str(policy.max_memory_bytes),
        "--cpus",
        str(min(max(1, ceil(policy.max_seconds)), available_workers())),
        "--read-only",
        "--tmpfs",
        "/tmp",
        "--entrypoint",
        "python3",
        image,
        "-I",
        "-S",
        "-c",
        source,
    ]
