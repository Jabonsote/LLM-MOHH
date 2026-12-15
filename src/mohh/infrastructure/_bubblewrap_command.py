"""Bubblewrap command construction for isolated source execution."""


def bubblewrap_command(executable: str, source: str) -> list[str]:
    """Build the read-only namespace command that runs one source payload."""
    command: list[str] = [
        executable,
        "--die-with-parent",
        "--unshare-all",
    ]
    for host_path in ("/usr", "/bin", "/lib", "/lib64"):
        command.extend(("--ro-bind", host_path, host_path))
    command.extend(
        (
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--chdir",
            "/tmp",
            "/usr/bin/python3",
            "-I",
            "-S",
            "-c",
            source,
        )
    )
    return command


def bubblewrap_session_command(executable: str, source: str) -> list[str]:
    """Build a namespace command for a persistent, fork-per-request worker."""
    command: list[str] = [executable, "--die-with-parent", "--unshare-all"]
    for host_path in ("/usr", "/bin", "/lib", "/lib64"):
        command.extend(("--ro-bind", host_path, host_path))
    command.extend(
        (
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--chdir",
            "/tmp",
            "/usr/bin/python3",
            "-I",
            "-S",
            "-u",
            "-c",
            source,
        )
    )
    return command
