"""Worker-count resolution and BLAS thread limiting for parallel execution.

Worker count resolution mirrors cluster execution: an explicit ``workers``
value wins, then ``MOHH_WORKERS``, then the SLURM allocation
(``SLURM_CPUS_PER_TASK`` / ``SLURM_CPUS_ON_NODE``), then the CPU count.

References:
- Slurm workload manager, ``sbatch --cpus-per-task`` semantics
  (https://slurm.schedmd.com/sbatch.html).
"""

from __future__ import annotations

import os

_BLAS_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _slurm_workers() -> int | None:
    """Worker count declared by the SLURM allocation, if any."""
    for variable in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        digits = ""
        for character in os.environ.get(variable, "").strip():
            if character.isdigit():
                digits += character
            elif digits:
                break
        if digits and int(digits) >= 1:
            return int(digits)
    return None


def available_workers() -> int:
    """Return the usable worker count from the environment and CPU affinity."""
    slurm = _slurm_workers()
    if slurm is not None:
        return slurm
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def resolve_workers(workers: int) -> int:
    """Normalize a requested worker count: 0 means the environment default."""
    if type(workers) is not int or workers < 0:
        raise ValueError("workers must be a non-negative integer")
    if workers:
        return min(workers, available_workers())
    override = os.environ.get("MOHH_WORKERS", "").strip()
    if override.isdigit() and int(override) >= 1:
        return min(int(override), available_workers())
    return available_workers()


def limit_blas_threads() -> None:
    """Default BLAS to one thread per worker unless already configured."""
    for variable in _BLAS_THREAD_VARIABLES:
        os.environ.setdefault(variable, "1")


__all__ = ["available_workers", "limit_blas_threads", "resolve_workers"]
