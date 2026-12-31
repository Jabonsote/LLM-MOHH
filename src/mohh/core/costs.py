"""Computational-cost telemetry shared by every search scheme.

One ``CostTracker`` per run records, per generation/iteration boundary:

- wall time and CPU time;
- process RSS and system memory, when readable through ``/proc``;
- disk usage of the run directory and free space of its filesystem;
- GPU memory/utilization through ``nvidia-smi`` when available (sampled,
  never required; ``None`` when there is no GPU tool);
- LLM calls and tokens split into input, output and thinking, accumulated
  from the provider ledger records supplied by the caller;
- an explicit FLOPS estimate for objective evaluations:
  ``evaluations * dimensions * terms_per_evaluation`` is reported as
  ``objective_operations`` together with operations/second. This is an
  accounting proxy (each QAP-style term is counted once), not a hardware
  FLOP counter; it is labelled as such everywhere it appears.

Every sample is appended as one line to ``progress.txt`` inside the run
directory, so progress is visible from a cluster job without a terminal,
and the full series is also returned/written as ``costs.json``. Sampling is
best-effort: missing ``/proc`` entries or a missing ``nvidia-smi`` yield
``None`` fields instead of failing the search. Nothing here feeds fitness,
ranking or acceptance.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from mohh.core.storage import write_status_line

# Each objective evaluation of an mQAP-like problem touches roughly
# n_var^2 pairwise terms; callers pass the term count explicitly when known.
DEFAULT_TERMS_PER_EVALUATION = 1


@dataclass(frozen=True)
class CostSample:
    """One generation-boundary cost measurement."""

    generation: int
    elapsed_seconds: float
    cpu_seconds: float
    rss_bytes: int | None
    system_memory_used_bytes: int | None
    disk_used_bytes: int | None
    disk_free_bytes: int | None
    gpu_memory_used_bytes: int | None
    gpu_utilization_percent: float | None
    gpu_power_watts: float | None
    gpu_voltage_volts: float | None = None
    gpu_temperature_celsius: float | None = None
    gpu_clock_mhz: float | None = None
    cpu_clock_mhz: float | None = None
    cpu_count: int = 0
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_thinking_tokens: int | None = None
    moea_evaluations: int = 0
    moea_evaluation_seconds: float | None = None
    moea_operations: int = 0
    objective_evaluations: int = 0
    objective_operations: int = 0
    operations_per_second: float | None = None
    note: str = ""

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CostTracker:
    """Accumulate cost samples and mirror them to a configurable progress file."""

    run_directory: Path | None = None
    progress_filename: str = "progress.txt"
    cpu_count: int = field(default_factory=lambda: os.cpu_count() or 1)
    _started_wall: float = field(default_factory=time.time)
    _started_cpu: float = field(default_factory=time.process_time)
    _last_wall: float = field(init=False)
    _last_cpu: float = field(init=False)
    _samples: list[CostSample] = field(default_factory=list)
    _progress_path: Path | None = field(default=None, init=False)
    _directory_bytes_value: int | None = field(default=None, init=False)
    _directory_bytes_at: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self._last_wall = self._started_wall
        self._last_cpu = self._started_cpu
        if self.run_directory is not None:
            self.run_directory.mkdir(parents=True, exist_ok=True)
            self._progress_path = Path(self.run_directory) / self.progress_filename

    @property
    def samples(self) -> tuple[CostSample, ...]:
        return tuple(self._samples)

    def record(
        self,
        generation: int,
        *,
        llm_calls: int = 0,
        llm_input_tokens: int = 0,
        llm_output_tokens: int = 0,
        llm_thinking_tokens: int | None = None,
        objective_evaluations: int = 0,
        moea_evaluations: int = 0,
        moea_evaluation_seconds: float | None = None,
        moea_operations: int = 0,
        terms_per_evaluation: int = DEFAULT_TERMS_PER_EVALUATION,
        note: str = "",
    ) -> CostSample:
        """Sample resources now and append one line to ``progress.txt``.

        LLM counters are *deltas for this boundary* supplied by the caller
        (from the provider ledger slice), never estimated here.
        """
        now_wall = time.time()
        now_cpu = time.process_time()
        wall_delta = max(0.0, now_wall - self._last_wall)
        cpu_delta = max(0.0, now_cpu - self._last_cpu)
        operations = int(objective_evaluations) * int(terms_per_evaluation)
        gpu = _gpu_snapshot()
        gpu_memory = _gpu_number(gpu, "memory.used", int, 1024 * 1024)
        sample = CostSample(
            generation=int(generation),
            elapsed_seconds=round(now_wall - self._started_wall, 3),
            cpu_seconds=round(cpu_delta, 3),
            rss_bytes=_rss_bytes(),
            system_memory_used_bytes=_system_memory_used(),
            disk_used_bytes=self._directory_bytes_sample(now_wall),
            disk_free_bytes=_disk_free(self.run_directory),
            gpu_memory_used_bytes=(int(gpu_memory) if gpu_memory is not None else None),
            gpu_utilization_percent=_gpu_number(gpu, "utilization.gpu", float),
            gpu_power_watts=_gpu_number(gpu, "power.draw", float),
            gpu_voltage_volts=_gpu_number(gpu, "voltage.gpu", float),
            gpu_temperature_celsius=_gpu_number(gpu, "temperature.gpu", float),
            gpu_clock_mhz=_gpu_number(gpu, "clocks.gr", float),
            cpu_clock_mhz=_cpu_clock_mhz(),
            cpu_count=self.cpu_count,
            llm_calls=int(llm_calls),
            llm_input_tokens=int(llm_input_tokens),
            llm_output_tokens=int(llm_output_tokens),
            llm_thinking_tokens=llm_thinking_tokens,
            moea_evaluations=int(moea_evaluations),
            moea_evaluation_seconds=(
                round(float(moea_evaluation_seconds), 3)
                if moea_evaluation_seconds is not None
                else None
            ),
            moea_operations=int(moea_operations),
            objective_evaluations=int(objective_evaluations),
            objective_operations=operations,
            operations_per_second=(
                round(operations / wall_delta, 3)
                if wall_delta > 0 and operations
                else None
            ),
            note=note,
        )
        self._samples.append(sample)
        self._last_wall = now_wall
        self._last_cpu = now_cpu
        self._append_progress(sample)
        return sample

    def record_llm_tokens(
        self,
        generation: int,
        attempts: list[dict[str, Any]] | tuple[dict[str, Any], ...],
        *,
        objective_evaluations: int = 0,
        terms_per_evaluation: int = DEFAULT_TERMS_PER_EVALUATION,
        note: str = "",
    ) -> CostSample:
        """Record one boundary from provider attempt payloads.

        ``attempts`` are ledger attempt dicts with ``input_tokens`` /
        ``output_tokens``; thinking tokens are taken from the paired
        ``thinking`` text length when the caller supplies
        ``thinking_tokens`` per attempt, otherwise reported as ``None``
        (unknown) rather than guessed.
        """
        calls = len(attempts)
        input_tokens = 0
        output_tokens = 0
        thinking_total: int | None = None
        for item in attempts:
            input_tokens += int(item.get("input_tokens") or 0)
            output_tokens += int(item.get("output_tokens") or 0)
            value = item.get("thinking_tokens")
            if isinstance(value, int) and not isinstance(value, bool):
                thinking_total = (thinking_total or 0) + value
        return self.record(
            generation,
            llm_calls=calls,
            llm_input_tokens=input_tokens,
            llm_output_tokens=output_tokens,
            llm_thinking_tokens=thinking_total,
            objective_evaluations=objective_evaluations,
            terms_per_evaluation=terms_per_evaluation,
            note=note,
        )

    def summary(self) -> dict[str, Any]:
        """Aggregate totals across every recorded boundary."""
        samples = self._samples
        return {
            "schema": "computational-cost-1",
            "samples": len(samples),
            "cpu_count": self.cpu_count,
            "elapsed_seconds": samples[-1].elapsed_seconds if samples else 0.0,
            "cpu_seconds": round(sum(item.cpu_seconds for item in samples), 3),
            "llm_calls": sum(item.llm_calls for item in samples),
            "llm_input_tokens": sum(item.llm_input_tokens for item in samples),
            "llm_output_tokens": sum(item.llm_output_tokens for item in samples),
            "llm_thinking_tokens": (
                sum(
                    item.llm_thinking_tokens
                    for item in samples
                    if item.llm_thinking_tokens is not None
                )
                if any(item.llm_thinking_tokens is not None for item in samples)
                else None
            ),
            "objective_evaluations": sum(
                item.objective_evaluations for item in samples
            ),
            "objective_operations": sum(item.objective_operations for item in samples),
            "moea_evaluations": sum(item.moea_evaluations for item in samples),
            "moea_evaluation_seconds": round(
                sum(item.moea_evaluation_seconds or 0.0 for item in samples),
                3,
            ),
            "moea_operations": sum(item.moea_operations for item in samples),
            "peak_gpu_power_watts": max(
                (item.gpu_power_watts or 0.0 for item in samples), default=0.0
            ),
            "peak_gpu_temperature_celsius": max(
                (item.gpu_temperature_celsius or 0.0 for item in samples),
                default=0.0,
            ),
            "flops_note": (
                "objective_operations estimates pairwise terms evaluated "
                "(evaluations x terms); not a hardware FLOP counter."
            ),
            "peak_rss_bytes": max((item.rss_bytes or 0 for item in samples), default=0),
            "peak_gpu_memory_bytes": max(
                (item.gpu_memory_used_bytes or 0 for item in samples), default=0
            ),
            "samples_detail": [item.to_payload() for item in samples],
        }

    def write_summary(
        self,
        name: str = "costs.json",
        *,
        llm_totals: Mapping[str, int | None] | None = None,
    ) -> Path | None:
        """Write the aggregated summary under the run directory, if any."""
        if self.run_directory is None:
            return None
        path = Path(self.run_directory) / name
        payload = self.summary()
        if llm_totals is not None:
            payload.update(llm_totals)
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return path

    def write_status(
        self,
        generation: int,
        *,
        target: int | None = None,
        phase: str = "running",
        **fields: object,
    ) -> Path | None:
        """Replace a small live status file for cluster monitoring."""
        if self.run_directory is None:
            return None
        values = [f"phase={phase}", f"generation={int(generation)}"]
        if target is not None:
            values.append(f"target={int(target)}")
        values.extend(f"{key}={_compact(value)}" for key, value in fields.items())
        path = Path(self.run_directory) / "progress.status.txt"
        write_status_line(path, dict(item.split("=", 1) for item in values))
        return path

    def _append_progress(self, sample: CostSample) -> None:
        if self._progress_path is None:
            return
        payload = sample.to_payload()
        rendered = " ".join(
            f"{key}={_compact(payload[key])}"
            for key in _PROGRESS_KEYS
            if key in payload
        )
        line = f"gen={sample.generation} {rendered}\n"
        with self._progress_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()

    def _directory_bytes_sample(self, now: float) -> int | None:
        """Refresh the recursive size at most once per five seconds."""
        if self._directory_bytes_value is None or now - self._directory_bytes_at >= 5.0:
            self._directory_bytes_value = _directory_bytes(self.run_directory)
            self._directory_bytes_at = now
        return self._directory_bytes_value


_PROGRESS_KEYS = (
    "elapsed_seconds",
    "cpu_seconds",
    "rss_bytes",
    "disk_used_bytes",
    "disk_free_bytes",
    "gpu_memory_used_bytes",
    "gpu_utilization_percent",
    "gpu_power_watts",
    "gpu_voltage_volts",
    "gpu_temperature_celsius",
    "gpu_clock_mhz",
    "cpu_clock_mhz",
    "cpu_count",
    "llm_calls",
    "llm_input_tokens",
    "llm_output_tokens",
    "llm_thinking_tokens",
    "moea_evaluations",
    "moea_evaluation_seconds",
    "moea_operations",
    "objective_evaluations",
    "objective_operations",
    "operations_per_second",
    "note",
)


def _compact(value: object) -> str:
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:.3f}"
    text = str(value)
    return text if " " not in text else text.replace(" ", "_")


def _rss_bytes() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _system_memory_used() -> int | None:
    try:
        total = None
        available = None
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            name = key.strip()
            if name not in {"MemTotal", "MemAvailable"}:
                continue
            value = int(rest.split()[0]) * 1024
            if name == "MemTotal":
                total = value
            else:
                available = value
            if total is not None and available is not None:
                break
        return (
            total - available if total is not None and available is not None else None
        )
    except (OSError, ValueError, IndexError):
        return None


def _directory_bytes(directory: Path | None) -> int | None:
    if directory is None or not Path(directory).is_dir():
        return None
    total = 0
    for path in Path(directory).rglob("*"):
        if path.is_file():
            try:
                total += path.stat().st_size
            except OSError:
                continue
    return total


def _disk_free(directory: Path | None) -> int | None:
    target = Path(directory) if directory is not None else Path.cwd()
    try:
        return shutil.disk_usage(target).free
    except OSError:
        return None


def _gpu_query(format_spec: str) -> str | None:
    binary = _nvidia_smi()
    if binary is None:
        return None
    try:
        completed = subprocess.run(
            [binary, f"--query-gpu={format_spec}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return lines[0] if lines else None


@lru_cache(maxsize=1)
def _nvidia_smi() -> str | None:
    """Resolve the executable once; its presence does not change mid-run."""
    return shutil.which("nvidia-smi")


def _gpu_snapshot() -> dict[str, str]:
    binary = _nvidia_smi()
    if binary is None:
        return {}
    fields = (
        "memory.used",
        "utilization.gpu",
        "power.draw",
        "voltage.gpu",
        "temperature.gpu",
        "clocks.gr",
    )
    try:
        completed = subprocess.run(
            [
                binary,
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if completed.returncode != 0 or not completed.stdout.strip():
        return {}
    values = [item.strip() for item in completed.stdout.splitlines()[0].split(",")]
    return dict(zip(fields, values, strict=False))


def _gpu_number(
    snapshot: dict[str, str],
    field: str,
    converter: type[int] | type[float],
    scale: int = 1,
) -> int | float | None:
    try:
        return converter(snapshot[field]) * scale
    except (KeyError, TypeError, ValueError):
        return None


def _gpu_memory_bytes() -> int | None:
    raw = _gpu_query("memory.used")
    try:
        return int(float(raw)) * 1024 * 1024 if raw is not None else None
    except ValueError:
        return None


def _gpu_utilization() -> float | None:
    raw = _gpu_query("utilization.gpu")
    try:
        return float(raw) if raw is not None else None
    except ValueError:
        return None


def _gpu_power() -> float | None:
    raw = _gpu_query("power.draw")
    try:
        return float(raw) if raw is not None else None
    except ValueError:
        return None


def _gpu_float(field: str) -> float | None:
    """Sample one numeric GPU field, or ``None`` when unavailable.

    Works the same locally and on cluster nodes; fields a given driver does
    not expose (e.g. ``voltage.gpu`` on some installs) simply stay ``None``.
    """
    raw = _gpu_query(field)
    try:
        return float(raw) if raw is not None else None
    except ValueError:
        return None


def _cpu_clock_mhz() -> float | None:
    """Mean current CPU clock in MHz from ``/proc/cpuinfo`` (Linux only)."""
    try:
        values = []
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("cpu MHz"):
                values.append(float(line.split(":", 1)[1]))
    except (OSError, ValueError, IndexError):
        return None
    return round(sum(values) / len(values), 3) if values else None
