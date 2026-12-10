"""Resource limits for isolated execution backends."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class SandboxPolicy:
    network: bool = False
    max_seconds: float = 1.0
    max_output_bytes: int = 1_000_000
    max_memory_bytes: int = 256_000_000

    def __post_init__(self) -> None:
        if (
            type(self.network) is not bool
            or isinstance(self.max_seconds, bool)
            or not isinstance(self.max_seconds, (int, float))
            or not isfinite(float(self.max_seconds))
            or isinstance(self.max_output_bytes, bool)
            or not isinstance(self.max_output_bytes, int)
            or isinstance(self.max_memory_bytes, bool)
            or not isinstance(self.max_memory_bytes, int)
            or self.network
            or self.max_seconds <= 0
            or self.max_output_bytes < 1
            or self.max_memory_bytes < 1
        ):
            raise ValueError("sandbox policy must deny network and use positive limits")
