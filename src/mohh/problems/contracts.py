"""Small structural contracts for optimization problems."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class Problem(Protocol):
    """Minimum contract required by the pymoo problem adapter."""

    n_var: int
    n_obj: int

    def evaluate(self, solution: NDArray[np.int64]) -> NDArray[np.int64]: ...
