"""Small structural contracts for optimization problems."""

from typing import Any, Protocol

from numpy.typing import NDArray


class Problem(Protocol):
    """Minimum contract required by the pymoo problem adapter."""

    n_var: int
    n_obj: int
    representation: str

    def evaluate(self, solution: NDArray[Any]) -> NDArray[Any]: ...
