"""Small structural contracts for optimization problems."""

from typing import Any, Protocol

from numpy.typing import NDArray


class Problem(Protocol):
    """Minimum contract required by the pymoo problem adapter.

    Any object with these members can be registered in the problem registry
    and consumed by the generators, the MOEA adapters and the final
    evaluation framework:

    - ``n_var``: number of decision variables (positive integer).
    - ``n_obj``: number of objectives (positive integer).
    - ``representation``: decision representation name, e.g. ``"permutation"``.
    - ``evaluate(solution)``: return one objective vector for a valid solution.

    Optional members consumed when present: ``content_sha256`` (stable content
    identity used in provenance) and ``n_constr`` (constraint count).
    """

    n_var: int
    n_obj: int
    representation: str

    def evaluate(self, solution: NDArray[Any]) -> NDArray[Any]: ...
