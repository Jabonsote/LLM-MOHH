"""Translate a domain problem into pymoo's elementwise contract."""

from typing import Any

import numpy as np
from pymoo.core.problem import ElementwiseProblem  # type: ignore[import-untyped]

from mohh.problems.contracts import Problem


class PymooProblem(ElementwiseProblem):  # type: ignore[misc]
    """Generic adapter that delegates calculation to a domain problem."""

    def __init__(self, problem: Problem):
        self.domain_problem = problem
        super().__init__(
            n_var=problem.n_var,
            n_obj=problem.n_obj,
            xl=0,
            xu=problem.n_var - 1,
        )

    def _evaluate(self, x: Any, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        out["F"] = self.domain_problem.evaluate(np.asarray(x))


class PymooMQAP(PymooProblem):
    """Backward-compatible name for the generic problem adapter."""
