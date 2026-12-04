"""Translate a domain problem into pymoo's elementwise contract."""

from typing import Any

import numpy as np
from pymoo.core.problem import ElementwiseProblem  # type: ignore[import-untyped]

from mohh.problems.contracts import Problem


class PymooProblem(ElementwiseProblem):  # type: ignore[misc]
    """Generic adapter that delegates calculation to a domain problem."""

    def __init__(self, problem: Problem):
        self.domain_problem = problem
        lower = getattr(problem, "lower_bounds", 0)
        upper = getattr(problem, "upper_bounds", problem.n_var - 1)
        super().__init__(
            n_var=problem.n_var,
            n_obj=problem.n_obj,
            xl=lower,
            xu=upper,
        )

    def _evaluate(self, x: Any, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        values = np.asarray(
            self.domain_problem.evaluate(np.asarray(x)), dtype=np.float64
        )
        if (
            values.shape != (self.domain_problem.n_obj,)
            or not np.isfinite(values).all()
        ):
            raise ValueError("problem evaluation must return finite objective values")
        out["F"] = values


class PymooMQAP(PymooProblem):
    """Backward-compatible name for the generic problem adapter."""
