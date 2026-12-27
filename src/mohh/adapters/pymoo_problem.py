"""Translate a domain problem into pymoo's elementwise contract."""

from typing import Any

import numpy as np
from pymoo.core.problem import ElementwiseProblem  # type: ignore[import-untyped]

from mohh.problems.contracts import Problem
from mohh.problems.mqap import MQAP


class PymooProblem(ElementwiseProblem):  # type: ignore[misc]
    """Generic adapter that delegates calculation to a domain problem."""

    def __init__(self, problem: Problem):
        if not _is_positive_integer(getattr(problem, "n_var", None)):
            raise ValueError("problem variable count must be a positive integer")
        if not _is_positive_integer(getattr(problem, "n_obj", None)):
            raise ValueError("problem objective count must be a positive integer")
        representation = getattr(problem, "representation", None)
        if not isinstance(representation, str) or not representation.strip():
            raise ValueError("problem representation must be declared")
        self.domain_problem = problem
        self.representation = representation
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


def _is_positive_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class PymooMQAP(PymooProblem):
    """Backward-compatible name for the generic problem adapter."""


class BatchMQAP(PymooProblem):
    """Evaluate pymoo's full offspring batch in one NumPy call."""

    def __init__(self, problem: MQAP):
        super().__init__(problem)
        self.elementwise = False

    def _evaluate(self, x: Any, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        out["F"] = self.domain_problem.evaluate_batch(x).astype(np.float64)
