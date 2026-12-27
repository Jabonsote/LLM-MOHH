"""Mathematical multiobjective quadratic assignment problem."""

import hashlib
import json
from typing import cast

import numpy as np
from numpy.typing import NDArray


class MQAP:
    """Finite minimization problem over facility permutations."""

    representation = "permutation"

    def __init__(self, distance: NDArray[np.int64], flows: NDArray[np.int64]):
        distance = _matrix(distance, "distance")
        flows = _integer_array(flows, "flows")
        if flows.ndim != 3 or flows.shape[0] < 2 or flows.shape[1:] != distance.shape:
            raise ValueError("flows must have shape (K, n, n), K >= 2")
        if distance.shape[0] < 2:
            raise ValueError("at least two facilities are required")
        _validate_objective_range(distance, flows)
        self.distance = distance.copy()
        self.flows = flows.astype(np.int64, copy=True)
        self.n_var = distance.shape[0]
        self.n_obj = flows.shape[0]
        self._expected_permutation = np.arange(self.n_var)

    def evaluate(self, solution: NDArray[np.int64]) -> NDArray[np.int64]:
        """Return objective values for one valid permutation."""
        raw = np.asarray(solution)
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("solution must be an integer permutation")
        if not _valid_permutation(raw, self.n_var, self._expected_permutation):
            raise ValueError("solution must be a permutation")
        permutation = raw.astype(np.int64, copy=False)
        assigned = self.distance[permutation[:, None], permutation[None, :]]
        return cast(NDArray[np.int64], np.einsum("kij,ij->k", self.flows, assigned))

    def evaluate_batch(self, solutions: NDArray[np.int64]) -> NDArray[np.int64]:
        """Evaluate a population with the same integer arithmetic as evaluate."""
        x = np.asarray(solutions)
        if (
            x.ndim != 2
            or x.shape[1] != self.n_var
            or not np.issubdtype(x.dtype, np.integer)
            or not np.all(np.sort(x, axis=1) == self._expected_permutation)
        ):
            raise ValueError("solutions must be integer permutations")
        assigned = self.distance[x[:, :, None], x[:, None, :]]
        return np.einsum("kij,bij->bk", self.flows, assigned)

    @property
    def content_sha256(self) -> str:
        """Hash the effective matrices used by this problem instance."""
        digest = hashlib.sha256()
        for name, values in (("distance", self.distance), ("flows", self.flows)):
            array = np.ascontiguousarray(values)
            digest.update(name.encode("ascii"))
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(
                json.dumps(array.shape, separators=(",", ":")).encode("ascii")
            )
            digest.update(array.tobytes(order="C"))
        return digest.hexdigest()


def _matrix(values: NDArray[np.int64], name: str) -> NDArray[np.int64]:
    array = _integer_array(values, name)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    return array.astype(np.int64, copy=False)


def _integer_array(values: NDArray[np.int64], name: str) -> NDArray[np.int64]:
    if isinstance(values, np.ndarray) and values.dtype.kind in "iu":
        if (
            values.dtype.kind == "u"
            and values.size
            and int(values.max()) > np.iinfo(np.int64).max
        ):
            raise ValueError(f"{name} must contain integers")
        return values
    raw = np.asarray(values, dtype=object)
    if any(not _is_int64_value(value) for value in raw.flat):
        raise ValueError(f"{name} must contain integers")
    return np.asarray(values)


def _is_int64_value(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        return False
    return -(2**63) <= int(value) < 2**63


def _valid_permutation(
    values: NDArray[np.integer],
    size: int,
    expected: NDArray[np.int64],
) -> bool:
    """Use a linear dense-domain check for larger instances."""
    if len(values) != size:
        return False
    if size < 64:
        return bool(np.array_equal(np.sort(values), expected))
    if int(values.min()) < 0 or int(values.max()) >= size:
        return False
    counts = np.bincount(values.astype(np.int64, copy=False), minlength=size)
    return bool(np.all(counts == 1))


def _validate_objective_range(
    distance: NDArray[np.int64], flows: NDArray[np.int64]
) -> None:
    max_distance = max(abs(int(value)) for value in distance.flat)
    max_flow = max(abs(int(value)) for value in flows.flat)
    operations = distance.shape[0] ** 2
    if operations * max_distance * max_flow > 2**63 - 1:
        raise ValueError("MQAP objective may overflow signed 64-bit arithmetic")
