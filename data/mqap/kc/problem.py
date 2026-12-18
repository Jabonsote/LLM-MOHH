"""Problema mQAP (formato KC) como `ElementwiseProblem` de pymoo.

Decisión: permutación `x` con `x[i]` = locación (0..n-1) asignada a la
instalación i. Objetivos: para cada matriz de flujo B_r,

    f_r(x) = sum_{i,j} A[x_i, x_j] * B_r[i, j]      (mínimo)

donde A es la matriz de distancias entre locaciones. Con k flujos se obtiene un
problema con k objetivos. n_var = n; encaja con samplers/crossovers/mutaciones
de permutación de pymoo sin reparación.
"""

from __future__ import annotations

import numpy as np
from pymoo.core.problem import ElementwiseProblem


class KCMQAP(ElementwiseProblem):
    """mQAP k-objetivo (Knowles-Corne)."""

    def __init__(self, n: int, k: int, A, B, **kwargs):
        self.n = int(n)
        self.k = int(k)
        self.A = np.asarray(A, dtype=float)
        self.B = [np.asarray(b, dtype=float) for b in B]
        super().__init__(n_var=self.n, n_obj=self.nobj(), xl=0, xu=self.n - 1, **kwargs)

    def nobj(self):
        return len(self.B)

    def _evaluate(self, X, out, *args, **kwargs):
        x = np.round(X).astype(int)
        A_sub = self.A[np.ix_(x, x)]
        out["F"] = [float(np.sum(A_sub * b)) for b in self.B]
