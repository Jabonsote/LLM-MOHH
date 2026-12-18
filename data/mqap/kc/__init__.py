"""Formato KC del generador Knowles-Corne (http://staff.cs.manchester.ac.uk/~jknowles/mQAP/).

Cita: Joshua Knowles and David Corne. 2003. Instance Generators and Test Suites
for the Multiobjective Quadratic Assignment Problem.

Estructura del archivo: enteros `n` (instalaciones) y `k` (#objetivos), matriz
de distancias `A` (n x n) y `k` matrices de flujo `B1..Bk` (n x n).
"""

from instances.mqap.kc.parser import read_kc
from instances.mqap.kc.problem import KCMQAP

__all__ = ["read_kc", "KCMQAP"]
