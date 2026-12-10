"""Shared typing for cohort-based LLaMEA evaluation."""

from collections.abc import Callable
from typing import TypeVar

from mohh.operators.permutation import PairOperator

Candidate = TypeVar("Candidate")
OperatorParser = Callable[[Candidate], PairOperator]
