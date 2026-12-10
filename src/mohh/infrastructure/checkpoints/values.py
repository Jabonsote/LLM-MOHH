"""Strict JSON scalar and sequence readers for checkpoint schemas."""

from collections.abc import Mapping
from math import isfinite


def read_list(payload: Mapping[str, object], key: str) -> list[object]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise ValueError(f"checkpoint {key} must be a list")
    return value


def read_int(payload: Mapping[str, object], key: str) -> int:
    value = payload.get(key)
    if type(value) is not int:
        raise ValueError(f"checkpoint {key} must be an integer")
    return value


def read_bool(payload: Mapping[str, object], key: str) -> bool:
    return boolean(payload.get(key))


def read_string(payload: Mapping[str, object], key: str) -> str:
    return string(payload.get(key))


def read_float(payload: Mapping[str, object], key: str) -> float:
    return finite_float(payload.get(key))


def boolean(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("checkpoint value must be boolean")
    return value


def string(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("checkpoint value must be a string")
    return value


def finite_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("checkpoint score must be numeric")
    result = float(value)
    if not isfinite(result):
        raise ValueError("checkpoint score must be finite")
    return result


def ints(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    )


def strings(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def nonnegative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def genomes(value: object) -> bool:
    return isinstance(value, list) and all(ints(genome) for genome in value)
