"""Immutable append-only traces shared by successive search boundaries."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TypeVar, overload

T = TypeVar("T")
_BLOCK = 64


@dataclass(frozen=True, slots=True, eq=False)
class Trace(Sequence[T]):
    blocks: tuple[tuple[T, ...], ...]

    def __len__(self) -> int:
        return (
            (len(self.blocks) - 1) * _BLOCK + len(self.blocks[-1]) if self.blocks else 0
        )

    def extends(self, prior: "Trace[T]") -> bool:
        """Verify shared blocks and the last partial block before emitting a delta."""
        if len(self) < len(prior):
            return False
        if not prior.blocks:
            return True
        last = len(prior.blocks) - 1
        return all(self.blocks[i] is prior.blocks[i] for i in range(last)) and all(
            self.blocks[last][i] is value for i, value in enumerate(prior.blocks[last])
        )

    def tolist(self) -> list[T]:
        return list(self)

    def replace_last(self, item: T) -> "Trace[T]":
        """Replace the final entry while sharing all preceding blocks."""
        if not self.blocks:
            raise IndexError("cannot replace an item in an empty trace")
        last = self.blocks[-1]
        return Trace((*self.blocks[:-1], (*last[:-1], item)))

    def __iter__(self) -> Iterator[T]:
        for block in self.blocks:
            yield from block

    @overload
    def __getitem__(self, key: int) -> T: ...
    @overload
    def __getitem__(self, key: slice) -> tuple[T, ...]: ...
    def __getitem__(self, key: int | slice) -> T | tuple[T, ...]:
        if isinstance(key, slice):
            return tuple(self[i] for i in range(*key.indices(len(self))))
        if key < 0:
            key += len(self)
        if key < 0 or key >= len(self):
            raise IndexError(key)
        return self.blocks[key // _BLOCK][key % _BLOCK]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (Trace, tuple)):
            return tuple(self) == tuple(other)
        return NotImplemented


def append_trace(values: tuple[T, ...] | Trace[T], item: T) -> Trace[T]:
    blocks = (
        values.blocks
        if isinstance(values, Trace)
        else tuple(values[i : i + _BLOCK] for i in range(0, len(values), _BLOCK))
    )
    if blocks and len(blocks[-1]) < _BLOCK:
        return Trace((*blocks[:-1], (*blocks[-1], item)))
    return Trace((*blocks, (item,)))
