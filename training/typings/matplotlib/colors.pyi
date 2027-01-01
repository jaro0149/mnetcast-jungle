# Copyright (c) 2026 Jaroslav Tóth
from collections.abc import Sequence
from typing import Self

class LinearSegmentedColormap:
    @classmethod
    def from_list(cls, name: str, colors: Sequence[str]) -> Self: ...
    def __call__(self, value: float, /) -> tuple[float, float, float, float]: ...

def to_hex(c: tuple[float, float, float, float]) -> str: ...
