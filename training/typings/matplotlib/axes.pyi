# Copyright (c) 2026 Jaroslav Tóth
from collections.abc import Sequence
from typing import Literal

class _Artist: ...

class _Spines:
    def __getitem__(self, key: slice) -> _Spines: ...
    def set_visible(self, b: bool) -> None: ...

class Axes:
    spines: _Spines
    def set_title(self, label: str, *, loc: Literal["left"], color: str, fontweight: Literal["bold"]) -> object: ...
    def annotate(
        self,
        text: str,
        xy: tuple[float, float],
        *,
        xycoords: Literal["axes fraction"],
        color: str,
        fontsize: Literal["small"],
    ) -> object: ...
    def set_xlabel(self, xlabel: str, *, color: str) -> object: ...
    def set_xlim(self, left: float, right: float) -> object: ...
    def set_ylim(self, bottom: float, top: float) -> object: ...
    def set_yscale(self, value: Literal["log", "symlog"]) -> None: ...
    def set_axisbelow(self, b: bool) -> None: ...
    def tick_params(self, *, colors: str) -> None: ...
    def grid(self, *, color: str) -> None: ...
    def axhline(self, y: float, *, color: str, linewidth: float) -> object: ...
    def plot(
        self,
        x: Sequence[float],
        y: Sequence[float],
        /,
        *,
        color: str,
        linewidth: float,
        marker: str | None,
        label: str | None,
    ) -> object: ...
    def bar(
        self,
        x: Sequence[float],
        height: Sequence[float],
        *,
        width: float,
        label: str,
        color: str,
        edgecolor: str,
    ) -> object: ...
    def set_xticks(self, ticks: Sequence[float], labels: Sequence[str]) -> object: ...
    def stackplot(
        self,
        x: Sequence[float],
        y: Sequence[Sequence[float]],
        /,
        *,
        labels: Sequence[str],
        colors: Sequence[str],
        edgecolor: str,
        linewidth: float,
    ) -> object: ...
    def get_legend_handles_labels(self) -> tuple[list[_Artist], list[str]]: ...
    def legend(
        self,
        handles: Sequence[_Artist],
        labels: Sequence[str],
        *,
        loc: Literal["center left"],
        bbox_to_anchor: tuple[float, float],
        frameon: bool,
        labelcolor: str,
    ) -> object: ...
