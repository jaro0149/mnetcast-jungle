# Copyright (c) 2026 Jaroslav Tóth

from typing import Self

import torch

class BaseData:
    def to(
        self,
        device: int | str | torch.device,
        *args: str,
        non_blocking: bool = ...,
    ) -> Self: ...
