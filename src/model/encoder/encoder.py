from abc import ABC, abstractmethod
from typing import Any

from torch import nn

from ...dataset.types import DataShim


class Encoder[T](nn.Module, ABC):
    cfg: T

    def __init__(self, cfg: T) -> None:
        super().__init__()
        self.cfg = cfg

    @abstractmethod
    def forward(self, context: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        pass

    def get_data_shim(self) -> DataShim:
        """The default shim doesn't modify the batch."""
        return lambda x: x
