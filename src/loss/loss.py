from abc import ABC, abstractmethod
from dataclasses import fields
from typing import Any, cast

from jaxtyping import Float
from torch import Tensor, nn

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians


class Loss[T_cfg, T_wrapper](nn.Module, ABC):
    cfg: T_cfg
    name: str

    def __init__(self, cfg: T_wrapper) -> None:
        super().__init__()

        # Extract the configuration from the wrapper.
        (field,) = fields(cast(Any, type(cfg)))
        self.cfg = getattr(cfg, field.name)
        self.name = field.name

    @abstractmethod
    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        *args: Any,
        **kwargs: Any,
    ) -> Float[Tensor, ""]:
        pass
