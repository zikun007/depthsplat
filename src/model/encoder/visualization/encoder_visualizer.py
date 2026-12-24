from abc import ABC, abstractmethod
from typing import Any

from jaxtyping import Float
from torch import Tensor


class EncoderVisualizer[T_cfg, T_encoder](ABC):
    cfg: T_cfg
    encoder: T_encoder

    def __init__(self, cfg: T_cfg, encoder: T_encoder) -> None:
        self.cfg = cfg
        self.encoder = encoder

    @abstractmethod
    def visualize(
        self,
        context: Any,
        global_step: int,
    ) -> dict[str, Float[Tensor, "3 _ _"]]:
        pass
