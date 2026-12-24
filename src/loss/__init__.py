from collections.abc import Callable
from typing import Any, cast

from .loss import Loss
from .loss_lpips import LossLpips, LossLpipsCfgWrapper
from .loss_mse import LossMse, LossMseCfgWrapper

LossCfgWrapper = LossLpipsCfgWrapper | LossMseCfgWrapper

LOSSES: dict[type[LossCfgWrapper], Callable[..., Loss]] = {
    LossLpipsCfgWrapper: LossLpips,
    LossMseCfgWrapper: LossMse,
}


def get_losses(cfgs: list[LossCfgWrapper]) -> list[Loss]:
    return [cast(Any, LOSSES[type(cfg)])(cfg) for cfg in cfgs]
