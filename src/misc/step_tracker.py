import threading

import torch
from jaxtyping import Int64
from torch import Tensor
from torch.multiprocessing import Manager


class StepTracker:
    lock: threading._RLock  # type: ignore[name-defined]
    step: Int64[Tensor, ""]

    def __init__(self):
        self.lock = Manager().RLock()  # ty: ignore[invalid-assignment]
        self.step = torch.tensor(0, dtype=torch.int64).share_memory_()

    def set_step(self, step: int) -> None:
        with self.lock:
            self.step.fill_(step)

    def get_step(self) -> int:
        with self.lock:
            return int(self.step.item())
