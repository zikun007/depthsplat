from omegaconf import DictConfig

cfg: DictConfig | None = None


def get_cfg() -> DictConfig:
    global cfg
    if cfg is None:
        raise RuntimeError("Global config has not been set")
    return cfg


def set_cfg(new_cfg: DictConfig) -> None:
    global cfg
    cfg = new_cfg


def get_seed() -> int:
    return get_cfg().seed
