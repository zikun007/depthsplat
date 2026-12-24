# Python 开发规范

适用于 `src/**`、`scripts/**`、`*.py` 与仓库级配置。所有命令在仓库根目录执行。

## 1. 环境与依赖管理（uv + Python 3.12）

- 使用 [uv](https://docs.astral.sh/uv/) 管理虚拟环境与依赖，禁止提交 `requirements.txt` 或手工 `pip install` 列表。
- `.python-version` 固定 `3.12`；`pyproject.toml` 的 `requires-python = ">=3.12,<3.13"`。
- 常用命令：

```bash
uv sync                 # 创建/同步 .venv（macOS 默认 CPU wheels）
uv run python -m src.main ...   # 运行入口（等价于激活 .venv 后 python -m src.main）
uv sync --dev           # 安装 ruff / ty 开发依赖
```

- 依赖变更必须同步更新 `pyproject.toml`（必要时 `uv lock`），版本号尽量精确固定（本项目使用 `==`）。
- CUDA-only 依赖放在 `[project.optional-dependencies] cuda`（`xformers`）；`diff-gaussian-rasterization-modified` 为 git CUDA 依赖，不写入 `pyproject.toml`，由 CUDA 机器手动 `uv pip install git+...`。CUDA 机器安装顺序为 `uv sync --extra cuda` → cu124 torch/torchvision wheel → 光栅化器（wheel 放在 `uv sync` 之后避免被覆盖）。
- 修改依赖时不得把 `torch`/`torchvision` 的 cu124 版本号改掉（保持 2.4.0 / 0.19.0 与 CUDA wheel 对应）。
- 新增依赖前先确认标准库或现有依赖能否完成；删除不再使用的依赖。

## 2. 代码质量门禁（ruff + ty）

提交前三条命令必须全绿：

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

- 配置位于 `ruff.toml`（line-length 120、`target-version = "py312"`、规则集 E/W/F/I/B/UP/SIM/C4/N/PIE/RET/RUF）。
- 不要新增无说明的 `# noqa` 或全局 ignore；确需豁免时在 `ruff.toml` 写明原因（例如 `F722` 是 jaxtyping 形状字符串导致的误报）。
- 修复优先于豁免：`F821` 未定义名、`F811` 重定义、`B`/`UP`/`SIM` 等正确性与现代化规则必须在代码中修复。
- 格式化交给 `ruff format`（已对第一方代码全量执行，门禁为 `uv run ruff format --check .`）；`E501` 已忽略（长 URL/字符串不拆）。
- 第三方 vendored 的 `src/model/encoder/unimatch/**` 不参与格式化（`[format].exclude`），以保持与上游接近。
- 第三方 vendored 代码（`src/model/encoder/unimatch/` 下的 LDM-UNet 等）保持行为等价，只改明确的正确性 bug（如未定义名/错误调用）。
- 新增/修改公开函数、类与配置字段后运行 `ty check`；类型错误应修复，不用 `# type: ignore` 掩盖。
- 不提交 `__pycache__`、`.ruff_cache`、`.venv`、`outputs/`、`checkpoints/`、`pretrained/`、`datasets/`。
- 项目内字节码缓存统一放 `.pycache/`（已 gitignore）：仓库根 `.envrc` 设置 `PYTHONPYCACHEPREFIX="$PWD/.pycache"`，由 direnv 加载（zsh hook 已加）；`.vscode/launch.json`、`.vscode/settings.json` 同样设为 `${workspaceFolder}/.pycache`。不要在 `~/.zshenv` 设全局 `PYTHONPYCACHEPREFIX`，也不要新增 `__pycache__/` 到仓库其他位置；不要用仓库级 `.env` 依赖 `uv run --env-file`。
- `src/` 是普通包（有 `src/__init__.py`，保证 `src.*` 解析与 `python -m src.main`）；只保留有实际导出或包语义的 `__init__.py`，不新增空 `__init__.py`。ty 不需要额外的 `environment.root` 配置。

## 3. 配置：typed dataclasses 模式

- 配置分两层：Hydra YAML（`config/**`）提供值，Python dataclass 提供结构类型；通过 `src/config.py` 的 `load_typed_config` / `load_typed_root_config`（`dacite.from_dict`）转成 typed 对象。
- 新增配置项必须同时修改：
  1. 对应 dataclass 字段（`RootCfg` 或模块内 `*Cfg`，如 `EncoderDepthSplatCfg`、`DatasetRE10kCfg`、`TestCfg`、`TrainCfg`、`CheckpointingCfg`）；
  2. 对应 YAML 默认值（`config/main.yaml` 或 `config/model/encoder/depthsplat.yaml` 等）。
- 字段类型使用现代语法（`list[int]`、`int | None`、`Literal["train", "test"]`）；`Optional[...]` 仅在新代码无必要处避免使用。
- 运行入口中全局访问使用 `src/global_cfg.py`（`set_cfg`/`get_cfg`），不要在模块内缓存配置副本。
- 实验差异放在 `config/experiment/*.yaml`，用 `_global_` 与 `defaults: override /...`；不要复制整份配置。

## 4. Hydra 配置覆盖风格

- 命令行使用 Hydra 覆盖语法：`key.subkey=value`；布尔 `true/false`；列表用 `[a,b]`（如 `dataset.roots=[datasets/re10k_720p]`、`dataset.image_shape=[512,960]`）；`null` 表示空。
- 路径类覆盖（`dataset.roots`、`checkpointing.pretrained_model`、`dataset.view_sampler.index_path`、`output_dir`）保持相对仓库根。
- 覆盖顺序：后写的覆盖先写的；不要把同一参数重复写两遍。
- `+experiment=re10k|dl3dv` 选择实验配置；未在默认 defaults 中的组件才需要 `+`（如 `+experiment=...`）。
- 脚本（`scripts/*.sh`）中的命令保持参数一行一个、末尾 `\` 换行，便于复制执行。

## 5. jaxtyping 与运行时类型检查

- 张量形状用 jaxtyping 标注：`Float[Tensor, "batch view 4 4"]`、`Int64[Tensor, " context_view"]`、`UInt8[Tensor, "..."]`；维度名保持语义化（`b/v/c/h/w` 或 `batch/view`），同一函数内一致。
- 单引号/双引号内的 shape 字符串不要用 ruff 自动“修复”为不合法注解；`F722` 已在 `ruff.toml` 中豁免。
- 自定义类型（如 `Gaussians`、`DecoderOutput`、`BatchedExample`）使用 dataclass 或明确类型别名，不返回裸 dict（除非接口约定如 encoder 返回 `{"gaussians", "depths"}`）。
- `src/main.py` 通过 `beartype` 安装导入钩子；新增/修改函数签名时确保标注与实际传参一致，避免运行时类型检查失败。
- 类型注解中使用 `TYPE_CHECKING` 或延迟注解处理循环导入，避免为注解引入运行时循环依赖。

## 6. 相机与几何约定

- **内参**：3×3 归一化矩阵，`fx/W`、`fy/H`、`cx/W`、`cy/H`；任何缩放/裁剪图像时同步更新内参（见 `src/dataset/shims/crop_shim.py`、`patch_shim.py`）。与 UniMatch 等像素坐标接口转换时显式乘回宽高。
- **外参**：OpenCV 约定 camera-to-world 4×4 齐次矩阵（`+X` 右、`+Y` 下、`+Z` 指向屏幕内）；水平翻转等增强需同步变换外参（见 `augmentation_shim.reflect_extrinsics`）。
- 深度范围通过 `dataset.near` / `dataset.far` 转为逆深度区间（`min_depth=1/far`、`max_depth=1/near`）；不要假设固定的米制尺度。
- 新增数据集/位姿转换必须遵守以上约定，并在测试/文档中说明；不要在模型内部做隐式坐标系转换。

## 7. 无 CUDA 的 lint/开发环境

- 本地 lint/type 环境（macOS）不安装 CUDA-only 依赖；规则配置不得要求导入 `xformers`、`diff_gaussian_rasterization` 或运行 CUDA 代码。
- `src/model/decoder/cuda_splatting.py`、`cross_attention.py` 等 CUDA 路径只做静态检查；不要为了让 lint 通过而删改运行时断言（如 `assert XFORMERS_AVAILABLE`）或引入假 fallback。
- 需要运行验证时使用 CPU 侧代码（`src/scripts/*.py`、配置解析、shim、指标计算）或说明需在 CUDA 机器上验证。
- 不在代码中加入“仅 macOS 可用”或“仅 CUDA 可用”的运行时分支来绕过检查；平台差异由依赖安装文档说明。

## 8. 其他编码约定

- 保持 `src.*` 绝对/相对导入风格与现有文件一致；`src` 内文件用相对导入，入口与跨包使用 `src.xxx`。
- 不引入与本项目交互/日志约定冲突的第三方框架（Lightning 日志、wandb、Hydra 2.x）。
- 删除不再使用的代码、注释掉的死代码与临时脚本；不要用注释保留旧实现。
- 修改配置字段名、脚本参数或公开行为时，同步更新 `docs/01-user-manual.md`、`docs/02-datasets.md`、`docs/03-model-zoo.md`（如涉及）以及 README 导航。
- commit 前需审批（AGENTS.md）；不擅自提交，不修改与本任务无关的文件。
