# 项目状态跟踪

## 1. 当前状态

- 上游：DepthSplat（CVPR 2025），`main` 分支，基线提交 `2dad25a Add ReSplat update`。
- 主要资产：`src/`（模型、数据、评测、可视化）、`config/`（Hydra）、`scripts/`（训练/深度预测命令）、`assets/`（评测索引 JSON）、`src/scripts/`（DL3DV 数据转换）。
- 本地开发环境：macOS（arm64），可运行 Python 3.12 与 CPU 侧脚本；无 CUDA GPU。
- 文档体系已按 AGENTS.md 规范建立（`docs/`、`.agents/project`、`.agents/memory`、`.agents/rules`）。
- 无自动化测试套件（仓库无 `tests/`、无 pytest 配置）；回归依赖 lint/type 检查与小样本运行。

## 2. 本轮已完成工作

### 2.1 环境与依赖（uv + Python 3.12）
- 删除 `requirements.txt`，新增 `pyproject.toml`、`.python-version`（3.12）、`uv.lock`。
- 基础依赖固定 `torch==2.4.0`、`torchvision==0.19.0`、`pytorch-lightning==2.4.0`；`cuda` extra 含 `xformers==0.0.27.post2`；`diff-gaussian-rasterization-modified` 保留为 CUDA 机器手动 `uv pip install git+...`；`dev` 组含 `ruff`、`ty`。CUDA 机器安装顺序：`uv sync --extra cuda` → 安装 cu124 torch/torchvision wheel → 安装光栅化器。
- `numpy` 版本从 `1.24.4` 调整为 `1.26.4`（Python 3.12 兼容）。
- `[tool.uv] package = false`，代码以 `python -m src.main` 从仓库根导入。

### 2.2 代码质量
- 新增 `ruff.toml`（line-length 120、target py312、E/W/F/I/B/UP/SIM/C4/N/PIE/RET/RUF）。
- 修复 3 处 `F821` 未定义名（运行时必崩的明显 bug；修复由代码质量并行任务合入 `src/`，合入前 `ruff check --select F821 src` 仍会报这 3 处）：
  1. `src/misc/render_utils.py:290`：`media.VideoWriter(...)` 中 `media` 未定义（文件顶部 `import mediapy as media` 被注释）。
  2. `src/model/encoder/unimatch/ldm_unet/attention.py:209`：`return _forward(x, context)` 应为 `return self._forward(x, context)`。
  3. `src/model/encoder/visualization/encoder_visualizer_depthsplat.py:88`：`export_ply(...)` 未导入（文件顶部 `from ...ply_export import export_ply` 被注释）。
- 处理 `F722`：jaxtyping 形状字符串（`Float[Tensor, "3 _ _"]`）被 ruff 误报为前向注解语法错误；在 `ruff.toml` 的 `ignore` 中豁免 `F722` 并注释原因（jaxtyping 合法语法）。
- `ruff.toml` 增加对第三方 vendored 代码（UniMatch / LDM-UNet）的说明性 per-file ignores（`__init__.py` 的 `F401`、vendored 目录保留 F821/F811 等正确性规则）。

### 2.3 调试配置
- `.vscode/` 下提供 uv 虚拟环境解释器与 `src.main` 模块启动/调试配置（与其他维护任务共享）。

### 2.4 文档重组
- 新增 `docs/01-user-manual.md`：完整中文用户手册（uv 安装、cu124/cuda extra 安装、权重下载、数据集要点、训练、评测、视频渲染、深度预测、输出产物、配置项、显存参考、排障、FAQ）。
- 迁移 `DATASETS.md` → `docs/02-datasets.md`、`MODEL_ZOO.md` → `docs/03-model-zoo.md`，删除根目录副本，修正文档内相对链接（`src/scripts` → `../src/scripts`）。
- 重写 `README.md`：保留标题/作者/论文链接/teaser/Updates，新增文档导航与 Quick Start（uv 命令），移除与手册重复的长篇训练/评测/渲染命令，保留相机约定、引用与致谢。
- 新增 `.agents/project/01-architecture-design.md`（分层架构、相机/配置/类型/权重约定、训练与测试数据流、模块地图）。
- 新增 `.agents/project/02-development-roadmap.md`（本轮维护计划与验收标准）。
- 新增 `.agents/rules/01-python-development-rules.md`（uv、py312、ruff/ty、typed dataclass 配置、jaxtyping、相机约定、Hydra 覆盖、无 CUDA lint 环境）。

## 3. 已发现的仓库问题（原样记录）

- `scripts/dl3dv_depthsplat_train.sh` 第二阶段微调引用的 `pretrained/depthsplat-gs-base-re10k-256x448-view2-76a0605a.pth` 不在 Model Zoo 最新列表中（256x448 官方权重为 `...-fea94f65.pth`）；手册 6.3 节已标注并给出替代做法。
- `config/dataset/view_sampler_dataset_specific_config/evaluation_dl3dv.yaml` 默认 `assets/dl3dv_360_v5.json` 在当前 `assets/` 中不存在；评测命令必须显式传 `dataset.view_sampler.index_path`。训练期 DL3DV 完整评测还引用 `assets/dl3dv_start_0_distance_50_ctx_6v_tgt_8v.json`，同样未随仓库提供。
- `config/model/encoder/depthsplat.yaml` 中 `unimatch_weights_path` 未被任何代码读取（权重实际走 `checkpointing.pretrained_mvdepth`）。
- `MultiViewUniMatch` 通过 `torch.hub.load("facebookresearch/dinov2", ...)` 拉取 DINOv2，首次运行需联网。
- `src/main.py` 中 `test.output_path` 在 `test_step` 运行时被覆盖为 `<output_dir>/metrics`，YAML 里的 `outputs/test` 不生效。
- 深度预测脚本的命令里重复传了两次 `test.compute_scores=false`（无功能影响，手册已合并）。

## 4. 待办与风险

- **CUDA-only 依赖无法在 macOS 验证**：`diff-gaussian-rasterization-modified`、`xformers` 的安装与运行只能在 Linux + CUDA 12.4 机器上确认；`uv sync --extra cuda`、cu124 wheel 安装步骤需在目标机器实测。
- **无测试套件**：模型前向、训练、评测、渲染仅能做静态检查；若需要回归保障，后续应补充最小单元测试（配置解析、数据 shim、指标计算、索引解析）与小样本 GPU smoke test。
- **质量门禁最终结果**（合并后本地实测，Python 3.12 `.venv`）：`uv run ruff check .` → All checks passed；`uv run ruff format --check .` → 84 files already formatted；`uv run ty check` → All checks passed。`ty` 对 CUDA-only 模块（`diff_gaussian_rasterization`、`xformers.**`、`mediapy`）配置了 `allowed-unresolved-imports`，对 vendored `src/model/encoder/unimatch/**` 使用子树 override 放宽动态张量类型告警（`unresolved-reference` 保持开启）。
- **`docs/html/index.html`** 架构与算法原理文档已合入，并在 README 与用户手册第 14 节加入链接；公式由 MathJax CDN 渲染（离线时回退显示原始 TeX）。
- **DL3DV 训练期评测路径**：`assets/dl3dv_start_0_distance_50_ctx_6v_tgt_8v.json` 缺失会导致 `eval_model_every_n_val>0` 且 6 视图的 DL3DV 训练在评测阶段失败；如需训练 DL3DV 6 视图，应补齐该索引或调整 `train.eval_model_every_n_val`。
- **字节码缓存与 `__init__.py`**：最终方案为项目内 `.pycache/`（`.gitignore` 已加 `.pycache/`）。根目录 `.envrc` 设置 `PYTHONPYCACHEPREFIX="$PWD/.pycache"`，本机 `~/.config/zsh/.zshrc` 加了 direnv hook；`.vscode/launch.json`、`.vscode/settings.json` 设为 `${workspaceFolder}/.pycache`。全局 `~/.zshenv` 的 `PYTHONPYCACHEPREFIX` 已撤销（避免影响其他项目/conda 解释器）。保留 `src/__init__.py`（普通包，`ty` 无需 `environment.root`）；`src/model/encoder/unimatch/ldm_unet/__init__.py` 保持上游删除状态（空文件，namespace 导入正常）。全部 `__pycache__`（含 `.venv` 内）已清理。
- **未提交**：按 AGENTS.md 要求，所有修改等待审批后再 commit。
