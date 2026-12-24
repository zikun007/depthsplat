# 开发路线图：工程维护轮次

本轮目标是在不改动模型算法语义的前提下，把项目从“上游研究代码 + pip/requirements.txt”整理为可维护的工程基线：现代 Python 环境（uv + Python 3.12）、代码质量门禁（ruff / ty）、调试配置、分类文档体系与架构说明。

## 1. 范围与约束

- 不改变模型结构、训练/评测超参与数值行为（除明确的依赖版本兼容调整外）。
- 不提交 git commit（AGENTS.md 要求 commit 前审批）。
- 保留上游论文信息、模型下载链接、相机约定与许可证/致谢。
- 本地环境为 macOS（arm64），无 CUDA：CUDA-only 依赖与 GPU 运行路径无法在本机验证，需在文档中明确说明。

## 2. 工作任务

### 2.1 环境迁移：uv + Python 3.12
- 删除 `requirements.txt`，新增 `pyproject.toml`：
  - `requires-python = ">=3.12,<3.13"`，`.python-version` 固定 `3.12`。
  - 基础依赖固定关键版本：`torch==2.4.0`、`torchvision==0.19.0`、`pytorch-lightning==2.4.0`、`numpy==1.26.4`、`hydra-core`、`wandb`、`jaxtyping`、`beartype` 等。
  - `numpy` 由 `1.24.4` 调整为 `1.26.4`（Python 3.12 兼容；1.24 无 py312 支持）。
  - CUDA-only 依赖放入 `cuda` extra：`xformers==0.0.27.post2`；`diff-gaussian-rasterization-modified` 为 git 依赖，由 CUDA 机器手动 `uv pip install`（避免 `uv lock` 拉取）。
  - `dev` 依赖组：`ruff`、`ty`。
  - `[tool.uv] package = false`（代码以 `src.*` 从仓库根导入）。
- `uv sync` 创建 `.venv`；macOS 使用 PyPI CPU wheels；CUDA 机器先 `uv sync --extra cuda`，再安装 cu124 torch/torchvision wheel（避免被 `uv sync` 覆盖）并手动安装光栅化器。

### 2.2 代码质量：ruff + ty 清理
- 新增 `ruff.toml`（line-length 120、target py312、规则集 E/W/F/I/B/UP/SIM/C4/N/PIE/RET/RUF）。
- 修复 ruff `F821` 未定义名 3 处：
  - `src/misc/render_utils.py`：`media` 未导入（已注释的 `import mediapy as media`）导致的未定义名；
  - `src/model/encoder/unimatch/ldm_unet/attention.py`：`_forward(x, context)` 误写（应为 `self._forward(...)`）；
  - `src/model/encoder/visualization/encoder_visualizer_depthsplat.py`：`export_ply` 未导入。
- 处理 `F722`：jaxtyping 形状字符串（如 `Float[Tensor, "3 _ _"]`）被 ruff 误判为前向注解语法错误，在 `ruff.toml` 中豁免 `F722` 并注明原因。
- 运行 `ruff check`、`ruff format --check` 与 `ty check` 作为提交前门禁；在无 CUDA 的 lint 环境中不得因导入 CUDA 模块而失败（通过配置与静态检查范围解决）。

### 2.3 调试配置
- 新增 `.vscode/` 运行/调试配置，覆盖：
  - uv 管理的解释器路径（`.venv/bin/python`）；
  - 以 `src.main` 模块方式启动（`python -m src.main`，工作目录为仓库根，带 Hydra 覆盖参数）；
  - ruff/ty 的集成或任务。

### 2.4 文档重组
目标布局（AGENTS.md 规范 `NN-<description>.md`）：

```
README.md                     项目概览 + 更新 + 文档导航 + 快速开始 + 引用/致谢
docs/01-user-manual.md        完整中文用户手册（安装/权重/数据/训练/评测/渲染/深度/配置/显存/排障/FAQ）
docs/02-datasets.md           由 DATASETS.md 迁移（修正相对链接）
docs/03-model-zoo.md          由 MODEL_ZOO.md 迁移
.agents/project/01-architecture-design.md   分层架构、约定、数据流、模块地图（本文档同目录）
.agents/project/02-development-roadmap.md   本轮维护计划与验收标准
.agents/memory/01-project-status.md         进度、已完成、修复 bug、风险
.agents/rules/01-python-development-rules.md  Python 开发规范
```

- `DATASETS.md`、`MODEL_ZOO.md` 根目录副本删除（clean cutover），README 与手册中的引用全部更新为 `docs/02-datasets.md`、`docs/03-model-zoo.md`。
- README 精简：移除与手册重复的长篇训练/评测/渲染命令，仅保留概览、更新、文档导航、快速开始、相机约定、引用与致谢。
- 手册内容必须从仓库实际文件推导（`README.md`、`scripts/*.sh`、`config/**`、`src/main.py`、`src/config.py`、`src/model/model_wrapper.py`、`src/scripts/*`、`src/misc/*`），不臆造 flag 或模型名。
- `docs/html/**` 由另一并行任务负责（交互式架构文档），本轮不触碰；完成后链接从文档索引指向。

### 2.5 交互式架构文档（并行任务）
- `docs/html/` 下生成单文件/可分享的交互式架构说明（与本仓库 `01-architecture-design.md` 内容对齐），已落地为 `docs/html/index.html`。
- 要求：覆盖分层架构、模块地图、数据流、相机约定；可离线打开；不引入构建依赖。

## 3. 验收标准

1. **文件布局**：`docs/01-user-manual.md`、`docs/02-datasets.md`、`docs/03-model-zoo.md` 存在；根目录无 `DATASETS.md`、`MODEL_ZOO.md`、`requirements.txt`；`.agents/{project,memory,rules}` 下文件按 `01-...md` 编号存在。
2. **引用完整性**：`grep -rn "DATASETS\.md\|MODEL_ZOO\.md\|requirements\.txt"` 在非 html 文档与源码中无残留；README 与文档内相对链接全部可解析。
3. **手册覆盖度**：`docs/01-user-manual.md` 覆盖 `scripts/` 中每个脚本与原始 README 的每个章节（Updates、Installation、Model Zoo、Camera Conventions、Datasets、Gaussian Splatting 配置与视频渲染、Evaluation 全部模型/视图/零样本、ACID、Training 含权重与多卡规则、Depth Prediction、Citation、Acknowledgements），命令与参数可从源码/配置逐一对照。
4. **环境可行性**：干净环境 `uv sync` 成功；macOS 可运行 `ruff check` / `ruff format --check` / `ty check`；CUDA 安装步骤在文档中给出且与 `pyproject.toml` 一致。
5. **代码质量**：`F821` 修复已落地；`F722` 在 `ruff.toml` 中说明豁免原因；无新增未解释的 lint 豁免。
6. **文档一致性**：README 不再重复手册长命令；架构文档的模块路径与实际文件一致；memory 记录风险（CUDA 依赖无法在 macOS 验证、无测试套件）。
7. **不提交**：所有修改保持工作区状态，等待审批后提交。
