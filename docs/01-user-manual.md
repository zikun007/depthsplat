# DepthSplat 用户手册

本手册覆盖 DepthSplat（CVPR 2025）的完整使用流程：环境安装、模型权重准备、数据集准备、训练、评测、视频渲染、深度预测、输出产物说明、配置项参考、显存参考与常见故障排查。所有命令均以仓库根目录为工作目录。

> 约定：文中所有 `python -m src.main ...` 命令都可以在 `uv` 虚拟环境下用 `uv run python -m src.main ...` 等价执行。`scripts/*.sh` 中写的是 `python`，使用 uv 时请加上 `uv run`（或先 `source .venv/bin/activate`）。

## 目录

- [1. 环境说明与硬件要求](#1-环境说明与硬件要求)
- [2. 环境安装（uv + Python 3.12）](#2-环境安装uv--python-312)
- [3. 模型权重准备](#3-模型权重准备)
- [4. 数据集准备](#4-数据集准备)
- [5. 快速开始（零样本评测）](#5-快速开始零样本评测)
- [6. 训练](#6-训练)
- [7. 评测](#7-评测)
- [8. 视频渲染](#8-视频渲染)
- [9. 深度预测](#9-深度预测)
- [10. 输出产物与配置项参考](#10-输出产物与配置项参考)
- [11. GPU 显存与训练配置参考](#11-gpu-显存与训练配置参考)
- [12. 常见问题排查](#12-常见问题排查)
- [13. FAQ](#13-faq)
- [14. 相关文档](#14-相关文档)

## 1. 环境说明与硬件要求

- 代码基于 PyTorch 2.4.0、torchvision 0.19.0、CUDA 12.4、Python 3.12。
- 依赖与开发工具由 `pyproject.toml` 管理（`uv sync` 会创建 `.venv`，`.python-version` 固定为 `3.12`）。
- **CUDA GPU 是训练、评测、渲染的必要条件**：`src/main.py` 中 Lightning `Trainer` 固定 `accelerator="gpu"`，且 `src/model/decoder/cuda_splatting.py` 直接导入自定义 CUDA 光栅化器 `diff_gaussian_rasterization`，`src/model/encoder/unimatch/ldm_unet/cross_attention.py` 在运行时断言 `xformers` 可用。
- macOS / CPU-only 机器：可以完成 `uv sync`、代码检查（`ruff` / `ty`）、以及只依赖 CPU 的数据转换脚本（`src/scripts/convert_dl3dv_*.py`、`generate_dl3dv_index.py`）；不能运行 `src.main` 的训练/评测/渲染。
- 自定义 CUDA 光栅化器 `diff-gaussian-rasterization-modified` 需要本地 CUDA 工具链且与 torch 2.4.0 cu124 匹配，无法在 macOS 上安装或验证。

## 2. 环境安装（uv + Python 3.12）

### 2.1 安装 uv

参考 [uv 官方安装文档](https://docs.astral.sh/uv/getting-started/installation/) 安装 `uv`，确认可用：

```bash
uv --version
```

### 2.2 创建基础环境（所有平台）

```bash
uv sync
```

该命令读取 `pyproject.toml` / `uv.lock`，在仓库根目录创建 `.venv`（Python 3.12），安装基础依赖：`torch==2.4.0`、`torchvision==0.19.0`、`pytorch-lightning==2.4.0`、`numpy==1.26.4`、`hydra-core`、`wandb`、`jaxtyping`、`beartype` 等。macOS 上 `torch`/`torchvision` 解析为 PyPI 的 CPU wheel。

### 2.3 CUDA 机器：安装 cu124 wheel 与 CUDA extras

`pyproject.toml` 默认从 PyPI 解析 `torch`/`torchvision`（版本号与 cu124 一致）。在 CUDA 机器上依次执行：

```bash
# 1. 同步环境并安装 CUDA-only 可选依赖（xformers）
uv sync --extra cuda

# 2. 用 PyTorch cu124 源替换 torch / torchvision
uv pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124

# 3. 手动安装自定义 CUDA 高斯光栅化器
uv pip install git+https://github.com/dcharatan/diff-gaussian-rasterization-modified
```

说明：

- `cuda` extra 只包含 `xformers==0.0.27.post2`；`diff-gaussian-rasterization-modified` 是 git 依赖，不写入 `pyproject.toml`（避免 `uv lock` 拉取），必须在 CUDA 机器上手动安装。
- cu124 wheel 放在 `uv sync` 之后安装，因为 `uv sync` 会按 `uv.lock` 从 PyPI 重新同步 `torch`/`torchvision`。之后再执行 `uv sync`（如安装其他依赖）时请留意不要覆盖掉 cu124 版；如被覆盖，重新执行第 2 步。
- 验证安装：

```bash
uv run python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
uv run python -c "import xformers; print(xformers.__version__)"
uv run python -c "from diff_gaussian_rasterization import GaussianRasterizer; print('rasterizer ok')"
```

### 2.4 开发工具（可选）

`pyproject.toml` 的 `dev` 依赖组包含 `ruff` 与 `ty`：

```bash
uv sync --dev
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

### 2.5 字节码缓存（统一保存到项目内 `.pycache/`）

本仓库约定：**所有 Python 字节码缓存都放在项目内的 `.pycache/`**，不在仓库其他位置生成 `__pycache__`。`.pycache/` 已写入 `.gitignore`，属于可随时删除的构建产物（`rm -rf .pycache` 不影响源码与 `.venv`）。

仓库根目录的 `.envrc` 固定了前缀：

```bash
export PYTHONPYCACHEPREFIX="$PWD/.pycache"
```

自动生效：本机 `~/.config/zsh/.zshrc` 已加 `eval "$(direnv hook zsh)"`，`cd` 进仓库即加载 `.envrc`；首次 clone 后需执行一次 `direnv allow`（仓库内的 `.envrc` 已 allow）。VS Code 的两个配置文件也不依赖 direnv：

```json
// .vscode/launch.json / .vscode/settings.json
"PYTHONPYCACHEPREFIX": "${workspaceFolder}/.pycache"
```

验证（在仓库根执行）：

```bash
uv run python -c "import sys; print(sys.pycache_prefix)"   # -> <repo>/.pycache
find . -name '__pycache__' -not -path './.git/*' -not -path './.venv/*' | wc -l   # -> 0
```

- 缓存内容是 `sys.path` 的绝对路径镜像：`.pycache/<解释器绝对路径>/lib/python3.12/...` 与 `.pycache/<venv 绝对路径>/lib/python3.12/site-packages/...`；`src/`、`.venv`、uv 解释器的 `.pyc` 都会落在这里，不会跨项目共享或误用。
- 清理：直接 `rm -rf .pycache`（或 `uv sync` 后再重建）。`.venv` 升级/重建后旧缓存会被时间戳校验失效并原地覆盖，不清理也不会读到错误字节码。
- 若不使用 direnv，可在 shell 中手动 `export PYTHONPYCACHEPREFIX="$PWD/.pycache"` 后再运行 `uv run`；或直接用 VS Code 调试/集成终端（已设置变量）。
- 注意：`uv run` 不会自动读取项目 `.env`（需要 `--env-file .env` 或 `UV_ENV_FILE`），所以使用 `.envrc` 而不是 `.env`。
- 全局 `~/.zshenv` 不再设置 `PYTHONPYCACHEPREFIX`，避免影响其他项目与系统/conda 解释器。

## 3. 模型权重准备

### 3.1 目录约定与校验

所有预训练权重默认存放在仓库根目录的 `pretrained/`。推荐用软链接指向实际模型目录：

```bash
ln -s YOUR_MODEL_PATH pretrained
```

Model Zoo 中每个文件名都带 sha256 前缀（例如 `...-cfeab6b1.pth`），可用以下命令校验：

```bash
sha256sum pretrained/depthsplat-gs-base-re10k-256x256-view2-ca7b6795.pth
```

### 3.2 下载 Gaussian Splatting 预训练模型

模型列表与训练配置见 [03-model-zoo.md](03-model-zoo.md)。例如下载 RealEstate10K small/base/large 三个模型以及 DL3DV / 高分辨率模型：

```bash
mkdir -p pretrained
wget https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth -P pretrained
wget https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-base-re10k-256x256-view2-ca7b6795.pth -P pretrained
wget https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-large-re10k-256x256-view2-e0f0f27a.pth -P pretrained
wget https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth -P pretrained
wget https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-small-re10kdl3dv-448x768-randview4-10-c08188db.pth -P pretrained
wget https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth -P pretrained
```

### 3.3 下载深度预测模型

```bash
wget https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-depth-small-352x640-randview2-8-e807bd82.pth -P pretrained
wget https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-depth-base-352x640-randview2-8-65a892c5.pth -P pretrained
```

### 3.4 训练所需的初始化权重（UniMatch + Depth Anything V2）

从头训练模型前，需要下载 [UniMatch](https://github.com/autonomousvision/unimatch) 多视图深度权重与 [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) 单目深度权重：

```bash
wget https://s3.eu-central-1.amazonaws.com/avg-projects/unimatch/pretrained/gmflow-scale1-things-e9887eda.pth -P pretrained
wget https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth -P pretrained
```

训练脚本还按模型规模引用以下 Depth Anything V2 权重，需要时一并下载：

```bash
# base / large 训练脚本使用（checkpointing.pretrained_monodepth）
wget https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth -P pretrained
wget https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth -P pretrained
```

脚本中引用的路径为：

- `checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth`（加载到 `depth_predictor`，`strict=False`）
- `checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vits.pth` / `vitb` / `vitl`（加载到 `depth_predictor`，按 checkpoint 是否含 `state_dict` 键兼容两种格式）

> 注：`config/model/encoder/depthsplat.yaml` 中的 `unimatch_weights_path` 当前未被代码读取；实际权重加载通过 `src/main.py` 的 `checkpointing.pretrained_*` 完成。`MultiViewUniMatch` 还会通过 `torch.hub.load("facebookresearch/dinov2", ...)` 拉取 DINOv2 结构，首次运行需要联网下载。

## 4. 数据集准备

完整的下载、转换脚本与目录结构见 [02-datasets.md](02-datasets.md)，这里给出要点：

- **RealEstate10K**：训练/评测主要用 256x256，源自 pixelSplat/MVSplat 处理的 360p（360x640）数据；高分辨率（720p，720x1280）需用 cross_attention_renderer 脚本下载并自行修改 `360p`→`720p`，再用 real_estate_10k_tools 转换。
  - 快速推理子集：`re10k_720p_test_subset.zip`（2 个测试场景，`datasets/re10k_720p`）。
- **DL3DV**：训练/评测分辨率 256x448（DL3DV-480p，270x480），高分辨率 448x768（DL3DV-960P，540x960，对应 `images_4`）。测试集用 DL3DV-Benchmark（140 scenes），需先运行 `src/scripts/convert_dl3dv_test.py`，再运行 `src/scripts/generate_dl3dv_index.py` 生成 `index.json`；训练集用 DL3DV-480p，需先运行 `src/scripts/convert_dl3dv_train.py`，再生成 `index.json`。转换脚本参数：`--input_dir`、`--output_dir`、`--img_subdir {images_8,images_4}`、`--n_test`、`--which_stage`、`--detect_overlap`（见脚本顶部 `argparse`）。
  - 快速推理子集：`dl3dv_960p_test_subset.zip`（2 个测试场景，`datasets/dl3dv_960p`）。
- **ACID**：只做零样本评测，仅需下载测试集 `re10k_test_only.zip` 并放到 `datasets/acid`。
- 目录约定：`datasets/{re10k,dl3dv}/{train,test}/*.torch` + `index.json`；推荐 `ln -s YOUR_DATASET_PATH datasets`，或通过 `dataset.roots=[YOUR_DATASET_PATH]/re10k` 覆盖。
- 相机约定：内参 K 归一化（第一行除以图像宽、第二行除以图像高）；外参为 OpenCV 约定的 camera-to-world（+X 右、+Y 下、+Z 指向屏幕内）。

## 5. 快速开始（零样本评测）

以下是 RealEstate10K base 模型的标准评测命令（对应论文 Table 1）：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=re10k \
dataset.test_chunk_interval=1 \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=2 \
model.encoder.lowest_feature_resolution=4 \
model.encoder.monodepth_vit_type=vitb \
checkpointing.pretrained_model=pretrained/depthsplat-gs-base-re10k-256x256-view2-ca7b6795.pth \
mode=test \
dataset.view_sampler=evaluation
```

- 需要权重 `pretrained/depthsplat-gs-base-re10k-256x256-view2-ca7b6795.pth`。
- 默认评测索引由 `config/dataset/view_sampler_dataset_specific_config/evaluation_re10k.yaml` 提供：`assets/evaluation_index_re10k.json`。
- 若仅想快速验证流程，设置 `dataset.test_chunk_interval=10`（评测 1/10 场景）或 `test.compute_scores=false` 跳过指标计算。

## 6. 训练

### 6.1 训练前准备

1. 下载 [3.4 节](#34-训练所需的初始化权重unimatch--depth-anything-v2) 的 UniMatch 与 Depth Anything V2 权重到 `pretrained/`。
2. 配置 Weights & Biases 账号：`config/main.yaml` 中 `wandb.entity: placeholder`，训练时必须通过命令行设置 `wandb.entity=YOUR_ACCOUNT`（或在配置中修改）。`wandb.project` 默认 `depthsplat`，`wandb.name` 由 `os.path.basename(output_dir)` 决定，`wandb.id` 用于断点续训时接续同一个 run。
   - 无 wandb 环境时可设置 `wandb.mode=disabled`（`src/main.py` 会退回 `LocalLogger`），或 `wandb.mode=offline`。
3. 准备数据集（见 [02-datasets.md](02-datasets.md)）。

### 6.2 RealEstate10K（256x256，2 视图，small / base / large）

脚本参考：[scripts/re10k_depthsplat_train.sh](../scripts/re10k_depthsplat_train.sh)。以下命令为 `uv run` 等价写法。

**Small 模型**（4x GPU ≥80GB，150K steps，每卡 batch size 8）：

```bash
uv run python -m src.main +experiment=re10k \
data_loader.train.batch_size=8 \
dataset.test_chunk_interval=10 \
trainer.max_steps=150000 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=4 \
checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vits.pth \
checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth \
output_dir=checkpoints/re10k-256x256-depthsplat-small
```

脚本中给出的等价换卡配置（保持 `GPU 数 × data_loader.train.batch_size × trainer.max_steps` 总量不变）：

```bash
# 4x 4090 (24GB), 300K steps, batch size 4
uv run python -m src.main +experiment=re10k \
data_loader.train.batch_size=4 \
dataset.test_chunk_interval=10 \
trainer.max_steps=300000 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=4 \
checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vits.pth \
checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth \
output_dir=checkpoints/re10k-256x256-depthsplat-small

# 单卡 A100 (80GB), 600K steps, batch size 8
uv run python -m src.main +experiment=re10k \
data_loader.train.batch_size=8 \
dataset.test_chunk_interval=10 \
trainer.max_steps=600000 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=4 \
checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vits.pth \
checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth \
output_dir=checkpoints/re10k-256x256-depthsplat-small
```

**Base 模型**（4x GPU ≥80GB，150K steps，batch size 8）：

```bash
uv run python -m src.main +experiment=re10k \
data_loader.train.batch_size=8 \
dataset.test_chunk_interval=10 \
trainer.max_steps=150000 \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=2 \
model.encoder.lowest_feature_resolution=4 \
model.encoder.monodepth_vit_type=vitb \
checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vitb.pth \
checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth \
output_dir=checkpoints/re10k-256x256-depthsplat-base
```

**Large 模型**（4x GPU ≥80GB，150K steps，batch size 8）：

```bash
uv run python -m src.main +experiment=re10k \
data_loader.train.batch_size=8 \
dataset.test_chunk_interval=10 \
trainer.max_steps=150000 \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=2 \
model.encoder.lowest_feature_resolution=4 \
model.encoder.monodepth_vit_type=vitl \
checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vitl.pth \
checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth \
output_dir=checkpoints/re10k-256x256-depthsplat-large
```

### 6.3 DL3DV base 模型（两阶段：re10k 预训练 → dl3dv 微调）

脚本参考：[scripts/dl3dv_depthsplat_train.sh](../scripts/dl3dv_depthsplat_train.sh)。

**第一阶段：RealEstate10K 2 视图，256x448**（8 节点 × 4 GPU ≥80GB，150K steps，每卡 batch size 8）：

```bash
uv run python -m src.main +experiment=re10k \
data_loader.train.batch_size=8 \
dataset.test_chunk_interval=10 \
dataset.image_shape=[256,448] \
trainer.max_steps=150000 \
trainer.num_nodes=8 \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=8 \
model.encoder.monodepth_vit_type=vitb \
checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vitb.pth \
checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth \
output_dir=checkpoints/re10k-256x448-depthsplat-base
```

**第二阶段：DL3DV 微调，随机 2–6 视图**（2 节点（共 8×GPU ≥80GB），100K steps，每卡 batch size 1）：

```bash
uv run python -m src.main +experiment=dl3dv \
data_loader.train.batch_size=1 \
dataset.roots=[datasets/dl3dv] \
dataset.view_sampler.num_target_views=8 \
dataset.view_sampler.num_context_views=6 \
dataset.min_views=2 \
dataset.max_views=6 \
trainer.max_steps=100000 \
trainer.num_nodes=2 \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=8 \
model.encoder.monodepth_vit_type=vitb \
checkpointing.pretrained_model=pretrained/depthsplat-gs-base-re10k-256x448-view2-76a0605a.pth \
wandb.project=depthsplat \
output_dir=checkpoints/dl3dv-256x448-depthsplat-base-randview2-6
```

> 注意：第二阶段脚本中的 `pretrained/depthsplat-gs-base-re10k-256x448-view2-76a0605a.pth` 是旧版权重文件名，当前 Model Zoo 发布的 256x448 re10k 模型为 `depthsplat-gs-base-re10k-256x448-view2-fea94f65.pth`。若从脚本第一阶段从头训练，请将 `checkpointing.pretrained_model` 改为自己产出的 checkpoint（例如 `checkpoints/re10k-256x448-depthsplat-base/checkpoints/<step>.ckpt`）；若使用官方 256x448 权重，请改为 `pretrained/depthsplat-gs-base-re10k-256x448-view2-fea94f65.pth`。

### 6.4 断点续训

训练中断后在同一 `output_dir` 下恢复：

```bash
uv run python -m src.main +experiment=re10k \
data_loader.train.batch_size=8 \
dataset.test_chunk_interval=10 \
trainer.max_steps=150000 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=4 \
checkpointing.resume=true \
wandb.id=WANDB_ID \
output_dir=checkpoints/re10k-256x256-depthsplat-small
```

- `checkpointing.resume=true`：从 `output_dir/checkpoints` 中 step 最大的 `.ckpt` 恢复（`src/misc/resume_ckpt.py` 按文件名解析 step）。
- `wandb.id=WANDB_ID`：接续到同一个 wandb run（`src/main.py` 会传 `resume="must"`）。
- checkpoint 每 `checkpointing.every_n_train_steps=5000` 保存，保留 `save_top_k=5` 个（按 `info/global_step` 监控）。

### 6.5 多卡/多节点与训练总量规则

- 默认训练使用 4 张 GH200（96GB），非强制。官方验证过 4x RTX 4090（24GB）或单卡 A100（80GB）可达到接近结果（PSNR 差异 ≤ 0.1 dB）。
- 关键约束：保持总训练样本数 `(GPU 数 × data_loader.train.batch_size × trainer.max_steps)` 不变（等价调整 batch size 与 max_steps）。
- 多卡由 Lightning DDP 自动启动（`devices=torch.cuda.device_count()`，>1 时 `strategy='ddp'`），多节点通过 `trainer.num_nodes=N` 指定。

## 7. 评测

评测统一使用 `mode=test` 与 `dataset.view_sampler=evaluation`。评测结果写入 `output_dir/metrics/`（见 [第 10 节](#10-输出产物与配置项参考)）。

> 说明：模型重新训练过，评测数值可能与论文略有差异。

### 7.1 RealEstate10K（论文 Table 1）

**Large 模型**：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=re10k \
dataset.test_chunk_interval=1 \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=2 \
model.encoder.lowest_feature_resolution=4 \
model.encoder.monodepth_vit_type=vitl \
checkpointing.pretrained_model=pretrained/depthsplat-gs-large-re10k-256x256-view2-e0f0f27a.pth \
mode=test \
dataset.view_sampler=evaluation
```

**Base 模型**：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=re10k \
dataset.test_chunk_interval=1 \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=2 \
model.encoder.lowest_feature_resolution=4 \
model.encoder.monodepth_vit_type=vitb \
checkpointing.pretrained_model=pretrained/depthsplat-gs-base-re10k-256x256-view2-ca7b6795.pth \
mode=test \
dataset.view_sampler=evaluation
```

**Small 模型**：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=re10k \
dataset.test_chunk_interval=1 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=4 \
checkpointing.pretrained_model=pretrained/depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth \
mode=test \
dataset.view_sampler=evaluation
```

默认 `dataset/view_sampler_dataset_specific_config/evaluation_re10k.yaml` 指定索引 `assets/evaluation_index_re10k.json`。

### 7.2 DL3DV（论文 Table 7）

DL3DV base 模型（`depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth`）在不同输入视图数下的评测。**必须通过 `dataset.view_sampler.index_path` 指定对应索引文件**：`config/.../evaluation_dl3dv.yaml` 中的默认路径 `assets/dl3dv_360_v5.json` 在当前仓库中不存在，仓库提供的是以下 `assets/dl3dv_start_0_distance_50_ctx_*_video_0_50.json` 系列。

**6 输入视图**：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=dl3dv \
mode=test \
dataset/view_sampler=evaluation \
dataset.view_sampler.num_context_views=6 \
dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_50_ctx_6v_video_0_50.json \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=8 \
model.encoder.monodepth_vit_type=vitb \
checkpointing.pretrained_model=pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth
```

**4 输入视图**：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=dl3dv \
mode=test \
dataset/view_sampler=evaluation \
dataset.view_sampler.num_context_views=4 \
dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_50_ctx_4v_video_0_50.json \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=8 \
model.encoder.monodepth_vit_type=vitb \
checkpointing.pretrained_model=pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth
```

**2 输入视图**：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=dl3dv \
mode=test \
dataset/view_sampler=evaluation \
dataset.view_sampler.num_context_views=2 \
dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_50_ctx_2v_video_0_50.json \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=8 \
model.encoder.monodepth_vit_type=vitb \
checkpointing.pretrained_model=pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth
```

### 7.3 零样本泛化（论文 Table 8）

**RealEstate10K → DL3DV**（large re10k 模型）：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=dl3dv \
mode=test \
dataset/view_sampler=evaluation \
dataset.view_sampler.num_context_views=2 \
dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_10_ctx_2v_tgt_4v.json \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=2 \
model.encoder.lowest_feature_resolution=4 \
model.encoder.monodepth_vit_type=vitl \
checkpointing.pretrained_model=pretrained/depthsplat-gs-large-re10k-256x256-view2-e0f0f27a.pth
```

**RealEstate10K → ACID**（large re10k 模型，数据集放到 `datasets/acid`）：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=re10k \
mode=test \
dataset.roots=[datasets/acid] \
dataset.view_sampler.index_path=assets/evaluation_index_acid.json \
dataset.view_sampler=evaluation \
dataset.view_sampler.num_context_views=2 \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=2 \
model.encoder.lowest_feature_resolution=4 \
model.encoder.monodepth_vit_type=vitl \
checkpointing.pretrained_model=pretrained/depthsplat-gs-large-re10k-256x256-view2-e0f0f27a.pth
```

### 7.4 评测常用覆盖项速查

| 覆盖项 | 作用 | 示例 |
| --- | --- | --- |
| `dataset.test_chunk_interval` | 测试集按 chunk 间隔抽样（10 = 评测 1/10） | `dataset.test_chunk_interval=10` |
| `dataset.view_sampler=evaluation` | 使用固定评测索引而非随机采样 | 必须与 `mode=test` 同用 |
| `dataset.view_sampler.num_context_views` | 评测输入视图数 | `6` |
| `dataset.view_sampler.index_path` | 评测索引 JSON 路径 | `assets/re10k_ctx_6v_video.json` |
| `dataset.roots` | 数据集目录 | `[datasets/re10k_720p]` |
| `dataset.image_shape` / `dataset.ori_image_shape` | 推理分辨率 / 原始分辨率（DL3DV 用于形状校验） | `[512,960]` / `[540,960]` |
| `model.encoder.num_scales` / `upsample_factor` / `lowest_feature_resolution` | 多视图匹配分辨率结构，需与权重匹配 | `2 / 2 / 4`（base/large re10k）、`4`（small re10k） |
| `model.encoder.monodepth_vit_type` | 单目骨干规模 `vits` / `vitb` / `vitl` | `vitb` |
| `model.encoder.gaussian_adapter.gaussian_scale_max` | 高斯尺度上限（高分辨率渲染常用 0.1） | `0.1` |
| `checkpointing.pretrained_model` | 加载完整 Gaussian Splatting 模型权重 | `pretrained/...pth` |
| `test.compute_scores` | 是否计算 PSNR/SSIM/LPIPS 并写 `scores_*.json` | `false`（仅渲染/导出时） |
| `test.eval_time_skip_steps` | 统计编码/解码耗时跳过的预热步数 | `5`（re10k 默认） |
| `test.render_chunk_size` | 分块渲染目标视图，降低显存峰值 | `10` |
| `output_dir` | 输出根目录 | `outputs/depthsplat-re10k` |

## 8. 视频渲染

DepthSplat 可在单张 A100 上从 12 个 512x960 输入视图出发，0.6 秒完成前馈重建。渲染视频需要系统安装 `ffmpeg`（`src/misc/image_io.py` 通过 `skvideo.io.FFmpegWriter` 写 mp4；`src/evaluation/metric_computer.py` 也直接调用 `ffmpeg` 命令）。渲染时建议关闭指标计算：`test.compute_scores=false`。

### 8.1 RealEstate10K：6 视图，512x960

需要先准备 `datasets/re10k_720p`（可用 [02-datasets.md](02-datasets.md) 中的 `re10k_720p_test_subset.zip` 子集）。

```bash
# render video on re10k (need to have ffmpeg installed)
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=dl3dv \
dataset.test_chunk_interval=1 \
dataset.roots=[datasets/re10k_720p] \
dataset.image_shape=[512,960] \
dataset.ori_image_shape=[720,1280] \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=8 \
model.encoder.monodepth_vit_type=vitb \
model.encoder.gaussian_adapter.gaussian_scale_max=0.1 \
checkpointing.pretrained_model=pretrained/depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth \
mode=test \
dataset/view_sampler=evaluation \
dataset.view_sampler.num_context_views=6 \
dataset.view_sampler.index_path=assets/re10k_ctx_6v_video.json \
test.save_video=true \
test.compute_scores=false \
test.render_chunk_size=10 \
output_dir=outputs/depthsplat-re10k-512x960
```

### 8.2 RealEstate10K：2 视图，256x256

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=re10k \
dataset.test_chunk_interval=100 \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=2 \
model.encoder.lowest_feature_resolution=4 \
model.encoder.monodepth_vit_type=vitl \
checkpointing.pretrained_model=pretrained/depthsplat-gs-large-re10k-256x256-view2-e0f0f27a.pth \
mode=test \
dataset/view_sampler=evaluation \
dataset.view_sampler.index_path=assets/evaluation_index_re10k_video.json \
test.save_video=true \
test.compute_scores=false \
output_dir=outputs/depthsplat-re10k
```

### 8.3 DL3DV：12 视图，512x960

准备 `datasets/dl3dv_960p`（可用 `dl3dv_960p_test_subset.zip` 子集）。提示：设置 `test.stablize_camera=true` 可平滑相机轨迹（高斯核大小由 `test.stab_camera_kernel` 控制，默认 50，见 `src/misc/stablize_camera.py`）。

```bash
# render video on dl3dv (need to have ffmpeg installed)
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=dl3dv \
dataset.test_chunk_interval=1 \
dataset.roots=[datasets/dl3dv_960p] \
dataset.image_shape=[512,960] \
dataset.ori_image_shape=[540,960] \
model.encoder.upsample_factor=8 \
model.encoder.lowest_feature_resolution=8 \
model.encoder.gaussian_adapter.gaussian_scale_max=0.1 \
checkpointing.pretrained_model=pretrained/depthsplat-gs-small-re10kdl3dv-448x768-randview4-10-c08188db.pth \
mode=test \
dataset/view_sampler=evaluation \
dataset.view_sampler.num_context_views=12 \
dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_100_ctx_12v_video.json \
test.save_video=true \
test.stablize_camera=true \
test.compute_scores=false \
test.render_chunk_size=10 \
output_dir=outputs/depthsplat-dl3dv-512x960
```

视频输出路径：`<output_dir>/videos/<scene>_frame_<context_frame_indices>.mp4`。

## 9. 深度预测

深度模型在 Gaussian Splatting 预训练模型的基础上用 GT 深度（ScanNet、TartanAir、VKITTI2）微调，支持随机 2–8 个输入视图，预测深度尺度与相机位姿平移尺度对齐。完整脚本见 [scripts/inference_depth.sh](../scripts/inference_depth.sh)。关键覆盖项：

- `train.forward_depth_only=true`：只走编码器的深度分支并返回深度（跳过高斯解码与渲染）；
- `checkpointing.pretrained_depth=pretrained/depthsplat-depth-base-352x640-randview2-8-65a892c5.pth`：加载深度模型权重（只加载 `depth_predictor`，`strict=True`）；
- `test.save_depth=true`、`test.save_depth_concat_img=true`：保存深度可视化与拼接图；`test.save_depth_npy=true` 可额外保存原始 `.npy`；
- `test.compute_scores=false`：深度模式没有对应 RGB 指标，关闭指标计算。

### 9.1 Base 模型：RealEstate10K 2 视图，352x640

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=re10k \
dataset.test_chunk_interval=10 \
mode=test \
dataset/view_sampler=evaluation \
dataset.image_shape=[352,640] \
test.compute_scores=false \
dataset.view_sampler.num_context_views=2 \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=8 \
model.encoder.monodepth_vit_type=vitb \
train.forward_depth_only=true \
checkpointing.pretrained_depth=pretrained/depthsplat-depth-base-352x640-randview2-8-65a892c5.pth \
test.save_depth=true \
test.save_depth_concat_img=true \
output_dir=outputs/depthsplat-depth-base-re10k
```

### 9.2 Base 模型：RealEstate10K 6 视图，352x640

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=dl3dv \
dataset.test_chunk_interval=10 \
mode=test \
dataset.roots=[datasets/re10k] \
dataset/view_sampler=evaluation \
dataset.view_sampler.num_context_views=6 \
dataset.view_sampler.index_path=assets/re10k_ctx_6v_video.json \
dataset.image_shape=[352,640] \
dataset.ori_image_shape=[360,640] \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=8 \
model.encoder.monodepth_vit_type=vitb \
train.forward_depth_only=true \
checkpointing.pretrained_depth=pretrained/depthsplat-depth-base-352x640-randview2-8-65a892c5.pth \
test.compute_scores=false \
test.save_depth=true \
test.save_depth_concat_img=true \
output_dir=outputs/depthsplat-depth-base-re10k-view6
```

### 9.3 Base 模型：DL3DV 12 视图，512x960

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m src.main +experiment=dl3dv \
dataset.test_chunk_interval=1 \
mode=test \
dataset.roots=[datasets/dl3dv_960p] \
dataset.view_sampler=evaluation \
dataset.image_shape=[512,960] \
dataset.ori_image_shape=[540,960] \
dataset.view_sampler.num_context_views=12 \
dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_100_ctx_12v_video.json \
model.encoder.num_scales=2 \
model.encoder.upsample_factor=4 \
model.encoder.lowest_feature_resolution=8 \
model.encoder.monodepth_vit_type=vitb \
train.forward_depth_only=true \
checkpointing.pretrained_depth=pretrained/depthsplat-depth-base-352x640-randview2-8-65a892c5.pth \
test.compute_scores=false \
test.save_depth=true \
test.save_depth_concat_img=true \
output_dir=outputs/depthsplat-depth-base-dl3dv-view12
```

Small 深度模型为 `pretrained/depthsplat-depth-small-352x640-randview2-8-e807bd82.pth`（36M 参数，见 [03-model-zoo.md](03-model-zoo.md)）。其规模小于 base（111M），按仓库中 small 模型的默认结构，将 `model.encoder.monodepth_vit_type` 设为 `vits`（`num_scales=2`、`upsample_factor=4`、`lowest_feature_resolution=8`）；若加载时报 `depth_predictor` 权重形状不匹配，请对照权重文件的实际配置调整 `monodepth_vit_type`。

## 10. 输出产物与配置项参考

### 10.1 输出目录结构

所有输出以 `output_dir=...` 为根（`train` 模式下还会在其下写 `checkpoints/`）。`mode=test` 的主要产物：

```
<output_dir>/
├── checkpoints/                          # 训练：ModelCheckpoint 保存的 .ckpt（每 5000 步，保留 5 个）
├── images/
│   └── <scene>/
│       ├── color/
│       │   ├── <idx:06d>.png             # 渲染结果（test.save_image=true）
│       │   ├── <idx:06d>_gt.png          # GT 图像（test.save_gt_image=true）
│       │   └── input_<idx:06d>.png       # 输入视图（test.save_input_images=true）
│       └── depth/
│           ├── <idx:06d>.png             # 深度可视化（test.save_depth=true）
│           ├── <idx:06d>.npy             # 原始深度（test.save_depth_npy=true）
│           └── img_depth_<scene>.png     # 输入图 + 深度拼接（test.save_depth_concat_img=true）
├── gaussians/
│   └── <scene>.ply                       # 重建高斯（test.save_gaussian=true，可用 SuperSplat 等查看）
├── videos/
│   └── <scene>_frame_<indices>.mp4       # 渲染视频（test.save_video=true）
└── metrics/                              # test.output_path 被重定向到此目录
    ├── scores_psnr_all.json              # 每个场景的 PSNR（test.compute_scores=true）
    ├── scores_ssim_all.json
    ├── scores_lpips_all.json
    ├── scores_all_avg.json               # 平均值 + 编码/解码耗时统计
    ├── benchmark.json                    # 计时统计
    └── peak_memory.json                  # 峰值显存
```

- `<idx>` 是数据集中的原始帧索引（来自 `batch["target"]["index"]` / `batch["context"]["index"]`）。
- `test.compute_scores=false` 时不会写 `scores_*.json`，但仍会写 `benchmark.json` 与 `peak_memory.json`。
- `forward_depth_only=true` 时只输出深度相关文件并提前返回，不保存 RGB 图、视频或高斯。

### 10.2 `test.*` 配置项

| 配置项 | 默认值（`config/main.yaml`） | 说明 |
| --- | --- | --- |
| `test.output_path` | `outputs/test` | 指标输出目录；代码中运行时固定重定向为 `<output_dir>/metrics` |
| `test.compute_scores` | `true` | 计算并保存 PSNR/SSIM/LPIPS 与平均耗时 |
| `test.eval_time_skip_steps` | `0`（re10k 实验为 `5`） | 计时统计跳过的预热 batch 数 |
| `test.save_image` | `false` | 保存渲染 RGB |
| `test.save_gt_image` | `false` | 保存 GT RGB（需同时开启 `save_image`） |
| `test.save_input_images` | `false` | 保存输入视图 |
| `test.save_depth` | `false` | 保存深度可视化 PNG |
| `test.save_depth_concat_img` | `false` | 保存输入图与深度拼接图 |
| `test.save_depth_npy` | `false` | 保存深度 `.npy` |
| `test.save_gaussian` | `false` | 保存 `<scene>.ply` 高斯 |
| `test.save_video` | `false` | 保存渲染视频 mp4 |
| `test.render_chunk_size` | `null` | 目标视图分块渲染大小，控制显存 |
| `test.stablize_camera` | `false` | 平滑相机轨迹后渲染 |
| `test.stab_camera_kernel` | `50` | 平滑高斯核大小 |

### 10.3 其他关键配置项

**顶层（`config/main.yaml`）**

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `mode` | `train` | `train` 或 `test` |
| `output_dir` | `outputs/tmp` | 输出根目录 |
| `wandb.project` / `entity` / `name` / `mode` / `id` | `depthsplat` / `placeholder` / `placeholder` / `online` / `null` | 训练日志；`name` 实际使用 `output_dir` 的 basename，`entity` 训练时需改为自己的账号，`id` 用于续训；`mode=disabled` 关闭 wandb |
| `seed` | `111123` | 随机种子（按 rank 偏移） |
| `use_plugins` | `false` | 是否使用 `LightningEnvironment` 插件 |
| `dataset.test_chunk_interval` | `1`（re10k/dl3dv 数据集配置） | 测试集 chunk 抽样间隔 |
| `dataset.roots` | `[datasets/re10k]` / `[datasets/dl3dv]` | 数据集根目录列表 |
| `dataset.image_shape` | re10k `[180,320]`、dl3dv `[270,480]`（实验覆盖为 256x256 / 256x448 等） | 输入裁剪/缩放后分辨率 |
| `dataset.ori_image_shape` | dl3dv `[270,480]` | 原始分辨率，用于形状校验与渲染覆盖 |
| `dataset.near` / `far` | 实验配置：re10k `0.5/100`，dl3dv `0.5/200` | 深度范围（采样并转换为 inverse depth 候选） |
| `dataset.min_views` / `max_views` | dl3dv 实验 `0/0`，微调脚本覆盖为 `2/6` | 随机输入视图数量范围 |
| `dataset.view_sampler.*` | 见 `config/dataset/view_sampler/` | 视图采样器参数（`evaluation` 用 `index_path` + `num_context_views`） |
| `data_loader.train.batch_size` | `4`（re10k 实验 `14`，dl3dv 实验 `1`） | 每卡训练 batch |
| `data_loader.train.num_workers` | `10` | DataLoader 工作进程数 |
| `trainer.max_steps` | `-1`（实验 `300_001`，训练脚本覆盖为 150000/100000） | 训练步数 |
| `trainer.num_nodes` | 实验 `1`（DL3DV 第一阶段脚本 `8`） | 节点数 |
| `trainer.val_check_interval` | `0.5` | 验证间隔 |
| `trainer.gradient_clip_val` | `0.5` | 梯度裁剪 |
| `trainer.num_sanity_val_steps` | `2` | 训练前 sanity 验证步数 |
| `checkpointing.load` | `null` | Lightning checkpoint 路径（支持 `wandb://run_id[:version]`，自动下载） |
| `checkpointing.resume` | `false` | 从 `output_dir/checkpoints` 最新 checkpoint 恢复 |
| `checkpointing.pretrained_model` | `null` | 加载完整模型权重 |
| `checkpointing.pretrained_monodepth` | `null` | 训练时加载单目深度初始化权重（Depth Anything V2） |
| `checkpointing.pretrained_mvdepth` | `null` | 训练时加载多视图深度初始化权重（UniMatch） |
| `checkpointing.pretrained_depth` | `null` | 只加载 `depth_predictor`（深度模型权重） |
| `checkpointing.every_n_train_steps` / `save_top_k` | `5000` / `5` | checkpoint 保存频率与保留数 |
| `checkpointing.no_strict_load` | `false` | 非严格加载完整模型 |
| `optimizer.lr` / `lr_monodepth` / `warm_up_steps` / `weight_decay` | `2e-4` / `2e-6` / `2000` / `0.01` | 优化器配置 |
| `loss.lpips.weight` / `apply_after_step` | `0.05` / 实验 dl3dv `0`（基础 `150_000`），mse `1.0` | 损失权重 |
| `train.forward_depth_only` | `false` | 仅深度预测模式 |
| `train.intermediate_loss_weight` | `0.9` | 中间层深度监督权重 |
| `train.train_ignore_large_loss` | `0.` | 忽略大误差像素阈值 |
| `train.eval_model_every_n_val` | `2` | 每 N 次验证做一次完整定量评测 |
| `train.eval_save_model` | `true` | 验证时保存模型 |
| `train.no_viz_video` / `viz_depth` / `extended_visualization` | `false` / `false` / `false` | 训练可视化开关 |

**Encoder 关键项（`config/model/encoder/depthsplat.yaml` 及实验覆盖）**

| 配置项 | 基础值 | 说明 |
| --- | --- | --- |
| `model.encoder.name` | `depthsplat` | 编码器类型 |
| `model.encoder.monodepth_vit_type` | `vits` | 单目骨干 `vits` / `vitb` / `vitl` |
| `model.encoder.num_scales` | `1` | 多尺度特征层数（base/large 模型覆盖为 2） |
| `model.encoder.upsample_factor` | `4` | 特征上采样倍率 |
| `model.encoder.lowest_feature_resolution` | `4` | 最低特征分辨率 |
| `model.encoder.num_depth_candidates` | `128` | cost volume 深度候选数 |
| `model.encoder.d_feature` | `128` | 特征维度 |
| `model.encoder.gaussian_adapter.sh_degree` | `2` | 球谐阶数 |
| `model.encoder.gaussian_adapter.gaussian_scale_min/max` | `1e-10` / `3.0` | 高斯尺度范围（高分辨率渲染常覆盖为 0.1） |
| `model.encoder.local_mv_match` | `2` | 视图 >3 时局部多视图匹配邻居数 |
| `model.encoder.return_depth` / `supervise_intermediate_depth` | `true` / `true` | 是否返回中间深度并监督 |
| `model.encoder.train_depth_only` | `false` | 只训练/推理深度分支（训练配置项，不同于 `train.forward_depth_only`） |

## 11. GPU 显存与训练配置参考

| 场景 | 配置 | 说明 |
| --- | --- | --- |
| 默认训练 | 4× GH200（96GB） | 官方默认训练配置（RealEstate10K 实验 batch size 14，DL3DV 实验 1） |
| 已验证替代方案 | 4× RTX 4090（24GB）或 1× A100（80GB） | 官方验证结果接近，PSNR 差异 ≤ 0.1 dB；需保持 `GPU 数 × data_loader.train.batch_size × trainer.max_steps` 总量一致 |
| RealEstate10K small 训练 | 4× GPU ≥80GB，batch 8，150K steps | 或 4× 4090 batch 4 / 300K steps；单 A100 batch 8 / 600K steps |
| RealEstate10K base/large 训练 | 4× GPU ≥80GB，batch 8，150K steps | base 使用 vitb、large 使用 vitl |
| DL3DV base 训练 | 阶段一：8 节点 × 4 GPU ≥80GB，batch 8，150K steps；阶段二：8× GPU ≥80GB，batch 1，100K steps | 见 `scripts/dl3dv_depthsplat_train.sh` |
| 视频渲染 | 1× A100，12 视图，512×960，0.6 秒 | 推荐 `test.render_chunk_size=10` 控制显存 |
| 评测/渲染降显存 | `test.render_chunk_size`、`dataset.test_chunk_interval` | 分块渲染目标视图、只评测部分场景 |

## 12. 常见问题排查

### 12.1 CUDA out of memory（OOM）

- 渲染/评测：设置 `test.render_chunk_size=10`（或更小）分块渲染目标视图；降低输入视图数 `dataset.view_sampler.num_context_views`；用 `dataset.test_chunk_interval=10` 减少评测场景。
- 训练：降低 `data_loader.train.batch_size`（同时按比例增大 `trainer.max_steps` 以保持总样本量不变）；DL3DV 微调可减小 `dataset.view_sampler.num_context_views` / `num_target_views`。
- 训练同时做验证和可视化：可设置 `train.no_viz_video=true`，或用 `train.eval_model_every_n_val` 控制评测频率。
- 确认 `CUDA_VISIBLE_DEVICES` 只暴露需要的 GPU；多卡模式下 `src/main.py` 会自动使用全部可见 GPU。

### 12.2 缺少 ffmpeg / 视频保存失败

- 现象：`test.save_video=true` 报 FFmpeg 相关错误，或 `skvideo.io.FFmpegWriter` 初始化失败。
- 原因：`src/misc/image_io.py` 的 `save_video` 依赖系统的 `ffmpeg` 可执行文件；`src/evaluation/metric_computer.py` 也调用 `ffmpeg -y -framerate 30 ...`。
- 解决：安装 ffmpeg（如 `brew install ffmpeg` 或 `apt-get install ffmpeg`），确保 `ffmpeg -version` 可用；或先设置 `test.save_video=false` 只导出图片。

### 12.3 缺少 CUDA 依赖（xformers / diff_gaussian_rasterization / CUDA 不可用）

- 现象：`ModuleNotFoundError: No module named 'diff_gaussian_rasterization'`；`AssertionError`（来自 `cross_attention.py` 的 `assert XFORMERS_AVAILABLE`）；`torch.cuda.is_available()` 为 `False` 或 Trainer 报无 GPU。
- 原因：`diff-gaussian-rasterization-modified` 与 `xformers` 属于 CUDA-only 依赖，不在基础 `uv sync` 中；`src/main.py` 固定使用 `accelerator="gpu"`。
- 解决：按 [2.3 节](#23-cuda-机器安装-cu124-wheel-与-cuda-extras) 安装 cu124 torch/torchvision、`uv sync --extra cuda` 和自定义光栅化器；确认驱动与 CUDA 12.4 兼容。macOS/CPU 机器无法进行训练与渲染。

### 12.4 训练日志 / wandb 相关问题

- 训练报 wandb 认证错误或 entity 不存在：`config/main.yaml` 默认 `wandb.entity: placeholder`，需设置 `wandb.entity=YOUR_ACCOUNT` 并先 `uv run wandb login`。临时离线运行可加 `wandb.mode=offline` 或 `wandb.mode=disabled`（`disabled` 时使用 `LocalLogger`，不写 wandb）。
- 续训产生新 run：加 `wandb.id=WANDB_ID` 并配合 `checkpointing.resume=true`；`src/main.py` 会以 `resume="must"` 接续原 run，若 id 不存在会报错。
- `checkpointing.load=wandb://<run_id>[:<version>]` 会通过 `src/misc/wandb_tools.py` 从 wandb 下载 checkpoint 到 `checkpoints/<run_id>/`。

### 12.5 OMP / 线程数与 DataLoader 报错

- 多卡 + 多 worker（`data_loader.train.num_workers=10`）时若出现线程创建失败、CPU 过度订阅或卡顿，可设置环境变量限制 OpenMP 线程数（如 `OMP_NUM_THREADS=4`），并适当降低 `data_loader.train.num_workers`。
- 如果 DataLoader 报共享内存不足（`/dev/shm`），同样降低 `num_workers` 或设置 `data_loader.train.persistent_workers=false`。
- 注意：`src/main.py` 通过 `install_import_hook` 启用了 `beartype` 运行时类型检查，类型/形状不匹配的输入会在数据加载或前向时直接报错；遇到形状错误时优先检查 `dataset.image_shape` / `dataset.ori_image_shape` 是否与数据及索引匹配。

### 12.6 找不到评测索引文件

- DL3DV 评测必须显式设置 `dataset.view_sampler.index_path`（如 `assets/dl3dv_start_0_distance_50_ctx_6v_video_0_50.json`），否则默认配置指向的 `assets/dl3dv_360_v5.json` 在上游并未随仓库提供。
- 训练期间每隔 `train.eval_model_every_n_val` 次验证会做一次完整评测：`src/main.py` 对 re10k 使用 `assets/evaluation_index_re10k.json`，对 dl3dv 仅当 `dataset.view_sampler.num_context_views == 6` 时使用 `assets/dl3dv_start_0_distance_50_ctx_6v_tgt_8v.json`；其他视图数会抛出 `unsupported number of views for dl3dv`（注意该文件同样不在上游 `assets/` 中，需自备）。

### 12.7 数据集加载时大量 “Skipped bad example”

- re10k：期望图像形状 `(3,360,640)`（`highres=false`）或 `(3,720,1280)`（`highres=true`，检查 `dataset.highres=true` 与数据是否匹配）。
- dl3dv：期望形状由 `dataset.ori_image_shape` 决定（480p 为 `[270,480]`，960p 为 `[540,960]`）；`dataset.image_shape` 是缩放裁剪后的目标分辨率。
- 使用子集/720p/960p 测试时，请按第 7、8 节同时覆盖 `dataset.roots`、`dataset.image_shape`、`dataset.ori_image_shape`。
- 转换 DL3DV 960P 时需将 `--img_subdir` 从 `images_8` 改为 `images_4`。

## 13. FAQ

**Q1：没有 GPU 能做什么？**
可以 `uv sync`、运行 `ruff`/`ty` 检查、数据转换与索引生成脚本（`src/scripts/*.py` 只依赖 CPU torch）；无法运行训练、评测、渲染与深度预测（依赖 CUDA 光栅化器和 GPU Trainer）。

**Q2：为什么 `scripts/*.sh` 里是 `python -m src.main`，而文档写 `uv run python -m src.main`？**
两者等价。`uv run` 会自动使用 `.venv` 中的解释器；也可以先 `source .venv/bin/activate` 再按脚本原样执行（或直接 `bash scripts/re10k_depthsplat_train.sh`）。

**Q3：评测数字和论文不一致？**
模型已重新训练（简化了架构，见 README Updates），数值可能与论文略有差异；此外 `dataset.test_chunk_interval` 不为 1 时只评测部分场景，会影响平均值；`test.eval_time_skip_steps` 只影响耗时统计。

**Q4：如何只评测部分场景做快速验证？**
`dataset.test_chunk_interval=10`（测 1/10）或更大；或 `test.compute_scores=false` 跳过指标计算，只导出图像/视频/点云。

**Q5：如何导出可交互查看的 Gaussian？**
设置 `test.save_gaussian=true`，输出到 `<output_dir>/gaussians/<scene>.ply`，可用 [SuperSplat](https://superspl.at/editor)、[Antimatter15](https://antimatter15.com/splat/) 等在线查看器打开。

**Q6：训练时如何换卡/换显卡数量？**
只需保证 `(GPU 数 × data_loader.train.batch_size × trainer.max_steps)` 总量不变，并保持模型结构参数（`num_scales`、`upsample_factor`、`lowest_feature_resolution`、`monodepth_vit_type`）与目标模型一致。参考 6.2 节三种 small 模型配置。

**Q7：训练崩溃后如何恢复？**
在同一 `output_dir` 上添加 `checkpointing.resume=true`；需要接续 wandb 时同时加 `wandb.id=WANDB_ID`。详见 6.4 节。

**Q8：深度预测为什么没有 RGB 指标？**
`train.forward_depth_only=true` 时只返回深度，不进行高斯解码和 RGB 渲染，因此评测命令都带 `test.compute_scores=false`。输出为深度可视化 PNG 与拼接图；需要原始数值时加 `test.save_depth_npy=true`。

**Q9：模型文件名的后缀是什么？**
是文件 sha256 的前 8 位十六进制，用于完整性校验：`sha256sum pretrained/<filename>.pth` 的输出应以该后缀开头（完整散列值见 Hugging Face 模型页）。

**Q10：自定义相机/数据集需要遵守什么约定？**
内参 K 归一化（第一行除以图像宽、第二行除以图像高），外参为 OpenCV 约定 camera-to-world（+X 右、+Y 下、+Z 指向屏幕内）。转换脚本参考 [src/scripts](../src/scripts) 与 [02-datasets.md](02-datasets.md)。

## 14. 相关文档

- [02-datasets.md](02-datasets.md)：RealEstate10K、DL3DV、ACID 数据集下载与转换。
- [03-model-zoo.md](03-model-zoo.md)：全部预训练模型链接、训练数据与参数规模。
- [html/index.html](html/index.html)：架构设计与算法原理（单文件 HTML，含符号公式推导与源码对照；需联网加载 MathJax）。
- [scripts/re10k_depthsplat_train.sh](../scripts/re10k_depthsplat_train.sh)、[scripts/dl3dv_depthsplat_train.sh](../scripts/dl3dv_depthsplat_train.sh)：训练脚本原文。
- [scripts/inference_depth.sh](../scripts/inference_depth.sh)：深度预测脚本原文。
- [config/](../config)：Hydra 配置文件（`main.yaml`、`experiment/`、`dataset/`、`model/`、`loss/`）。
- [assets/](../assets)：评测与视频渲染索引 JSON。
