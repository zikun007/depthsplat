# DepthSplat 系统架构设计

本文档描述 DepthSplat（CVPR 2025）代码库分层架构、关键约定、数据流与模块地图，作为开发与维护的基线。

## 1. 分层架构

```
入口 / 配置层
  src/main.py                 Hydra 入口，train/test 模式分发，权重加载，Trainer 构建
  src/config.py               RootCfg 等 typed dataclass 配置，dacite 反序列化
  src/global_cfg.py           全局 DictConfig 访问（get_cfg/set_cfg/get_seed）
  config/                     Hydra YAML（main.yaml + experiment/dataset/model/loss）
        │
        ▼
数据层
  src/dataset/                数据集工厂 + DataModule + 两种 IterableDataset
  src/dataset/view_sampler/   训练/评测视图采样器（bounded / boundedv2 / evaluation / all / arbitrary）
  src/dataset/shims/          裁剪、缩放、增强、patch 对齐、深度边界等数据变换
        │
        ▼
模型层
  src/model/encoder/          编码器：单目深度分支 + cost volume + 多视图 Transformer + 深度 U-Net + GaussianAdapter
    unimatch/                 MultiViewUniMatch 主干（ViT/DINOv2、CNN、匹配、UNet、DPT 头）
    common/                   GaussianAdapter、Gaussians 数据结构、采样器
    visualization/            编码器可视化
  src/model/decoder/          CUDA 高斯光栅化解码器（splatting_cuda）
  src/model/model_wrapper.py  LightningModule：前向、损失、优化、验证、测试、可视化、指标汇总
  src/model/types.py          Gaussians 等模型通用类型
  src/model/ply_export.py     高斯导出 .ply
        │
        ▼
损失 / 评测 / 可视化层
  src/loss/                   Loss 基类 + MSE + LPIPS
  src/evaluation/             指标计算（PSNR/SSIM/LPIPS）、评测索引生成、多方法对比
  src/visualization/          深度可视化、相机轨迹、图像拼接/标注/布局
  src/geometry/               投影、极线、FOV 等几何工具
  src/misc/                   IO、基准计时、图像保存/视频写、相机稳定、断点续训、wandb 工具、SH 旋转
        │
        ▼
脚本 / 运维层
  scripts/*.sh                训练与推理命令模板
  src/scripts/                数据集转换与索引生成（CPU 即可运行）
  assets/                     评测与视频渲染索引 JSON
```

## 2. 关键约定

### 2.1 相机约定
- 内参 K 归一化：第一行除以图像宽度 `W`，第二行除以图像高度 `H`（即 `fx/W, cx/W, fy/H, cy/H`）。`config/dataset/view_sampler_dataset_specific_config` 与 `src/model/encoder/unimatch/mv_unimatch.py` 中转换回像素坐标时显式乘以 `ori_w/ori_h`。
- 外参为 OpenCV 约定 camera-to-world（c2w）：`+X` 右、`+Y` 下、`+Z` 指向屏幕内，4×4 齐次矩阵。
- 深度范围通过 `dataset.near` / `dataset.far` 转为逆深度候选区间：编码器调用 `depth_predictor` 时传 `min_depth=1/far`、`max_depth=1/near`。
- 数据集原始位姿经 `convert_poses` 转为归一化 K 与 c2w；图像经 `apply_crop_shim` 缩放裁剪后同步修正内参（`fx *= w_in/w_out`、`fy *= h_in/h_out`）。

### 2.2 配置约定
- 所有配置项在 `src/config.py`（`RootCfg`）及各级模块 dataclass 中声明类型，`load_typed_root_config` 用 `dacite.from_dict` 转换；新增配置项必须同步 dataclass 字段与 YAML。
- Hydra 组合：`config/main.yaml` 通过 `defaults` 绑定 `dataset: re10k`、`model/encoder: depthsplat`、`model/decoder: splatting_cuda`、`loss: [mse]`；实验文件 `config/experiment/{re10k,dl3dv}.yaml` 用 `override /dataset` 与 `_global_` 覆盖。
- 命令行覆盖使用 Hydra 语法 `a.b.c=value`；列表用 `[a,b]`（例如 `dataset.roots=[datasets/re10k_720p]`、`dataset.image_shape=[512,960]`）。
- `config/main.yaml` 含 `wandb`、`mode`、`dataset.overfit_to_scene`、`data_loader.{train,test,val}`、`optimizer`、`checkpointing`、`train`（TrainCfg）、`test`（TestCfg）、`seed`、`trainer`、`output_dir`、`use_plugins`。

### 2.3 类型标注与运行时检查
- 张量形状使用 jaxtyping 标注，如 `Float[Tensor, "batch view 4 4"]`、`Float[Tensor, "b v c h w"]`。
- `src/main.py` 通过 `install_import_hook(("src",), ("beartype", "beartype"))` 在导入 `src` 时启用 beartype 运行时类型检查；数据形状或配置类型不匹配会在运行时快速失败。

### 2.4 权重加载
`src/main.py` 按模式加载权重（通过 `src/misc/wandb_tools.update_checkpoint_path` 支持 `wandb://` 路径）：
- `train`：依次加载 `pretrained_monodepth`（Depth Anything V2，按是否含 `state_dict` 兼容）、`pretrained_mvdepth`（UniMatch，`strict=False`）、`pretrained_model`（完整模型，`no_strict_load` 控制）、`pretrained_depth`（`depth_predictor`，`strict=True`）。
- `test`：加载 `pretrained_model`（完整模型）或 `pretrained_depth`（`depth_predictor`）。
- `checkpointing.resume=true` 时由 `src/misc/resume_ckpt.py` 从 `output_dir/checkpoints` 找到 step 最大的 `.ckpt` 作为 `ckpt_path`。

## 3. 数据流

### 3.1 训练流
```
DataModule
  → DatasetRE10k / DatasetDL3DV（IterableDataset，chunk 级加载）
    → ViewSampler（随机采样 context / target 视图）
    → apply_augmentation_shim（训练时）
    → apply_crop_shim（缩放 + 中心裁剪到 dataset.image_shape，同步采样内参）
  → DataLoader（batch_size, num_workers）
  → ModelWrapper.data_shim → encoder.get_data_shim()（apply_patch_shim 到 shim_patch_size 的倍数）
  → EncoderDepthSplat.forward(context, global_step, deterministic, visualization_dump)
      1) MultiViewUniMatch：CNN 特征 + DINOv2 单目中间特征 + 多视图 Transformer + 代价体积/匹配概率 + 深度 U-Net → depth_preds（多尺度）与 match_probs
      2) 若 train_depth_only：只返回 depth
      3) DPTHead(feature_upsampler) 融合单目/CNN/多视图特征
      4) gaussian_regressor（img + depth + match_prob + features）
      5) gaussian_head 输出 opacity、offset_xy、scale、rotation、SH
      6) GaussianAdapter 将 (ray + depth + 高斯参数) 转为 3D 高斯（means/covariances/harmonics/opacities）
      7) 返回 {"gaussians": Gaussians, "depths": depths}（return_depth=true 时；中间深度可堆叠到 batch 维做辅助监督）
  → DecoderSplattingCUDA.forward：render_cuda 输出目标视图渲染（可选深度渲染）
  → Loss（MSE + LPIPS，按 global_step 启用 LPIPS，中间深度监督权重 intermediate_loss_weight）
  → 反向传播 / Lightning Trainer（DDP 多卡）
```

### 3.2 评测/测试流
```
DataModule.test_dataloader
  → 数据集按 test_chunk_interval 抽样 chunks
  → ViewSamplerEvaluation 读取 index JSON（context/target 帧索引固定）
  → ModelWrapper.test_step：
      - save_input_images → <output_dir>/images/<scene>/color/input_*.png
      - encoder（save_depth/save_gaussian 时传 visualization_dump 收集 depth/scales/rotations）
      - save_gaussian → <output_dir>/gaussians/<scene>.ply（ply_export.save_gaussian_ply，内部 trim 边缘 8 像素）
      - 非 forward_depth_only：
          - 可选 stablize_camera（src/misc/stablize_camera.py 高斯滤波平滑相机轨迹）
          - 可选 render_chunk_size 分块渲染
          - decoder → 渲染 RGB [B,V,3,H,W]
      - save_depth / save_depth_concat_img / save_depth_npy → <output_dir>/images/<scene>/depth/
      - forward_depth_only 提前返回
      - save_image / save_gt_image、save_video（sk-video FFmpegWriter，需要 ffmpeg）
      - compute_scores → 累积 psnr/ssim/lpips
  → on_test_end：写 <output_dir>/metrics/scores_*_all.json、scores_all_avg.json、benchmark.json、peak_memory.json
      （test.output_path 在 test_step 中被重定向为 <output_dir>/metrics）
```

### 3.3 深度预测流
`train.forward_depth_only=true` 时，`test_step` 跳过解码器与 RGB 保存，仅取 `pred_depths[0]`（`[V,H,W]`），以 `1/depth` 做可视化，保存到 `images/<scene>/depth/`；编码器侧 `return_depth=true` 且 `train_depth_only=false` 仍完整构建深度分支。若加载 `pretrained_depth`，仅覆盖 `encoder.depth_predictor`。

## 4. 模块地图

### 4.1 入口与配置
| 路径 | 职责 |
| --- | --- |
| `src/main.py` | Hydra 入口；训练时构造 `eval_cfg`（re10k→`assets/evaluation_index_re10k.json`，dl3dv 6 视图→`assets/dl3dv_start_0_distance_50_ctx_6v_tgt_8v.json`）；wandb/`LocalLogger`；`ModelCheckpoint`（`output_dir/checkpoints`，每 `every_n_train_steps`，`save_top_k`，监控 `info/global_step`）；Trainer（`accelerator="gpu"`，`devices=torch.cuda.device_count()`，多卡 `ddp`，`num_nodes`，`gradient_clip_val`）；权重加载；`trainer.fit` / `trainer.test` |
| `src/config.py` | `CheckpointingCfg`、`ModelCfg`、`TrainerCfg`、`RootCfg`、`load_typed_config` / `load_typed_root_config`、`separate_loss_cfg_wrappers` |
| `src/global_cfg.py` | 全局配置 `cfg` 的读写 |
| `config/main.yaml` | 全局默认值（wandb、data_loader、optimizer、checkpointing、train、test、trainer、output_dir、seed、use_plugins） |
| `config/experiment/re10k.yaml`、`config/experiment/dl3dv.yaml` | 实验级覆盖（dataset、encoder、loss[+lpips]、batch_size、max_steps、num_nodes、test） |
| `config/dataset/re10k.yaml`、`config/dataset/dl3dv.yaml` | 数据集配置（roots、image_shape、ori_image_shape、near/far、test_chunk_interval、view_sampler 默认） |
| `config/dataset/view_sampler/*.yaml` | 采样器参数（bounded、boundedv2、boundedv2_360、evaluation、all、arbitrary） |
| `config/dataset/view_sampler_dataset_specific_config/*.yaml` | 数据集×采样器特定覆盖（bounded_re10k、boundedv2_dl3dv、evaluation_re10k、evaluation_dl3dv） |
| `config/model/encoder/depthsplat.yaml` | 编码器默认结构参数 |
| `config/model/decoder/splatting_cuda.yaml` | 解码器选择 |
| `config/loss/mse.yaml`、`config/loss/lpips.yaml` | 损失权重与启用步数 |

### 4.2 数据集与视图采样
| 路径 | 职责 |
| --- | --- |
| `src/dataset/__init__.py` | `DATASETS` 注册表与 `get_dataset` 工厂（re10k、dl3dv） |
| `src/dataset/data_module.py` | Lightning `DataModule`：train/val/test DataLoader、`get_data_shim`（转发 encoder 的 shim）、`ValidationWrapper` |
| `src/dataset/dataset.py` | `DatasetCfgCommon`（image_shape、background_color、cameras_are_circular、overfit_to_scene、view_sampler） |
| `src/dataset/dataset_re10k.py` | `DatasetRE10kCfg` / `DatasetRE10k`：chunk 加载、`convert_poses`（归一化 K + c2w）、`convert_images`、FOV 过滤、形状检查（360p/720p）、`test_chunk_interval`、`test_len`、`train_times_per_scene` |
| `src/dataset/dataset_dl3dv.py` | `DatasetDL3DVCfg` / `DatasetDL3DV`：`ori_image_shape` 校验、`min_views/max_views`、`sort_context_index/sort_target_index`、`overfit_max_views`、异常位姿过滤 |
| `src/dataset/view_sampler/view_sampler.py` | 采样器基类与注册 |
| `src/dataset/view_sampler/view_sampler_bounded.py` | 训练采样：context 间距随 step warm-up（re10k 默认） |
| `src/dataset/view_sampler/view_sampler_bounded_v2.py` | 训练采样 v2：支持任意 context 数、farthest_point 额外视图（DL3DV） |
| `src/dataset/view_sampler/view_sampler_evaluation.py` | 按 index JSON 固定 context/target 索引（评测） |
| `src/dataset/view_sampler/view_sampler_all.py` | 使用全部视图 |
| `src/dataset/view_sampler/view_sampler_arbitrary.py` | 任意/硬编码 context 视图 |
| `src/dataset/shims/crop_shim.py` | `rescale` / `center_crop` / `rescale_and_crop` / `apply_crop_shim` |
| `src/dataset/shims/augmentation_shim.py` | 训练随机水平翻转（同步翻转图像与外参） |
| `src/dataset/shims/patch_shim.py` | 将图像中心裁剪到 `shim_patch_size` 的倍数并修正内参（编码器 `get_data_shim`） |
| `src/dataset/shims/bounds_shim.py` | 按视差计算 near/far 边界 |
| `src/dataset/types.py` | `AnyExample` / `BatchedExample` / `Stage` 等类型 |
| `src/dataset/validation_wrapper.py` | 固定取 1 条样本的验证封装 |

### 4.3 编码器（`EncoderDepthSplat`）
| 路径 | 职责 |
| --- | --- |
| `src/model/encoder/encoder_depthsplat.py` | `EncoderDepthSplatCfg` / `EncoderDepthSplat`：组合 `MultiViewUniMatch`（`depth_predictor`）、`DPTHead`（`feature_upsampler`）、`GaussianAdapter`、`gaussian_regressor`、`gaussian_head`；`forward` 返回高斯与深度；`get_data_shim` 应用 patch shim；`train_depth_only` 分支 |
| `src/model/encoder/unimatch/mv_unimatch.py` | `MultiViewUniMatch`：CNN 特征提取、DINOv2 单目中间特征（`torch.hub.load`）、多视图特征 Transformer、cost volume 构建与匹配（`matching.py`）、深度 U-Net 回归深度与匹配概率、DPT 头上采样与金字塔 |
| `src/model/encoder/unimatch/backbone.py` | `CNNEncoder`（多尺度 CNN 特征） |
| `src/model/encoder/unimatch/vit_fpn.py` | `ViTFeaturePyramid`（多尺度特征金字塔） |
| `src/model/encoder/unimatch/mv_transformer.py` | `MultiViewFeatureTransformer`（局部/全局多视图注意力，支持 `nn_matrix` 邻居索引与 `attn_num_splits`） |
| `src/model/encoder/unimatch/matching.py` | `warp_with_pose_depth_candidates`（按位姿与深度候选做可微 warp，构造代价体积） |
| `src/model/encoder/unimatch/mv_unimatch.py` 中 `set_num_views` | 动态设置深度 U-Net 注意力的视图数（支持随机输入视图） |
| `src/model/encoder/unimatch/ldm_unet/unet.py` | 深度回归 U-Net（`UNetModel`、`ResBlock`、`AttentionBlock`）；`attention.py`、`cross_attention.py`（`cross_attention.py` 在有 xformers 时使用 `memory_efficient_attention`，并断言可用） |
| `src/model/encoder/unimatch/dpt_head.py` | `DPTHead`：融合单目/CNN/多视图特征并上采样；`feature_upsampler.py` 提供 `ResizeConvFeatureUpsampler` |
| `src/model/encoder/unimatch/utils.py`、`position.py`、`matching.py` | 位置编码、特征工具、匹配工具 |
| `src/model/encoder/common/gaussian_adapter.py` | `GaussianAdapter`：将 ray、深度、不透明度、scale/rotation/SH 参数转为 3D 高斯（`Gaussians`）及 `get_scale_multiplier`；`gaussians.py` 为高斯结构/工具；`sampler.py` 为采样辅助 |
| `src/model/encoder/encoder.py` | 编码器基类与注册 |
| `src/model/encoder/visualization/encoder_visualizer.py` | 可视化基类；`encoder_visualizer_depthsplat.py` / `encoder_visualizer_depthsplat_cfg.py` 为 DepthSplat 可视化与配置（可选导出 PLY） |

### 4.4 解码器（CUDA 光栅化）
| 路径 | 职责 |
| --- | --- |
| `src/model/decoder/__init__.py` | 解码器注册与工厂 |
| `src/model/decoder/decoder.py` | `Decoder` 基类与 `DecoderOutput` |
| `src/model/decoder/decoder_splatting_cuda.py` | `DecoderSplattingCUDA`：调用 `render_cuda` 渲染 RGB；`render_depth` 调用 `render_depth_cuda`；背景色来自 `dataset.background_color` |
| `src/model/decoder/cuda_splatting.py` | 封装 `diff_gaussian_rasterization`：投影矩阵、near/far、FOV、`render_cuda` / `render_depth_cuda` 与 `DepthRenderingMode` |
| `src/model/types.py` | `Gaussians`（means、covariances、harmonics、opacities） |
| `src/model/ply_export.py` | `save_gaussian_ply` / `export_ply`：trim 边缘与转换到世界坐标后写 PLY |

### 4.5 模型包装、损失与优化
| 路径 | 职责 |
| --- | --- |
| `src/model/model_wrapper.py` | `ModelWrapper` LightningModule：`training_step`（编码、解码、多损失、中间深度监督）、`validation_step`（PSNR/SSIM/LPIPS、可视化图像/视频、定期完整评测）、`test_step`（保存图像/深度/PLY/视频、指标采集、分块渲染、相机稳定）、`on_test_end`（汇总 JSON）；配置 dataclass：`OptimizerCfg`、`TestCfg`、`TrainCfg` |
| `src/loss/loss.py` | 损失基类（从 wrapper dataclass 取配置） |
| `src/loss/loss_mse.py` | `LossMse`（支持 L1、忽略大误差、有效深度掩码） |
| `src/loss/loss_lpips.py` | `LossLpips`（VGG LPIPS，`apply_after_step` 后启用） |
| `src/loss/__init__.py` | 损失工厂 `get_losses` |
| `src/misc/step_tracker.py` | 多进程共享当前 step，用于采样器 warm-up |
| `src/misc/resume_ckpt.py` | 从 checkpoint 文件名解析 step 并找最新 |
| `src/misc/wandb_tools.py` | `wandb://` checkpoint 下载与路径解析 |
| `src/misc/LocalLogger.py` | 非 wandb 模式本地日志器 |

### 4.6 评测与可视化
| 路径 | 职责 |
| --- | --- |
| `src/evaluation/metrics.py` | `compute_psnr`、`compute_ssim`（skimage）、`compute_lpips`（VGG） |
| `src/evaluation/evaluation_index_generator.py` | `IndexEntry` / `EvaluationIndexGenerator`：基于重叠与距离生成评测索引 |
| `src/evaluation/evaluation_cfg.py` | 多方法对比配置 |
| `src/evaluation/metric_computer.py` | `MetricComputer`：对多种方法输出算指标、拼图、调 ffmpeg 生成动画 |
| `src/geometry/projection.py` | `sample_image_grid`、`get_world_rays`、`homogenize_points`、`get_fov` 等投影工具 |
| `src/geometry/epipolar_lines.py` | 极线/射线投影（评测索引生成用） |
| `src/visualization/vis_depth.py` | `viz_depth_tensor`（深度可视化） |
| `src/visualization/color_map.py`、`colors.py` | 伪彩色与配色 |
| `src/visualization/annotation.py`、`layout.py`、`validation_in_3d.py` | 标注、拼接布局、3D 验证图 |
| `src/visualization/camera_trajectory/*.py` | `interpolation`、`spin`、`wobble`（相机轨迹生成，训练验证视频用） |
| `src/visualization/drawing/*.py` | 相机/线/点/渲染等绘图工具 |
| `src/misc/image_io.py` | `prep_image`、`save_image`、`load_image`、`save_video`（sk-video FFmpegWriter） |
| `src/misc/stablize_camera.py` | `render_stabilization_path`：高斯核平滑渲染相机轨迹 |
| `src/misc/benchmarker.py` | 编码/解码计时与显存峰值统计（写 `benchmark.json`、`peak_memory.json`） |
| `src/misc/collation.py`、`heterogeneous_pairings.py`、`discrete_probability_distribution.py`、`sh_rotation.py`、`nn_module_tools.py` | 批整理、配对、概率分布、球谐旋转、模块工具 |

### 4.7 脚本与资产
| 路径 | 职责 |
| --- | --- |
| `scripts/re10k_depthsplat_train.sh` | RealEstate10K small/base/large 训练命令与换卡等价配置、续训示例 |
| `scripts/dl3dv_depthsplat_train.sh` | DL3DV base 两阶段训练（re10k 256x448 预训练 → dl3dv 2–6 视图微调） |
| `scripts/inference_depth.sh` | 深度预测三种推理配置（re10k 2v/6v、dl3dv 12v） |
| `src/scripts/convert_dl3dv_test.py` | DL3DV-Benchmark 测试集 → `.torch` chunk（`--img_subdir`、`--n_test` 等） |
| `src/scripts/convert_dl3dv_train.py` | DL3DV-480p 训练集 → `.torch` chunk（排除测试场景） |
| `src/scripts/generate_dl3dv_index.py` | 扫描 `.torch` chunk 生成 `index.json`（需修改脚本内 `DATASET_PATH`） |
| `assets/*.json` | 评测与视频渲染的固定视图索引（`evaluation_index_re10k.json`、`evaluation_index_acid.json`、`evaluation_index_re10k_video.json`、`re10k_ctx_6v_video.json`、`dl3dv_start_0_distance_*`、`dl3dv_start_0_distance_10_ctx_2v_tgt_4v.json`） |

## 5. 硬件与运行时约束

- 训练/评测/渲染需 CUDA GPU：`Trainer(accelerator="gpu")`；`diff_gaussian_rasterization` 为 CUDA-only 依赖；`xformers` 为可选 CUDA extra。
- 多卡由 Lightning DDP 管理；总训练样本量约束为 `GPU 数 × data_loader.train.batch_size × trainer.max_steps` 不变。
- 数据转换脚本只依赖 CPU torch，可在 macOS 上运行；`src.main` 的模型/渲染路径无法在 macOS 验证。
- 无自动化测试套件（仓库无 tests/ 与 pytest 配置），回归验证依赖 lint/type 检查与有针对性的小样本运行。
