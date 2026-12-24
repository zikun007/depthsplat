<p align="center">
  <h1 align="center">DepthSplat: Connecting Gaussian Splatting and Depth</h1>
  <p align="center">
    <a href="https://haofeixu.github.io/">Haofei Xu</a>
    ·
    <a href="https://pengsongyou.github.io/">Songyou Peng</a>
    ·
    <a href="https://fangjinhuawang.github.io/">Fangjinhua Wang</a>
    ·
    <a href="https://hermannblum.net/">Hermann Blum</a>
    ·
    <a href="https://scholar.google.com/citations?user=U9-D8DYAAAAJ">Daniel Barath</a>
    ·
    <a href="http://www.cvlibs.net/">Andreas Geiger</a>
    ·
    <a href="https://people.inf.ethz.ch/marc.pollefeys/">Marc Pollefeys</a>
  </p>
  <h3 align="center">CVPR 2025</h3>
  <h3 align="center"><a href="https://arxiv.org/abs/2410.13862">Paper</a> | <a href="https://haofeixu.github.io/depthsplat/">Project Page</a> | <a href="https://huggingface.co/haofeixu/depthsplat">Models</a> | <a href="docs/01-user-manual.md">User Manual</a></h3>
  <div align="center"></div>
</p>
<p align="center">
  <a href="">
    <img src="https://haofeixu.github.io/depthsplat/assets/teaser.png" alt="Logo" width="100%">
  </a>
</p>


<p align="center">
<strong>DepthSplat enables cross-task interactions between Gaussian splatting and depth estimation.</strong> <br>
Left: Better depth leads to improved novel view synthesis with Gaussian splatting. <br>
Right: Unsupervised depth pre-training with Gaussian splatting leads to reduced depth prediction error.
</p>


## Updates

- 2026-03-31: Check out [ReSplat](https://haofeixu.github.io/resplat/) for more compact and robust feed-forward Gaussian splatting models!

- 2025-03-27: We simplified our model architecture while preparing the CVPR camera-ready version. The models have been re-trained, and the [paper](https://arxiv.org/abs/2410.13862) has been updated accordingly. [The new models](docs/03-model-zoo.md) are now simpler, faster, and perform as well as or better than the previous version.

## Documentation

| 文档 | 内容 |
| --- | --- |
| [docs/01-user-manual.md](docs/01-user-manual.md) | 完整使用手册：环境安装（uv + Python 3.12）、权重下载、训练、评测、视频渲染、深度预测、输出产物、配置项、显存参考与故障排查 |
| [docs/02-datasets.md](docs/02-datasets.md) | 数据集准备：RealEstate10K、DL3DV、ACID 的下载、格式转换与目录结构 |
| [docs/03-model-zoo.md](docs/03-model-zoo.md) | 预训练模型列表：Gaussian Splatting 与深度预测模型的下载链接与训练配置 |
| [docs/html/index.html](docs/html/index.html) | 架构设计与算法原理（单文件交互式 HTML，MathJax 公式渲染；离线可读） |

## Quick Start

Our code targets PyTorch 2.4.0, CUDA 12.4, and Python 3.12. We use [uv](https://docs.astral.sh/uv/) for environment management.

```bash
# 1. Create the environment (Python 3.12, basic ML + project dependencies)
uv sync

# 2. On CUDA machines, install the CUDA-only extra first, then the CUDA 12.4 PyTorch wheels
#    and the custom CUDA rasterizer (all three steps are needed on CUDA machines)
uv sync --extra cuda
uv pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install git+https://github.com/dcharatan/diff-gaussian-rasterization-modified

# 3. Download pretrained weights into pretrained/ (see docs/03-model-zoo.md)
mkdir -p pretrained
wget https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-base-re10k-256x256-view2-ca7b6795.pth -P pretrained

# 4. Evaluate on RealEstate10K (see docs/01-user-manual.md for all commands)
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

> macOS / CPU-only machines can run `uv sync` and the CPU-side data conversion scripts, but training, evaluation, and Gaussian splatting rendering require a CUDA GPU (`diff-gaussian-rasterization-modified` + `xformers`). See [docs/01-user-manual.md](docs/01-user-manual.md#1-环境说明与硬件要求) for details.

Full instructions — installation, datasets, model weights, training, evaluation, video rendering, depth prediction, configuration reference, and troubleshooting — are in the [User Manual](docs/01-user-manual.md).

## Model Zoo

Our pre-trained models are hosted on [Hugging Face 🤗](https://huggingface.co/haofeixu/depthsplat).

Model details can be found at [docs/03-model-zoo.md](docs/03-model-zoo.md).

## Camera Conventions

The camera intrinsic matrices are normalized, with the first row divided by the image width and the second row divided by the image height.

The camera extrinsic matrices follow the OpenCV convention for camera-to-world transformation (+X right, +Y down, +Z pointing into the screen).

## Datasets

For dataset preparation, please refer to [docs/02-datasets.md](docs/02-datasets.md).

## Citation

```
@inproceedings{xu2024depthsplat,
      title   = {DepthSplat: Connecting Gaussian Splatting and Depth},
      author  = {Xu, Haofei and Peng, Songyou and Wang, Fangjinhua and Blum, Hermann and Barath, Daniel and Geiger, Andreas and Pollefeys, Marc},
      booktitle={CVPR},
      year={2025}
    }
```



## Acknowledgements

This project is developed with several fantastic repos: [pixelSplat](https://github.com/dcharatan/pixelsplat), [MVSplat](https://github.com/donydchen/mvsplat), [MVSplat360](https://github.com/donydchen/mvsplat360), [UniMatch](https://github.com/autonomousvision/unimatch), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and [DL3DV](https://github.com/DL3DV-10K/Dataset). We thank the original authors for their excellent work.
