# DIC-DDA

**DIC-DDA: Learned Distributed Image Compression via Dual Domain Alignment**
(Huanjing Yue, Xianghui Li, Gaosheng Liu, Mengyuan Sun, Xin Liu, Jingyu Yang)

> 端到端分布式立体图像压缩研究代码。论文投稿于 IEEE Transactions on Image Processing。
> 该仓库由实验目录中的 `Submission/` 版本整理而来，仅保留**核心可运行代码**，
> 已剔除数据集、检查点、实验中间产物与大量历史版本文件。

## 方法与效果一览

<p align="center">
  <img src="assets/fig2_framework.png" alt="DIC-DDA framework" width="92%">
</p>
<p align="center"><i>整体框架：双域对齐（退化域 + 融合域）与选择性增强模块</i></p>

<p align="center">
  <img src="assets/fig1_alignment.png" alt="Dual-domain alignment" width="70%">
</p>
<p align="center"><i>双域对齐思路与已有对齐方式的对比</i></p>

<p align="center">
  <img src="assets/fig3_rd_curves.png" alt="RD curves" width="92%">
</p>
<p align="center"><i>率失真曲线：在三个数据集上均优于 SOTA 方法</i></p>

<p align="center">
  <img src="assets/fig4_visual_cityscapes.png" alt="Visual comparison on Cityscapes" width="92%">
</p>
<p align="center"><i>Resized Cityscapes 视觉对比（放大黄框区域）</i></p>

<p align="center">
  <img src="assets/fig5_visual_kitti.png" alt="Visual comparison on KITTI" width="92%">
</p>
<p align="center"><i>Resized KITTI Stereo 视觉对比</i></p>

> 以上图片截取自论文发表版本，版权归作者所有，仅用于本项目的学术展示。

## 1. 这个仓库是什么

DIC-DDA 基于 [CompressAI](https://github.com/InterDigitalInc/CompressAI) 框架实现，
核心是一个结合 checkerboard 上下文熵模型、Swin Transformer 上下文与可变形卷积的
端到端图像/立体压缩网络（`model/Final_structure.py` 中的 `Highfreqguide_DSC`）。

本仓库刻意保持精简：只收录**跑通主流程所必需**的源码。原始工作目录里的 14 万张
图片、`middle_pic/`、`output*` 结果、221 个 `Context_freq_v*` 历史版本和几十个
`test_*.py` 调试脚本均未收录。

## 2. 目录结构

```
DIC-DDA-repo/
├── assets/                       # 论文配图（README 中展示）
├── train.py                      # 训练入口（来自 Submission）
├── eval.py                       # 评测入口（来自 Submission/eval_own.py）
├── train.sh                      # 示例训练命令
├── rate_distortion.py            # 率失真损失
├── kodak_dataset.py              # Kodak24 数据集加载器
├── datasets/                     # KITTI 数据加载器 + 数据清单
│   ├── PairKitti.py
│   ├── PairKitti_shift.py
│   ├── PairKitti_noise.py
│   ├── PairKitti_randomcrop.py
│   └── data_paths/               # 各 split 的图片路径 txt
├── datasets_city/                # ⚠️ Cityscapes 加载器的占位包（见第 6 节）
├── layers/
│   └── CKBD.py                   # CheckerboardMaskedConv2d
├── modules/
│   └── utils.py                  # Multiplexer / Demultiplexer
└── model/
    ├── Final_structure.py        # ★ 核心模型 Highfreqguide_DSC
    ├── CKBD_origin.py            # CheckerboardAutogressive
    ├── arch_util.py              # DCNv2Pack 可变形卷积封装
    ├── INR/function_representation.py  # FourierFeatures 隐式表示
    ├── Swin/                     # Swin Transformer 模块 + 可选融合算子
    └── dcn/                      # DCNv2 CUDA 算子源码（可选编译）
```

## 3. 环境安装

```bash
conda create -n dicdda python=3.8 -y
conda activate dicdda

# CUDA 版 PyTorch（按你的 CUDA 版本选择，示例为 cu118）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt
```

`requirements.txt` 中的关键依赖：`torch`、`torchvision`、`compressai`、
`pytorch-msssim`、`einops`、`timm`、`opencv-python`、`wandb` 等。

> CompressAI 的 API 随版本变化较大。若导入报错，优先尝试
> `pip install compressai==1.1.9` 或从源码安装与你 PyTorch 匹配的版本。

### 可选 CUDA 扩展

代码对下面两个加速算子都做了 `try/except` 降级，**不编译也能 import**，只是速度慢一些：

- **Swin fused window process**：`model/Swin/window_process/`
  ```bash
  cd model/Swin/window_process && python setup.py build_ext --inplace
  ```
- **DCNv2 可变形卷积**：`model/dcn/`
  按常规 DCNv2 方式编译（源码在 `model/dcn/src/`），或设置环境变量
  `BASICSR_JIT=True` 让 PyTorch 运行时 JIT 编译。

## 4. 数据集准备

主流程使用 **KITTI Stereo** 数据集：

1. 下载 KITTI 2015 stereo / 2012 multi-view 数据集。
2. 按 `datasets/data_paths/*.txt` 中的清单组织图片路径（txt 里是相对/绝对路径列表）。
3. 训练/评测时通过 `-d` 传入数据集根目录。

`datasets/PairKitti_shift.py` 对应 `--data_type 3`（带 shift 的数据增强，也是
`train.sh` 里的默认用法）。

## 5. 训练与评测

训练（命令行参数以代码里的 argparse 为准）：

```bash
# 参考 train.sh
CUDA_VISIBLE_DEVICES=0 python train.py \
  -d ./datasets/ --cuda --metric mse --seed 527 \
  --lambda 0.003 --epochs 60 --save --data_type 3 --shift 8
```

评测：

```bash
# 注意：eval.py 有子命令（checkpoint / pretrained），且 -origin 为必填
# -origin 2 走 DIC-DDA 自己的评测分支；--data 选择数据集（0=KITTI, 7=shift KITTI, 5=Kodak24 ...）
python eval.py ./path/to/dataset -origin 2 checkpoint \
  -p <checkpoint.pth.tar> --cuda --data 7 --shift 8
```

常用 `--data` 取值：`0`=KITTI Stereo，`5`=Kodak24，`6`=KITTI General，
`7`=shift KITTI Stereo，`8`=shift KITTI + 噪声。`1`~`4` 依赖占位的 Cityscapes 加载器。

 WandB：训练脚本会用 WandB 记录实验。请**先设置自己的密钥**，不要写进源码：

```bash
export WANDB_API_KEY="your-own-key"
```

## 6. 已知缺口与注意事项

上传 / 复现前请重点看这几条：

1. **`datasets_city/` 是占位实现**。原工作目录中 `train.py` / `eval.py` 引用了
   `datasets_city.PairCityscape`、`LDMIC_city.StereoImageDataset`、
   `LDMIC_city_one.StereoImageDataset_one`，但对应的实现文件在原始代码里**并不存在**。
   本仓库提供了同名的占位类：import 正常，实例化时抛 `NotImplementedError` 并给出提示。
   - 只跑 KITTI（`--data_type 0` / `3`）不受影响。
   - 若要跑 Cityscapes（`--data_type 1` / `2`），请把真实加载器放进该目录替换占位文件。

2. **密钥已清理**。原 `train.py` 中硬编码的 WandB API Key 已删除，改为从环境变量读取。
   如果你是从更早的版本同步代码，请再全局搜一次 `WANDB_API_KEY` 等敏感串。

3. **不含数据 / 权重 / 结果**。仓库未包含图片数据、`.pth.tar` 检查点与 `output/*.json`
   结果文件（`.gitignore` 已排除）。如需随论文提供结果，请单独打包。

4. **许可证**。源码继承 InterDigital 的 BSD-3-Clause 声明（见 `LICENSE`）；若你新增了
   自己的贡献，可在 README 中补充说明版权归属。

## 7. 上传 GitHub 前检查清单

- [ ] 确认 `datasets_city/` 是否需要替换为真实实现（或删除 Cityscapes 相关分支）
- [ ] 全局搜索并清理任何 API Key、Token、内网路径、绝对路径
- [ ] `git status` 确认没有数据图片 / 权重 / `output*` 被加入，但 `assets/` 下的论文配图在列
- [ ] 在自己的环境里跑一次 `python train.py --help` 与 `python eval.py --help` 确认可导入
- [x] 已从论文发表版截取 5 张配图放入 `assets/` 并嵌入本 README
