# DIC-DDA: Learned Asymmetric Distributed Image Compression via Dual Domain Alignment

Huanjing Yue, Xianghui Li, Mengyuan Sun, Gaosheng Liu, Xin Liu, Jingyu Yang

Official implementation of **DIC-DDA**, an end-to-end learned distributed stereo image compression method, published in *IEEE Transactions on Image Processing*, Vol. 35, pp. 3822–3834, 2026. [Paper](https://doi.org/10.1109/TIP.2026.3680017)

<p align="center">
  <img src="assets/fig2_framework.png" alt="DIC-DDA framework" width="95%">
</p>
<p align="center"><i>Overview of the proposed DIC-DDA framework: degraded-domain alignment, fused-domain alignment, and the selective enhancement module.</i></p>

## Method Highlights

DIC-DDA explores the correlations between the two views of a stereo image pair and compresses them in a distributed manner. It introduces a **dual-domain alignment** strategy (degraded domain + fused domain) together with a **selective enhancement** module, outperforming the second-best method by **16% in terms of average BD-rate reduction** on the KITTI Stereo dataset.

<p align="center">
  <img src="assets/fig1_alignment.png" alt="Dual-domain alignment" width="80%">
</p>
<p align="center"><i>Comparison between the proposed dual-domain alignment and existing alignment schemes.</i></p>

<p align="center">
  <img src="assets/fig3_se_visualization.png" alt="Selective enhancement visualization" width="95%">
</p>
<p align="center"><i>Feature maps before and after the selective enhancement (SE) module, together with the learned SE mask.</i></p>

<p align="center">
  <img src="assets/fig4_rd_curves.png" alt="Rate-distortion curves" width="95%">
</p>
<p align="center"><i>Rate–distortion performance on KITTI Stereo, Resized Cityscapes, and Resized KITTI Stereo.</i></p>

## Visual Results

<p align="center">
  <img src="assets/fig5_visual_cityscapes.png" alt="Visual comparison on Resized Cityscapes" width="95%">
</p>
<p align="center"><i>Visual comparison on Resized Cityscapes (zoomed into the highlighted regions).</i></p>

<p align="center">
  <img src="assets/fig6_visual_kitti.png" alt="Visual comparison on Resized KITTI Stereo" width="95%">
</p>
<p align="center"><i>Visual comparison on Resized KITTI Stereo (zoomed into the highlighted regions).</i></p>

> Figures are taken from the paper and are used here for academic illustration only.

## Installation

The implementation is based on [CompressAI](https://github.com/InterDigitalInc/CompressAI).

```bash
conda create -n dicdda python=3.8 -y
conda activate dicdda

# Install a CUDA-enabled PyTorch build matching your CUDA version (example: cu118)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt
```

Key dependencies: `torch`, `torchvision`, `compressai`, `pytorch-msssim`, `einops`, `timm`, `opencv-python`, `wandb`.

> CompressAI's API changes across versions. If you hit import errors, try
> `pip install compressai==1.1.9` or build a version matching your PyTorch.

### Optional CUDA extensions

Both acceleration operators have a pure-Python fallback (`try/except`), so the code imports fine without compiling them — only runtime speed is affected.

- **Swin fused window process** (`model/Swin/window_process/`):
  ```bash
  cd model/Swin/window_process && python setup.py build_ext --inplace
  ```
- **DCNv2 deformable convolution** (`model/dcn/`): build with the standard DCNv2 procedure (sources in `model/dcn/src/`), or set `BASICSR_JIT=True` for PyTorch runtime JIT compilation.

## Datasets

The main pipeline uses **KITTI Stereo**.

1. Download the KITTI 2015 stereo / 2012 multi-view datasets.
2. Organize image paths following the lists in `datasets/data_paths/*.txt`.
3. Pass the dataset root directory via `-d` at train/eval time.

`datasets/PairKitti_shift.py` corresponds to `--data_type 3` (the default used in `train.sh`).

Cityscapes loaders are not included; use the KITTI pipeline (`--data_type 0` / `3`) or provide your own loader for the Cityscapes branches.

## Training and Evaluation

Training (see `train.sh` for a full example):

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  -d ./datasets/ --cuda --metric mse --seed 527 \
  --lambda 0.003 --epochs 60 --save --data_type 3 --shift 8
```

Evaluation (`eval.py` uses subcommands, and `-origin` is required):

```bash
# -origin 2 selects the DIC-DDA evaluation branch; --data selects the dataset
python eval.py ./path/to/dataset -origin 2 checkpoint \
  -p <checkpoint.pth.tar> --cuda --data 7 --shift 8
```

Common `--data` values: `0` = KITTI Stereo, `5` = Kodak24, `6` = KITTI General, `7` = shifted KITTI Stereo, `8` = shifted KITTI Stereo with noise.

Training logs are reported to Weights & Biases. Set your own key through the environment (never hard-code it):

```bash
export WANDB_API_KEY="your-own-key"
```

## Repository Structure

```
├── assets/                         # figures used in this README
├── train.py                        # training entry point
├── eval.py                         # evaluation entry point
├── train.sh                        # example training command
├── rate_distortion.py              # rate–distortion loss
├── kodak_dataset.py                # Kodak24 loader
├── datasets/                       # KITTI loaders + path lists
│   ├── PairKitti.py
│   ├── PairKitti_shift.py
│   ├── PairKitti_noise.py
│   ├── PairKitti_randomcrop.py
│   └── data_paths/
├── layers/
│   └── CKBD.py                     # CheckerboardMaskedConv2d
├── modules/
│   └── utils.py                    # Multiplexer / Demultiplexer
└── model/
    ├── Final_structure.py          # core model Highfreqguide_DSC
    ├── CKBD_origin.py              # CheckerboardAutoregressive entropy model
    ├── arch_util.py                # DCNv2Pack wrapper
    ├── INR/function_representation.py  # FourierFeatures implicit representation
    ├── Swin/                       # Swin Transformer + optional fused operators
    └── dcn/                        # DCNv2 CUDA operator sources (optional)
```

## Citation

If you use this code, please cite:

```bibtex
@article{yue2026dicdda,
  title   = {DIC-DDA: Learned Asymmetric Distributed Image Compression via Dual Domain Alignment},
  author  = {Yue, Huanjing and Li, Xianghui and Sun, Mengyuan and Liu, Gaosheng and Liu, Xin and Yang, Jingyu},
  journal = {IEEE Transactions on Image Processing},
  volume  = {35},
  pages   = {3822--3834},
  year    = {2026},
  doi     = {10.1109/TIP.2026.3680017}
}
```

## License

This code inherits the BSD-3-Clause license from [CompressAI](https://github.com/InterDigitalInc/CompressAI). See [LICENSE](LICENSE) for details.
