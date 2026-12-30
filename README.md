<div align="center">

# MTRC-Net

**Motion-Guided, Reliability-Aware Temporal Residual Compensation for Restoring Large Contiguous Blind-Pixel Blocks in Infrared Images**

Tiantian Qin, Zifei Yu, Haixin Jiang, Dandan Li, Xin Chen, and Peng Rao

[![Release v2.0.0](https://img.shields.io/badge/Release-v2.0.0-007EC6.svg)](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v2.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-97CA00.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10-EE4C2C.svg)](https://pytorch.org/)

[GitHub Release](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v2.0.0) · [Pretrained Model](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v2.0.0/mtrc_net_aux_q_e10_v2.0.0.pt) · [Datasets](#datasets) · [Reproduction Guide](docs/PAPER_RESULTS_REPRODUCTION.md)

</div>

## Overview

Large contiguous blind-pixel blocks in infrared focal-plane arrays leave few valid spatial references inside defective regions, making single-frame restoration prone to oversmoothed structures and intensity errors. MTRC-Net couples a center-frame spatial reconstruction with motion-aligned temporal observations from four neighboring frames, learning a reliability-aware signed residual that compensates the spatial estimate instead of replacing it. The method is built around three principles: **motion-guided temporal modeling**, **reliability-aware residual prediction**, and **mask-constrained temporal residual compensation**.

## Network Architecture

Given five consecutive grayscale infrared frames $X = [I_{c-2}, I_{c-1}, I_c, I_{c+1}, I_{c+2}]$, MTRC-Net restores the center frame $I_c$. The network comprises four modules:

- **Spatial Reconstruction Branch (Res)** reconstructs the center frame from spatial context alone, producing the clipped spatial estimate $Y_{\mathrm{Res}} = \mathrm{clip}(Y_{\mathrm{raw}}, 0, 1)$.
- **Inter-Frame Motion Alignment Network (IMAN)** extracts multiframe features and progressively estimates inter-frame motion correspondences through three motion-guided cross-attention refinement (MCAR) stages.
- **Temporal Residual Compensation Module (TRCM)** refines the motion with three multi-head attention motion refinement (MMAR) stages and performs motion-guided local candidate sampling: it aligns the four neighboring frames to the center-frame grid with photometric correction and samples a 3 × 3 local neighborhood from each aligned frame, yielding four neighbors × 3 × 3 = 36 candidates per pixel. TRCM constructs explicit differences between the aligned candidates and the spatial reconstruction, together with geometric sampling validity and candidate-wise blind-pixel contamination probabilities, to predict a reliability-aware signed temporal residual $\Delta_T$.
- **Independent Blind-Pixel Detector (IBPD)** shares detector weights across frames to predict blind-pixel probability maps. For the center frame, its probability map is thresholded at 0.5 and hole-filled to produce the compensation mask $M_b$. For neighboring frames, its probability maps are sampled at the candidate locations to provide candidate-wise contamination probabilities.

The spatial reconstruction is updated by the predicted residual under mask control:

$$
\hat{I}_c = \mathrm{clip}\left(Y_{\mathrm{Res}} + M_b \odot \Delta_T,\ 0,\ 1\right).
$$

The residual $\Delta_T$ is predicted over the image, while its update is constrained by the center-frame compensation mask $M_b$: only the masked residual is applied to $Y_{\mathrm{Res}}$, so reliable spatial estimates outside $M_b$ are preserved.

<p align="center">
  <img src="assets/fig2_architecture.png" alt="Overall architecture of MTRC-Net" width="100%">
</p>
<p align="center"><em><strong>Fig. 2.</strong> Overall architecture of MTRC-Net. IMAN estimates inter-frame motion, Res generates the spatial reconstruction, TRCM predicts reliability-aware signed temporal residuals, and IBPD provides neighboring-frame contamination cues and the center-frame compensation mask.</em></p>

## Visual Results

Representative qualitative comparisons from the paper are shown below.

### Q30 Contiguous-Block Degradation

<p align="center">
  <img src="assets/fig10_q30_visual_comparison.png" alt="Visual comparison under Q30 contiguous-block degradation" width="72%">
</p>
<p align="center"><em><strong>Fig. 10.</strong> Visual comparison of representative restoration methods on two image regions under Q30 contiguous-block degradation.</em></p>

### Real Infrared Scene

<p align="center">
  <img src="assets/fig14_real_scene_comparison.png" alt="Visual comparison on a real infrared scene with large contiguous blind-pixel blocks and dense blind pixels" width="100%">
</p>
<p align="center"><em><strong>Fig. 14.</strong> Visual comparison on a real infrared scene containing large contiguous blind-pixel blocks and densely distributed blind pixels. Blue circles and yellow ellipses mark contiguous blind-pixel blocks and dense blind-pixel regions, respectively. Clean ground truth is unavailable for this scene; the comparison is qualitative.</em></p>

## Quantitative Results

The tables below report results from the paper. Unless otherwise stated, paper results use FP32 inference. The released v2.0.0 Block-v1 AUX-Q E10 checkpoint is validated separately under the default `C1_FP16_TRUNK` policy; see [Published Checkpoint Reproduction](#published-checkpoint-reproduction).

### General Blind-Pixel Restoration

The table below summarizes representative paper-reported results on the General blind-pixel test set (abridged). Best results are in bold.

**Table 1. General blind-pixel restoration results reported in the paper (abridged).**

| Method | Full PSNR (dB) | SSIM | Blind PSNR (dB) |
|---|---:|---:|---:|
| Input | 17.760 | 0.5847 | 4.873 |
| SwinIR | 36.071 | 0.9891 | 22.408 |
| NAFNet | 36.408 | 0.9931 | 22.683 |
| MPRNet | 37.028 | 0.9951 | 23.182 |
| BPCNet | 36.584 | 0.9831 | 22.781 |
| WBTSN | 37.434 | 0.9917 | 23.306 |
| EDVR | 34.836 | 0.9639 | 20.074 |
| BasicVSR++ | 38.216 | 0.9875 | 24.077 |
| Spatial Res | 41.967 | 0.9968 | 28.722 |
| **MTRC-Net** | **42.919** | **0.9976** | **29.362** |

These are paper results reported for the General blind-pixel dataset. The v2.0.0 release provides the Block-v1 AUX-Q E10 checkpoint, which is trained for the Block-v1 protocol and is not used to reproduce the General results.

### Large Contiguous Blind-Pixel Restoration

**Table 2. Blind-pixel PSNR (dB) under different contiguous-block degradation levels reported in the paper.**

| Method | Q06 | Q12 | Q18 | Q30 |
|---|---:|---:|---:|---:|
| Input | 5.235 | 5.278 | 5.306 | 5.276 |
| SwinIR | 16.483 | 14.702 | 12.684 | 10.937 |
| NAFNet | 16.071 | 14.385 | 12.196 | 10.682 |
| AACNet | 15.806 | 14.139 | 11.876 | 10.244 |
| LaMa | 16.326 | 14.867 | 12.937 | 9.614 |
| MPRNet | 16.894 | 15.328 | 13.412 | 11.203 |
| BPCNet | 17.162 | 15.641 | 13.607 | 10.983 |
| WBTSN | 17.718 | 16.284 | 14.903 | 12.108 |
| EDVR | 15.729 | 13.917 | 11.682 | 8.763 |
| BasicVSR++ | 18.139 | 16.893 | 15.174 | 12.937 |
| Spatial Res | 18.021 | 16.742 | 15.118 | 13.309 |
| **MTRC-Net** | **19.017** | **18.516** | **18.621** | **18.471** |

### Regional Restoration under Q30

Table 4 compares temporal restoration strategies under Q30 degradation. Spatial Res is the spatial reconstruction baseline; Learned Direct shares the MTRC-Net backbone and candidate construction but directly predicts restored intensities instead of signed residuals. Best value in each column is in bold.

**Table 4. Full-image and regional PSNR (dB) of temporal restoration strategies under Q30 degradation reported in the paper.**

| Model | Full PSNR | Boundary | Block Interior | Depth ≥ 6 |
|---|---:|---:|---:|---:|
| Spatial Res | 26.009 | 24.986 | 12.274 | 9.954 |
| Aligned Mean | 27.799 | 19.210 | 12.223 | 8.843 |
| Aligned Median | 27.739 | 19.129 | 12.164 | 8.809 |
| Learned Direct | 33.024 | 23.992 | **17.525** | **15.536** |
| MTRC-Net | **33.200** | **26.773** | 17.516 | 15.350 |

### Computational Efficiency

**Table 7. Computational complexity and inference efficiency reported in the paper.**

| Metric | Spatial Res | MTRC-Net Original FP32 | MTRC-Net FP32-FAST | MTRC-Net Mixed |
|---|---:|---:|---:|---:|
| Parameters (M) | 3.713 | 9.959 | 9.959 | 9.959 |
| Counted FLOPs (T) | 2.436 | 32.077 | 26.828 | 26.828 |
| Inference Time (s) | 0.302 | 3.573 | 3.059 | 2.319 |
| Peak GPU Memory (GiB) | 3.44 | 19.32 | 19.39 | 11.35 |

Measured on an NVIDIA RTX PRO 6000 Blackwell GPU with 512 × 640 inputs, batch size 1, and end-to-end inference. Spatial Res uses one input frame; the MTRC-Net configurations use five. Peak GPU memory refers to peak allocated GPU memory. Counted FLOPs include only floating-point operations in supported convolutions and batched matrix multiplications; they do not represent all theoretical FLOPs.

### Published Checkpoint Reproduction

Under the default `C1_FP16_TRUNK` inference policy, the released Block-v1 AUX-Q E10 checkpoint has completed independent reproduction acceptance on all 461 center frames of the Q30 Block-v1 test set. Detailed FP32/mixed-precision comparisons, precision policies, checkpoint hashes, and acceptance results are documented in [docs/PAPER_RESULTS_REPRODUCTION.md](docs/PAPER_RESULTS_REPRODUCTION.md).

## Installation

Tested with Python 3.11, PyTorch 2.10.0, CUDA 12.8, and an NVIDIA GPU.

```bash
git clone https://github.com/qintiantian25-coder/MTRC-Net.git
cd MTRC-Net

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Pretrained Model and Quick Start

The v2.0.0 Release provides the final Block-v1 AUX-Q E10 checkpoint. Download and verify it with the shipped checksum file:

```bash
mkdir -p checkpoints
curl -L -o checkpoints/mtrc_net_aux_q_e10_v2.0.0.pt \
  https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v2.0.0/mtrc_net_aux_q_e10_v2.0.0.pt
(cd checkpoints && sha256sum -c ../CHECKPOINT_SHA256SUMS.txt)
```

`infer_auxq.py` takes five grayscale infrared frames in temporal order (`T-2, T-1, T0, T+1, T+2`) and restores the center frame `T0`. The default inference policy is `C1_FP16_TRUNK`; `original_fp32` and `FP32_FAST` are available as reference modes via `--policy`. The validated input resolution is 512 × 640, with batch size 1 and no tiling.

```bash
python infer_auxq.py \
  --checkpoint checkpoints/mtrc_net_aux_q_e10_v2.0.0.pt \
  --config configs/final_block_aux_q_inference.cfg \
  --inputs frame_t-2.png frame_t-1.png frame_t0.png frame_t+1.png frame_t+2.png \
  --output result.npy
# Optional reference mode: append --policy original_fp32 or --policy FP32_FAST
```

`--output result.npy` saves the float32 `Y_final` prediction in `[0, 1]`; other output suffixes write a uint8 PNG. See [docs/WEIGHTS_USAGE.md](docs/WEIGHTS_USAGE.md) for checkpoint identity, precision policy details, and configuration information.

## Datasets

The datasets are distributed through the [v1.0.0 Release](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v1.0.0) and are not included in the v2.0.0 source package.

| Dataset | Download | Scope |
|---|---|---|
| General Blind-Pixel Dataset | [MTRC-General-v1.tar.gz](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/MTRC-General-v1.tar.gz) | General blind-pixel restoration |
| Block-v1 Dataset | [MTRC-Block-v1.tar.gz](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/MTRC-Block-v1.tar.gz) | Large contiguous blind-pixel blocks |

Dataset archive checksums are listed in the v1.0.0 [SHA256SUMS.txt](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/SHA256SUMS.txt). Dataset licensing and redistribution terms are independent of the MIT License covering the MTRC-Net code and released model weights. See [docs/DATASET_USAGE.md](docs/DATASET_USAGE.md) for directory structure, CSV mask format, and data-loading details.

## Training and Evaluation

Training and evaluation code is included in `training/`, `ipt_experiments/`, and `evaluation/`. Training datasets and stage initialization checkpoints are not bundled with the release.

- [docs/TRAINING.md](docs/TRAINING.md) — training implementation and retained Block-v1 protocol.
- [docs/PAPER_RESULTS_REPRODUCTION.md](docs/PAPER_RESULTS_REPRODUCTION.md) — inference and evaluation commands and result definitions.
- [docs/DATASET_USAGE.md](docs/DATASET_USAGE.md) — dataset layouts, mask format, and loaders.
- [docs/WEIGHTS_USAGE.md](docs/WEIGHTS_USAGE.md) — checkpoint identity, precision policies, and configuration details.

## Citation

```bibtex
@unpublished{qin2026mtrcnet,
  author = {Tiantian Qin and Zifei Yu and Haixin Jiang and Dandan Li and Xin Chen and Peng Rao},
  title = {MTRC-Net: Motion-Guided, Reliability-Aware Temporal Residual Compensation for Restoring Large Contiguous Blind-Pixel Blocks in Infrared Images},
  year = {2026},
  note = {Unpublished manuscript}
}
```

## License and Acknowledgements

**License.** MTRC-Net-specific code additions are licensed under the MIT License (`Copyright (c) 2026 Tiantian Qin`). The released Block-v1 AUX-Q E10 model weights are also licensed under the MIT License (`Copyright (c) 2026 Tiantian Qin`). The upstream FMA-Net MIT License and copyright notice (`Copyright (c) 2024 KAIST-VICLab`) are retained unchanged in [LICENSE](LICENSE). The MTRC-Net copyright notice applies only to MTRC-Net-specific additions and does not alter the copyright status of FMA-Net-derived code. See [LICENSE](LICENSE), [WEIGHTS_LICENSE.md](WEIGHTS_LICENSE.md), and [LICENSE_AND_PROVENANCE.md](LICENSE_AND_PROVENANCE.md). Datasets are not included in the v2.0.0 source package and are outside the scope of the MIT License covering the MTRC-Net code and released weights.

**Acknowledgements.** This implementation builds upon [FMA-Net](https://github.com/KAIST-VICLab/FMA-Net). We thank the FMA-Net authors and retain the upstream copyright and license notice.

This work was supported in part by the Talent Plan of Shanghai Branch, Chinese Academy of Sciences (Grant CASSHB-QNPD-2023-007), the CAS Project for Scientists in Basic Research (Grant YSBR-113), the Innovation Project of Shanghai Institute of Technical Physics, Chinese Academy of Sciences (Grant CX-432), the Shanghai Leading Talent Program of Eastern Talent Plan (Grant QNKJ2024003), and the Pujiang Project of the Shanghai Magnolia Talent Program (Grant 24PJD130).
