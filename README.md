<div align="center">

# MTRC-Net

### Motion-Guided Temporal Residual Compensation Network for Large Contiguous Blind-Pixel Restoration in Infrared Images

**Research code for large contiguous blind-pixel restoration in infrared sequences**

[Overview](#overview) · [Getting Started](#getting-started) · [Data](#data-preparation) · [Checkpoints](#model-checkpoints) · [Training](#training) · [Inference](#inference) · [Evaluation](#evaluation) · [Results](#detailed-results) · [Citation](#citation)

</div>

## Updates

- **December 28, 2026:** Unified repository state for the **Final Block AUX-Q E10 mixed-precision release** (locked checkpoint SHA256 `10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a`, config SHA256 `562b0600b3c1fac65f3432fed5a208064baa88bfc353bd5cf2dfcfc5d79de579`, locked inference policy `C1_FP16_TRUNK`). All final validation/Test/complexity scripts, the final report copy and the exact inference config snapshot are included in this repository; see [Final Block AUX-Q E10 Mixed-Precision Release](#final-block-aux-q-e10-mixed-precision-release-december-28-2026). Legacy EXP-06C / v1.0.0 tables remain below for provenance only.
- **December 17, 2026:** Updated the standalone MTRC-Net implementation with portable training, inference, evaluation, and data generation pipelines. Selective mixed-precision inference is now enabled by default for practical infrared image restoration, while the original FP32 mode remains the default for formal evaluation.
- **November 4, 2026:** The General and Block-v1 datasets and four pretrained model checkpoints are now publicly available through [GitHub Release v1.0.0](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v1.0.0).
- **November 2026:** Initial MTRC-Net source code and experimental documentation released.

## Final Block AUX-Q E10 Mixed-Precision Release (December 28, 2026)

This repository tree is the unified, latest reproducible version for the final Block-v1 AUX-Q E10 result (all final work is contained in the same commit on `main` and `paper-finalization-20261226`).

- **Locked model:** Block AUX-Q E10 checkpoint SHA256 `10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a` (9,958,678 params / 3,546,187 trainable; head 35,905; aux_proj 10,368; weights/buffers FP32). External sealed path: `/root/Qtt/MTRC-IPT-Results/exp16_aux/20261224T161242Z-0027e64/runs/exp16_aux_q/model_stage2/model_best_blockv1_trc.pt`.
- **Inference config:** SHA256 `562b0600b3c1fac65f3432fed5a208064baa88bfc353bd5cf2dfcfc5d79de579` (exact snapshot: `configs/final_block_aux_q_inference.cfg`).
- **Locked mixed-precision policy:** `C1_FP16_TRUNK` — FP16 autocast only on the pre-registered IMAN/MGDF trunk scope; all protected FP32 paths (center Spatial Res, IBPD head, `f_conv2/f_conv3`, photometric exp/nonlinear ops, outer image/probability warps, D/V/Q construction, `trc_head`/`aux_proj`, binary masks/fusion) remain FP32; weights stay FP32 in storage. No new precision combination was added after validation.
- **316-center validation:** `C1_FP16_TRUNK` passed all pre-registered gates (Full pooled PSNR 33.034434 vs original FP32 33.034635 dB, drop 0.000201 dB ≤0.01; worst single-frame drop 0.025784 dB ≤0.05; SSIM drop 1.53e-6; Y_Res bitwise equal; B_pred/M_b changed pixels 0; `max|ΔY_final|=0.147940` disclosed warning >0.10 per plan). FP32-FAST proved bitwise equivalent on all 316 centers (mismatch=0). C2_BF16_TRUNK and C3_BF16_TRUNK_NBRFEAT failed the worst-single-frame gate (0.129730 / 0.130221 dB > 0.05) and were rejected without relaxing any tolerance.
- **Q30 461-center formal Test (single locked-policy run):** Full pooled PSNR 33.200185 dB vs sealed FP32 reference 33.199657 dB (+0.000529 dB); all 8 pooled regions within gates; worst single-frame drop 0.031357 dB ≤0.05; SSIM drop 5.90e-8; Y_Res bitwise equal to archived spatial_res (461/461); B_pred/M_b changed pixels 0/0; max `|ΔY_final|=0.074810`; mean synchronized E2E 2309.03 ms/frame; peak allocated 11639.5 MiB.
- **Unified complexity (30 fixed Q30 windows, batch 1, 512×640, warmup 10, repeat 3, synchronized E2E incl. H2D/clamp+uint8/sync):** BasicVSR++ Exp14 233.323 ms / 3871.4 MiB; Original FP32 3572.746 ms / 19786.8 MiB; FP32-FAST (exact dead-branch elimination) 3059.052 ms / 19855.7 MiB; locked C1 2318.501 ms / 11626.1 MiB — **1.541× faster and 41.24% lower peak allocated memory vs Original FP32** (FP32-FAST gives 1.168× from dead-branch elimination; C1 adds 1.319× from mixed precision on the same active path). Supported conv/bmm FLOPs: Original 32076.73 G → FP32-FAST/C1 26827.72 G (C1 changes precision, not MAC count).
- **Cumulative GPU time for the authorized round (including host-BSOD crash/resume accounting):** 2.058 h conservative < 3.0 h hard cap.
- **Sealed results root:** `/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/`
  - Final report: `MIXED_PRECISION_AUX_Q_FINAL_REPORT.md` (SHA256 `a7469dad80dbc797142ec4b4bd0a4a686997f7505ff7992231ac05e156808e40`; repository copy `docs/MIXED_PRECISION_AUX_Q_FINAL_REPORT.md`)
  - Policy lock: `POLICY_LOCK.json`; final seal: `FINAL_SEAL.json`; full manifest: `SHA256SUMS.txt` (987 entries)
  - Original `PAPER_RESULTS_V02` remains untouched (manifest SHA256 `2bcdd6dde96c3bdbc46e3957a3ccdbee1c30a6ad1ef962226f80d04aef3e5fd2`); independent updated complexity export: `/root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE`.
- **Reproducible scripts in this repository:**
  - `auxq_mixed_precision/`: `core.py` (final AUX-Q model loading/identity and `original_fp32` / `FP32_FAST` / C1/C2/C3 policies), `audit_cpu.py` (source dead-branch audit), `smoke.py` (fixed 2-center deterministic smoke), `validate.py` (original 316-center validation), `validate_resume.py` (crash-resume completion after Windows host BSOD; seam check frame 244 max diff 0, frames 245–315 resumed, preserved partial site under `crash_incident/`).
  - `auxq_mp_eval/`: `test_eval.py` (single locked Q30 Test against sealed FP32 reference), `complexity_benchmark.py` (unified post-lock complexity), `fix_basic_flops.py` (BasicVSR++ FLOPs diagnostic supplement), `verify_integrity.py` (pre/post-crash identity/environment/316-center coverage), `export_complexity_update.py` (independent complexity export), `make_report.py` (report/manifest/seal generation).
  - Example commands (see sealed result root `scripts/` copies and `MIXED_PRECISION_AUX_Q_FINAL_REPORT.md` §8 for full protocol details):
    ```bash
    export PYTHONPATH=$PWD MKL_THREADING_LAYER=GNU
    PY=/root/Qtt/MTRC-IPT-Experiments/.venv-ipt/bin/python
    $PY auxq_mixed_precision/audit_cpu.py
    $PY auxq_mixed_precision/smoke.py
    $PY auxq_mixed_precision/validate.py --out <new_output_dir> --gpu 0
    $PY -m auxq_mp_eval.test_eval --root <locked_result_root> --gpu 0
    $PY -m auxq_mp_eval.complexity_benchmark --root <locked_result_root> --gpu 0
    ```
    `test_eval.py`/`complexity_benchmark.py` verify `POLICY_LOCK.json` implementation hashes and refuse to overwrite existing outputs.
- **Note on legacy sections below:** The J-STARS v1.0.0 checkpoints (`stage3_model.pt`, old EXP-06C `fast_mixed` C3 ~32.84 dB) and historical Detailed Results tables are retained for provenance only; they are superseded by the Final Block AUX-Q E10 result above. The updated paper complexity export is `PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE` (original `PAPER_RESULTS_V02` is not overwritten).

## Overview

<p align="center">
  <img src="figures/mtrc_architecture.png" width="95%" alt="MTRC-Net architecture" />
</p>

MTRC-Net addresses the limited valid spatial information available in **large contiguous blind-pixel blocks**. Rather than reconstructing the missing region using spatial context alone, it refines an initial estimate with signed residuals predicted from motion-aligned neighboring-frame observations.

The framework contains four components:

- **Res** — spatial reconstruction branch that provides the initial center-frame estimate.
- **IMAN** — inter-frame motion alignment network that estimates motion correspondences.
- **TRCM** — temporal residual compensation module that predicts position-dependent signed corrections from complementary neighboring-frame observations.
- **IBPD** — independent blind-pixel detector that provides the mask restricting residual compensation to detected defective locations.

The final restoration is obtained by applying the predicted residual only under the compensation mask. The model uses the center frame and its four neighboring frames.


### Highlights (Final Block AUX-Q E10 / PAPER_RESULTS_V02)

| Evaluation setting | Reported result |
|:---|---:|
| General dataset — full-image PSNR (General AUX-Q) | **42.919 dB** (Spatial Res 42.919509 dB, diff −0.000268 dB) |
| General dataset — blind-pixel PSNR | **29.362 dB** |
| Q30 — full-image PSNR (final Block AUX-Q E10, sealed FP32) | **33.200 dB** (33.199657 dB; locked C1 mixed 33.200185 dB) |
| Q30 — gain over Spatial Res (final PAPER_RESULTS_V02 baseline 26.009 dB) | **+7.191 dB** |

Legacy v1.0.0 / EXP-06C manuscript tables in [Detailed Results](#detailed-results) below are retained for provenance only (old Q30 32.840 dB). Authoritative final tables are in `/root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02/` and the final mixed-precision report copy in `docs/MIXED_PRECISION_AUX_Q_FINAL_REPORT.md`.

### Large Contiguous Blind-Pixel Restoration (Q30)
<p align="center">
  <img src="figures/q30_comparison.png" width="95%" alt="Q30 restoration comparison" />
</p>

### Real Infrared Image Restoration
<p align="center">
  <img src="figures/real_infrared_comparison.webp" width="95%" alt="Real infrared restoration results" />
</p>

## Getting Started

### Installation

```bash
git clone https://github.com/qintiantian25-coder/MTRC-Net.git
cd MTRC-Net
conda create -n mtrc python=3.11
conda activate mtrc
pip install -r requirements.txt
```

### Resources and current availability

The source code, configuration files, and two simulated infrared blind-pixel datasets used in this work are publicly available.

The datasets are distributed through [GitHub Release v1.0.0](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v1.0.0).

| Resource | Description | Download |
|---|---|---|
| General Dataset | Seven types of simulated infrared blind-pixel degradation | [MTRC-General-v1.tar.gz](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/MTRC-General-v1.tar.gz) |
| Block-v1 Dataset | Large contiguous blind-pixel degradation with Q06, Q12, Q18, and Q30 severity levels | [MTRC-Block-v1.tar.gz](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/MTRC-Block-v1.tar.gz) |
| SHA256 Checksums | File integrity verification | [SHA256SUMS.txt](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/SHA256SUMS.txt) |

The pretrained model checkpoints are also publicly available in [Release v1.0.0](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v1.0.0). See [Model Checkpoints](#model-checkpoints) for download links and usage instructions.


### Basic commands

```bash
# Final MTRC-Net inference (requires a checkpoint and configured input)
python main.py --infer --config_path ./stage3.cfg

# Inference + quantitative evaluation (requires test data and references)
python main.py --evaluate --config_path ./stage3.cfg
```

Configure paths in `stage3.cfg` before running either command. See the [Inference](#inference) and [Evaluation](#evaluation) sections for details.

## Data Preparation

Two simulated datasets are used in the paper. The **general dataset** covers seven blind-pixel patterns: scattered, linear,
circular bright spots, localized irregular clusters, large contiguous clusters,
cross-shaped clusters, and flickering pixels. The **large contiguous blind-pixel dataset** contains
four nested severity levels: Q06, Q12, Q18, and Q30 (6, 12, 18, and 30
contiguous blind-pixel blocks).

Place the simulation datasets under `data/` and `data_block_v1/`:

```shell
data/
├── train_blur/<seq>/*.png
├── train_sharp/<seq>/*.png
├── train_mask/<seq>/blind_pixel_coords.csv
├── val_blur/<seq>/*.png
├── val_sharp/<seq>/*.png
├── val_mask/<seq>/blind_pixel_coords.csv
├── test_blur/<seq>/*.png
├── test_sharp/<seq>/*.png
└── test_mask/<seq>/blind_pixel_coords.csv

data_block_v1/
├── train_blur/<seq>/*.png
├── train_sharp/<seq>/*.png
├── train_mask/<seq>/blind_pixel_coords.csv
├── val_blur/<seq>/*.png
├── val_sharp/<seq>/*.png
├── val_mask/<seq>/blind_pixel_coords.csv
├── test_blur/<seq>/*.png
├── test_sharp/<seq>/*.png
├── test_mask/<seq>/blind_pixel_coords.csv
└── test_severity/Q06|Q12|Q18|Q30/{test_blur,test_mask}/<seq>/*.png
```

Images are single-channel grayscale PNGs. Each sequence must contain at least
five consecutive frames. The blind-pixel mask CSV uses:

```csv
x,y
120,45
121,45
```



### Download and Extraction

Download both datasets from [Release v1.0.0](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v1.0.0).

Place the two archives and `SHA256SUMS.txt` in the root directory of the MTRC-Net repository.

Verify file integrity:

```bash
sha256sum -c SHA256SUMS.txt
```

Extract the datasets:

```bash
tar -xzf MTRC-General-v1.tar.gz
tar -xzf MTRC-Block-v1.tar.gz
```

The archives will automatically create the `data/` and `data_block_v1/` directories required by the provided configurations.


### Directory initialization after cloning

Empty directories are not tracked by Git, so a fresh clone does not contain
`data/`, `data_block_v1/`, or `results/`. The dataset archives create `data/`
and `data_block_v1/` when extracted. Create the checkpoint directory before
downloading model weights:

```bash
mkdir -p results
```

For a source-only or custom-data setup, initialize all default directories:

```bash
mkdir -p data data_block_v1 results
```

### Data Generation

The simulated datasets can also be regenerated from sharp sequences with the
scripts under `simulation/`:

```shell
# 1) General dataset: dry-run first to inspect the plan; --apply copies sharp
#    frames and synthesizes blur/mask data under ./data/{train,val,test}_{sharp,blur,mask}.
python simulation/add_new_dataset.py --src /path/to/raw_sequences --dataset-root ./data --dry-run
python simulation/add_new_dataset.py --src /path/to/raw_sequences --dataset-root ./data --apply

# 2) Single-sequence general simulation from an existing sharp folder.
python simulation/fangzhen_adaptive.py --data-root ./data --split test --seq 006

# 3) Block-v1 dataset (Q06/Q12/Q18/Q30 nested severity levels) from ./data.
python simulation/add_block_macrocompact_dataset.py \
    --dataset-root ./data_block_v1 --formal-approved --severity --src-root ./data
```

Raw source sequences should be grayscale frames (640×512, or padded to 640×512
by `add_new_dataset.py`). Generated data are written under the selected
`dataset-root` and are ignored by Git.


## Model Checkpoints

> **Final Block AUX-Q E10 note:** the authoritative final checkpoint is SHA256 `10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a` (external sealed path documented in [Final Block AUX-Q E10 Mixed-Precision Release](#final-block-aux-q-e10-mixed-precision-release-december-28-2026)). The v1.0.0 release checkpoints below correspond to the historical EXP-06C/J-STARS release and are retained for provenance.

Four pretrained model checkpoints are available in [GitHub Release v1.0.0](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v1.0.0).

| Checkpoint | Description | Download |
|---|---|---|
| `stage1_model.pt` | Pretrained IMAN motion alignment model | [Download](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/stage1_model.pt) |
| `stage2_model.pt` | Res-only weights extracted from the final model for Spatial Res baseline evaluation | [Download](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/stage2_model.pt) |
| `stage3_init.pt` | Full-model initialization from the legacy Block-v1 recipe E10 | [Download](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/stage3_init.pt) |
| `stage3_model.pt` | Final MTRC-Net checkpoint for inference and evaluation | [Download](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/stage3_model.pt) |

### Setup

Create the checkpoint directory first (empty directories are not tracked by
Git):

```bash
mkdir -p results
```

Download the checkpoints and place them in the `results/` directory:

```text
results/
├── stage1_model.pt
├── stage2_model.pt
├── stage3_init.pt
└── stage3_model.pt
```

Download [SHA256SUMS-models.txt](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/SHA256SUMS-models.txt) into the same directory and verify the files:

```bash
cd results
sha256sum -c SHA256SUMS-models.txt
cd ..
```

### Checkpoint Usage

- **Final inference and evaluation:** Use `stage3_model.pt`. The provided evaluation pipeline also loads `stage1_model.pt` and `stage3_init.pt`.
- **Spatial Res baseline:** `stage2_model.pt` contains the extracted spatial reconstruction weights. It is not an independently trained Stage-2 checkpoint.
- **Stage-3 training:** Use `stage3_init.pt` as initialization and `stage1_model.pt` for IMAN weights.
- **Training from scratch:** Run Stage-1 and Stage-2 first, then initialize Stage-3 from your own Stage-2 checkpoint using the configuration instructions below.

**Checkpoint provenance:** The released checkpoints do not represent a strictly sequential three-stage training history. In particular, `stage3_init.pt` originates from the legacy Block-v1 training recipe, while `stage2_model.pt` contains Res-only weights extracted from the final model.

### Verification

The final MTRC-Net model was verified on 461 Q30 test frames using newly generated predictions. The pooled full-image PSNR was **32.840 dB**, consistent with the reported results.
Note that `evaluation/evaluate.py` reports the mean per-image PSNR, whereas the reported Q30 full-image PSNR of 32.840 dB is calculated using pooled squared errors over all evaluated pixels.

The numerical tables below present the reported manuscript results. The checkpoint verification described above specifically establishes reproducibility of the final MTRC-Net result on Q30 and should not be interpreted as verification of every historical experiment or baseline using the released checkpoints. In particular, the historical General and Spatial Res rows in the tables below are reported manuscript results, and the released checkpoints do not reproduce every one of them; `stage2_model.pt` is a Res-only extraction from `stage3_model.pt`, not the historical Spatial Res checkpoint.

## Training

The three cfgs read `[training] pipeline_stage = 1/2/3` from `main.py`:

```shell
python main.py --train --config_path ./stage1.cfg
python main.py --train --config_path ./stage2.cfg
python main.py --train --config_path ./stage3.cfg
```

Training configuration:

| Stage | Target | Patch size | Epochs |
|---|---|---:|---:|
| 1 | IMAN motion alignment | 320 x 320 | 400 |
| 2 | Res + IBPD | 128 x 128 | 600 |
| 3 | TRCM | 224 x 224 | 10 |

Edit `[training] dataset_path` in the cfgs to use another dataset. The **paper's Stage-3 configuration** uses `results/stage3_init.pt` as its initialization. If you train Stage-1 and Stage-2 yourself, update the Stage-3 initialization fields before running Stage-3; the default configuration does not automatically pick up your newly trained Stage-2 checkpoint.

Training outputs:

```text
results/stage1_train/model_stage1/
results/stage2_train/model_stage2/
results/stage3_train/model_stage2/
```

## Inference

Run inference with one command:

```shell
python main.py --infer --config_path ./stage3.cfg
```

All inference settings are configured in `[inference]` in `stage3.cfg`:

| Key | Meaning |
|---|---|
| `checkpoint` | Checkpoint used for inference |
| `precision_mode` | `original_fp32`, `fast_fp32`, or `fast_mixed`; shipped default for inference is `fast_mixed` |
| `input_image` | Single image path; leave empty for a sequence |
| `input_dir` | Sequence root, one subdirectory per sequence |
| `output_dir` | Output root |
| `model` | `mtrc` |
| `mode` | `adjacent` or `repeat` |
| `tile` | Tile size |
| `overlap` | Tile overlap |
| `full_frame` | `True` to disable tiling |

Set `input_image` for a single image, or leave it empty and set `input_dir` for
a sequence. Single-image inference writes the restored image and a
`_restored_detect.png` mask; sequence inference writes restored frames,
detection maps, and side-by-side comparisons.

The shipped `stage3.cfg` sets `[inference] precision_mode = fast_mixed` (the
verified selective-FP16 C3 path). `fast_fp32` is the verified B1 fast path and
`original_fp32` uses the original full-precision forward. `inference/infer_single.py`
and `inference/infer_ceshi.py` also accept
`--precision_mode {original_fp32,fast_fp32,fast_mixed}` to override the
configuration value. The optimized modes require a CUDA device and
`paper_fill`-style MTRCNet; on CPU or unsupported models/environments they
print an explicit warning and fall back to `original_fp32`.


For batch test-set inference, `evaluation/infer_blockv1_test_images.py` also
supports the optional `--precision_mode {original_fp32,fast_fp32,fast_mixed}`
argument (default `original_fp32`). `fast_fp32` is the B1 fast path and
`fast_mixed` is the verified selective-FP16 C3 path, both implemented in
`inference/mtrc_inference.py`.

### Inference Efficiency (Legacy EXP-06C J-STARS release)

> The table and numbers in this subsection are historical EXP-06C release values (`fast_mixed` C3, Q30 32.840 dB). The final Block AUX-Q E10 mixed-precision release uses locked `C1_FP16_TRUNK` (Q30 33.200185 dB; 2318.5 ms vs Original FP32 3572.7 ms; 11626 MiB peak allocated) as documented in [Final Block AUX-Q E10 Mixed-Precision Release](#final-block-aux-q-e10-mixed-precision-release-december-28-2026).

The three inference modes trade implementation cost against numerical fidelity:

- `original_fp32` is the original full-precision forward path and the default for formal evaluation.
- `fast_fp32` is the optimized FP32 inference path (B1), preserving FP32 arithmetic.
- `fast_mixed` is the selective mixed-precision path (C3) and the default for practical inference.

The values below are from the archived EXP-06-Final formal report, measured with an NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPU using five-frame input at 512×640 resolution (batch size 1):

| Inference mode | Time per output frame | Peak allocated GPU memory |
|---|---:|---:|
| Original FP32 (`original_fp32`) | 2.312 s | 19.29 GiB |
| Fast FP32 (`fast_fp32`, B1) | 1.756 s | 19.36 GiB |
| Selective mixed precision (`fast_mixed`, C3) | 1.118 s | 11.16 GiB |

Compared with the original FP32 implementation, selective mixed-precision inference reduces runtime by approximately 51.6% and peak allocated GPU memory by 42.2%. Compared with the optimized FP32 path (B1), it further reduces runtime by 36.3% and peak allocated GPU memory by 42.4%, with a pooled full-image PSNR reduction of only 0.000572 dB (from 32.840157 dB to 32.839585 dB) over 461 Q30 test frames.

Actual runtime and memory consumption depend on the hardware, image resolution, batch size, and software environment.

## Evaluation

Generate the Stage-3 outputs and compute the metrics in one command:

```shell
python main.py --evaluate --config_path ./stage3.cfg
```

All paths are configured in `[evaluation]` in `stage3.cfg`:

| Key | Meaning |
|---|---|
| `checkpoint` | Checkpoint used for inference |
| `precision_mode` | Evaluation-compatible inference mode; shipped default is `original_fp32` to keep the formal evaluation protocol unchanged |
| `data_root` | Dataset root, default `./data_block_v1` |
| `output_dir` | Restored images |
| `gt_dir` | Ground-truth sharp images |
| `input_dir` | Input blurred images |
| `mask_dir` | Blind-pixel masks |
| `save_dir` | CSV metrics |
| `threshold` | Full-image operable-pixel threshold |
| `blind_thresholds` | Blind operable-pixel thresholds |

If restored PNGs already exist in `output_dir`, inference is skipped and only metrics are computed. **Check that the existing predictions belong to the intended model and test set.** To regenerate predictions, first move or clear that output directory after backing up any needed results.

The training-side test loop is also available:

```shell
python main.py --test --config_path ./stage3.cfg
```

## Detailed Results

> **Historical v1.0.0 / EXP-06C manuscript tables.** The tables in this section are preserved for provenance and are not the final Block AUX-Q E10 results. Authoritative final tables (General, Block four-severity, Q30 regions/fusion/ablations, IBPD, complexity) are exported in `/root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02/` and summarized in `docs/MIXED_PRECISION_AUX_Q_FINAL_REPORT.md`.

### General blind-pixel dataset

| Model | PSNR (dB) | SSIM | Blind MAE | Blind RMSE | Blind PSNR (dB) | OR@5 (%) | OR@10 (%) | OR@20 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Input | 17.690 | 0.5815 | 123.866 | 146.616 | 4.807 | 3.11 | 5.81 | 8.85 |
| Threshold-Median | 17.870 | 0.5968 | 108.682 | 137.497 | 5.365 | 13.27 | 16.17 | 18.87 |
| Gu | 19.782 | 0.7363 | 82.924 | 113.305 | 7.046 | 22.00 | 27.12 | 31.15 |
| SwinIR | 34.855 | 0.9857 | 6.010 | 21.555 | 21.460 | 85.57 | 90.31 | 94.05 |
| NAFNet | 34.922 | 0.9925 | 5.902 | 21.166 | 21.618 | 85.28 | 89.59 | 92.76 |
| AACNet | 35.591 | 0.9536 | 9.972 | 21.905 | 21.320 | 57.74 | 65.75 | 90.80 |
| LaMa | 31.519 | 0.9748 | 11.321 | 28.713 | 18.969 | 57.19 | 81.61 | 88.65 |
| MPRNet | 36.136 | 0.9947 | 4.766 | 19.876 | 22.164 | 89.17 | 92.53 | 95.33 |
| Spatial Res | 41.967 | 0.9968 | 2.224 | 9.343 | 28.722 | 92.30 | 94.88 | 97.00 |
| **MTRC-Net** | **42.806** | **0.9976** | **1.973** | **8.825** | **29.217** | **92.96** | **95.59** | **97.53** |

### Large contiguous blind-pixel dataset

Full-image PSNR (dB):

| Model | Q06 | Q12 | Q18 | Q30 |
|---|---:|---:|---:|---:|
| Input | 27.368 | 24.351 | 22.443 | 20.101 |
| SwinIR | 36.124 | 33.105 | 30.783 | 28.324 |
| NAFNet | 34.703 | 31.592 | 29.102 | 26.152 |
| AACNet | 35.337 | 32.236 | 29.618 | 27.129 |
| LaMa | 35.806 | 32.661 | 30.034 | 27.686 |
| MPRNet | 34.105 | 30.910 | 28.512 | 25.930 |
| Spatial Res | 36.360 | 33.310 | 30.980 | 29.380 |
| **MTRC-Net** | **39.856** | **36.709** | **34.712** | **32.840** |

Regional PSNR under Q30 (dB):

| Model | Interior | Depth 2–4 | Depth 4–6 | Depth ≥ 6 | Boundary |
|---|---:|---:|---:|---:|---:|
| Input | 5.286 | 5.220 | 5.306 | 5.352 | 5.242 |
| SwinIR | 12.418 | 18.247 | 14.131 | 9.076 | 24.867 |
| NAFNet | 10.181 | 13.467 | 10.201 | 8.029 | 21.220 |
| AACNet | 10.307 | 14.877 | 10.039 | 7.930 | 23.211 |
| LaMa | 13.421 | 13.072 | 13.317 | 13.980 | 10.964 |
| MPRNet | 9.959 | 16.089 | 10.740 | 6.852 | 24.765 |
| Spatial Res | 13.951 | 18.397 | 14.213 | 11.357 | 24.986 |
| **MTRC-Net** | **17.166** | **20.651** | **17.295** | **14.895** | **26.147** |

### Ablation: motion alignment

| Model | PSNR | Interior | Depth 2–4 | Depth 4–6 | Depth ≥ 6 | Boundary |
|---|---:|---:|---:|---:|---:|---:|
| Spatial Res | 29.380 | 13.951 | 18.397 | 14.213 | 11.357 | 24.986 |
| Without Motion Alignment | 28.684 | 13.059 | 17.782 | 13.522 | 10.328 | 24.613 |
| **MTRC-Net** | **32.840** | **17.166** | **20.651** | **17.295** | **14.895** | **26.147** |

### Blind-pixel detection

| Dataset | Precision (%) | Recall (%) | F1-score (%) |
|---|---:|---:|---:|
| General | 94.70 | 99.70 | 97.14 |
| Q30 | 97.04 | 99.29 | 98.15 |

### Real infrared images

| Method | R5 (%) | R10 (%) | R20 (%) | R30 (%) | R50 (%) | LocalStd |
|---|---:|---:|---:|---:|---:|---:|
| Input | 18.027 | 10.561 | 5.314 | 3.070 | 1.412 | 10.239 |
| Threshold-Median | 17.426 | 10.124 | 4.987 | 2.846 | 1.253 | 9.832 |
| Gu | 16.982 | 9.763 | 4.623 | 2.597 | 1.082 | 9.314 |
| LaMa | 15.864 | 9.127 | 4.186 | 1.953 | 0.674 | 8.416 |
| SwinIR | 16.173 | 9.218 | 4.132 | 1.946 | 0.592 | 8.297 |
| NAFNet | 16.662 | 9.443 | 4.243 | 2.053 | 0.583 | 8.329 |
| AACNet | 15.592 | 8.976 | 4.084 | 1.864 | 0.547 | 8.183 |
| MPRNet | 15.238 | 8.714 | 3.956 | 1.782 | 0.512 | 8.046 |
| Spatial Res | 12.486 | 6.873 | 3.127 | 1.394 | 0.386 | 7.742 |
| **MTRC-Net** | **11.637** | **6.284** | **2.784** | **1.218** | **0.329** | **7.619** |

## Using Your Own Dataset

Set `[training] dataset_path` in the three cfgs to a dataset with the same
`*_blur` / `*_sharp` / `*_mask` layout. A missing sharp frame in `train` or
`val` is replaced by zeros, so check the dataset before training.

For a new dataset, initialize Stage-3 from your own Stage-2 checkpoint instead
of the paper-specific `stage3_init.pt`:

```ini
[training]
stage1_pretrained_checkpoint = ./results/stage1_train/model_stage1/model_best_alignment.pt
resume_from                  = ./results/stage2_train/model_stage2/model_best_res_blindpsnr.pt
allow_restoration_partial_load = True
restoration_partial_load_allow = trc_head.
save_dir                     = ./results/stage3_train
```
This procedure uses a checkpoint obtained from a new Stage-2 training run, rather than the released `stage2_model.pt`, which contains Res-only weights extracted from the final model. Check checkpoint compatibility and the required partial-loading settings before starting Stage-3 training.

## FAQ and Notes


**Where can I download the datasets?**

Both the General and Block-v1 datasets are available in [GitHub Release v1.0.0](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v1.0.0). Download the corresponding archives and follow the instructions in [Data Preparation](#data-preparation).


**Are pretrained model checkpoints available?**

Yes. All four checkpoints are available in [GitHub Release v1.0.0](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v1.0.0). For final inference and evaluation, follow the instructions in [Model Checkpoints](#model-checkpoints).

**Why is `stage2_model.pt` not used to initialize the paper-specific Stage-3 model?**

`stage2_model.pt` contains Res-only weights extracted from the final MTRC-Net checkpoint for baseline evaluation. The paper's Stage-3 training uses the separate `stage3_init.pt`, which originates from the legacy Block-v1 recipe. For training on a new dataset, initialize Stage-3 from your own Stage-2 checkpoint as described in [Using Your Own Dataset](#using-your-own-dataset).

**Why does evaluation sometimes skip inference?**  
The unified evaluation command reuses PNGs already present in the configured `output_dir`. Verify their provenance before comparing metrics or move them aside to regenerate results.

**Can a single infrared image be processed?**  
Yes. Configure `input_image` in `stage3.cfg`, and use `--infer`. Sequence processing is also supported through `input_dir` and the corresponding `mode` setting. See [Inference](#inference).

## Citation

The MTRC-Net manuscript has been submitted to the IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (J-STARS).

**Title:** MTRC-Net: Motion-Guided Temporal Residual Compensation Network for Large Contiguous Blind-Pixel Restoration in Infrared Images

**Authors:** Tiantian Qin, Zifei Yu, Haixin Jiang, Dandan Li, and Peng Rao.

A formal BibTeX citation will be provided when publication information becomes available.

If you use this repository or its datasets in your research, please acknowledge the MTRC-Net project and link to the [official repository](https://github.com/qintiantian25-coder/MTRC-Net).

## Acknowledgments

This implementation builds upon [FMA-Net](https://github.com/KAIST-VICLab/FMA-Net). We acknowledge the authors of that project and retain the relevant copyright notice for FMA-Net-derived code.

## License

The repository contains an [MIT license](LICENSE). The original FMA-Net copyright notice is retained; please review the license and any upstream dependencies before redistributing modified code.
