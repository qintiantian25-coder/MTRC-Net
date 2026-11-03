<h2 align="center">
  MTRC-Net: Motion-Guided Temporal Residual Compensation Network for Large Contiguous Blind-Pixel Restoration in Infrared Images
</h2>

MTRC-Net restores blind pixels in infrared image sequences with a spatial
reconstruction branch (Res), an inter-frame motion alignment network (IMAN), a
temporal residual compensation module (TRCM), and an independent blind-pixel
detector (IBPD).

## 1. Quick start

### Clone

```shell
git clone https://github.com/qintiantian25-coder/MTRC-Net.git
cd MTRC-Net
```

### Setup

```shell
conda create -n mtrc python=3.11
conda activate mtrc
pip install -r requirements.txt
```

### Download

Datasets and pretrained checkpoints will be made available through GitHub
Releases:

```text
https://github.com/qintiantian25-coder/MTRC-Net/releases
```

Until they are uploaded, place local files as described below. The repository
does not track the datasets or `.pt` checkpoints.

## 2. Data Preparation

The general dataset covers seven blind-pixel patterns: scattered, linear,
circular bright spots, localized irregular clusters, large contiguous clusters,
cross-shaped clusters, and flickering pixels. The large-block dataset contains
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

Place the released checkpoints under `results/`:

```shell
results/
├── stage1_model.pt
├── stage2_model.pt
├── stage3_init.pt
└── stage3_model.pt
```

| Checkpoint | Role | Used by |
|---|---|---|
| `stage1_model.pt` | Stage-1 IMAN | Stage-2 initialization and Stage-3 evaluation |
| `stage2_model.pt` | Stage-2 Spatial Res | Independent spatial baseline |
| `stage3_init.pt` | Stage-3 initialization | Exact reproduction of released Stage-3 training |
| `stage3_model.pt` | Final MTRC-Net | Evaluation and inference |

Checkpoint usage:

- Evaluation and inference: use `stage3_model.pt`.
- Reproduce the released Stage-3 training: use `stage3_init.pt` as the
  initialization and keep `stage1_model.pt` available for IMAN weights.
- Train Stage-3 on a new dataset: use your own Stage-2 checkpoint with
  `allow_restoration_partial_load = True` and
  `restoration_partial_load_allow = trc_head.`.
- Train from scratch: run Stage-1, Stage-2, and Stage-3 in order.
- `stage2_model.pt` is an independent Spatial Res checkpoint and is not the
  initialization of the released `stage3_model.pt`.

## 3. Training

The three cfgs read `[training] pipeline_stage = 1/2/3` from `main.py`:

```shell
python main.py --train --config_path ./stage1.cfg
python main.py --train --config_path ./stage2.cfg
python main.py --train --config_path ./stage3.cfg
```

Training settings used in the paper:

| Stage | Target | Patch size | Epochs |
|---|---|---:|---:|
| 1 | IMAN motion alignment | 320 x 320 | 400 |
| 2 | Res + IBPD | 128 x 128 | 600 |
| 3 | TRCM | 224 x 224 | 10 |

Edit `[training] dataset_path` in the cfgs to use another dataset. The released
Stage-3 model uses `results/stage3_init.pt` as its initialization; running the
full chain from scratch produces a new model.

Training outputs:

```text
results/stage1_train/model_stage1/
results/stage2_train/model_stage2/
results/stage3_train/model_stage2/
```

## 4. Testing and Evaluation

Generate the Stage-3 outputs and compute the metrics in one command:

```shell
python main.py --evaluate --config_path ./stage3.cfg
```

All paths are configured in `[evaluation]` in `stage3.cfg`:

| Key | Meaning |
|---|---|
| `checkpoint` | Checkpoint used for inference |
| `data_root` | Dataset root, default `./data_block_v1` |
| `output_dir` | Restored images |
| `gt_dir` | Ground-truth sharp images |
| `input_dir` | Input blurred images |
| `mask_dir` | Blind-pixel masks |
| `save_dir` | CSV metrics |
| `threshold` | Full-image operable-pixel threshold |
| `blind_thresholds` | Blind operable-pixel thresholds |

If the restored images already exist in `output_dir`, inference is skipped and
only the metrics are computed. To force regeneration, remove `output_dir`
first.

The training-side test loop is also available:

```shell
python main.py --test --config_path ./stage3.cfg
```

## 5. Inference

Run inference with one command:

```shell
python main.py --infer --config_path ./stage3.cfg
```

All inference settings are configured in `[inference]` in `stage3.cfg`:

| Key | Meaning |
|---|---|
| `checkpoint` | Checkpoint used for inference |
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

## 6. Experimental Results

### 6.1 General blind-pixel dataset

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

### 6.2 Large contiguous blind-pixel dataset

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

| Model | Interior | Depth 2-4 | Depth 4-6 | Depth >= 6 | Boundary |
|---|---:|---:|---:|---:|---:|
| Input | 5.286 | 5.220 | 5.306 | 5.352 | 5.242 |
| SwinIR | 12.418 | 18.247 | 14.131 | 9.076 | 24.867 |
| NAFNet | 10.181 | 13.467 | 10.201 | 8.029 | 21.220 |
| AACNet | 10.307 | 14.877 | 10.039 | 7.930 | 23.211 |
| LaMa | 13.421 | 13.072 | 13.317 | 13.980 | 10.964 |
| MPRNet | 9.959 | 16.089 | 10.740 | 6.852 | 24.765 |
| Spatial Res | 13.951 | 18.397 | 14.213 | 11.357 | 24.986 |
| **MTRC-Net** | **17.166** | **20.651** | **17.295** | **14.895** | **26.147** |

### 6.3 Ablation

| Model | PSNR | Interior | Depth 2-4 | Depth 4-6 | Depth >= 6 | Boundary |
|---|---:|---:|---:|---:|---:|---:|
| Spatial Res | 29.380 | 13.951 | 18.397 | 14.213 | 11.357 | 24.986 |
| Without Motion Alignment | 28.684 | 13.059 | 17.782 | 13.522 | 10.328 | 24.613 |
| **MTRC-Net** | **32.840** | **17.166** | **20.651** | **17.295** | **14.895** | **26.147** |

### 6.4 Blind-pixel detection

| Dataset | Precision (%) | Recall (%) | F1-score (%) |
|---|---:|---:|---:|
| General | 94.70 | 99.70 | 97.14 |
| Q30 | 97.04 | 99.29 | 98.15 |

### 6.5 Real infrared images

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

## 7. Using your own dataset

Set `[training] dataset_path` in the three cfgs to a dataset with the same
`*_blur` / `*_sharp` / `*_mask` layout. A missing sharp frame in `train` or
`val` is replaced by zeros, so check the dataset before training.

For a new dataset, initialize Stage-3 from your own Stage-2 checkpoint instead
of the released `stage3_init.pt`:

```ini
[training]
stage1_pretrained_checkpoint = ./results/stage1_train/model_stage1/model_best_alignment.pt
resume_from                  = ./results/stage2_train/model_stage2/model_best_res_blindpsnr.pt
allow_restoration_partial_load = True
restoration_partial_load_allow = trc_head.
save_dir                     = ./results/stage3_train
```

The Stage-2 checkpoint contains Res + IBPD; the only missing Stage-3 tensor
group is `trc_head`.

## 8. Citation

The paper is currently under review. The author list and publication details
will be updated when they are finalized.

```latex
@article{MTRC-Net,
  title={MTRC-Net: Motion-Guided Temporal Residual Compensation Network for Large Contiguous Blind-Pixel Restoration in Infrared Images},
  author={Qin, Tiantian and others},
  year={2026},
  note={Manuscript under review}
}
```

## 9. Acknowledgement

Our work is built upon [FMA-Net](https://github.com/KAIST-VICLab/FMA-Net).

## 10. License

This project is released under the MIT License. See `LICENSE`. The copyright
notice for FMA-Net-derived portions is retained in that file.
