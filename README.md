# MTRC-Net AUX-Q v2.0.0

Official public release of **MTRC-Net** (*Motion-Guided Temporal Residual Compensation Network for Large Contiguous Blind-Pixel Restoration in Infrared Images*), upgraded to the final **Block-v1 AUX-Q E10** model with the locked **`C1_FP16_TRUNK`** mixed-precision inference policy.

- Repository: https://github.com/qintiantian25-coder/MTRC-Net
- Version: **v2.0.0** (`VERSION`)
- Default inference entry: **`infer_auxq.py`** with default policy **`C1_FP16_TRUNK`**
- Final Block AUX-Q E10 checkpoint SHA256: `10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a`
- Sanitized inference/training config snapshot: `configs/final_block_aux_q_inference.cfg` (SHA256 `ea5e2360e578b988874b528e6b8f785ca212f8af49352596f533e7872da7ec9d`)
- Model: 9,958,678 parameters (3,546,187 trainable; TRCM head 35,905; `aux_proj` 10,368), stored in FP32.

## What is included

- Final Block-v1 AUX-Q E10 network code and `paper_fill` fusion;
- Public inference entry `infer_auxq.py` and the locked `C1_FP16_TRUNK` policy implementation;
- Training code (`training/`, `ipt_experiments/stage3.py`, `ipt_experiments/training.py`, `ipt_experiments/telemetry.py`);
- Evaluation code (`evaluation/evaluate.py`, `evaluation/evaluate_blockv1.py`);
- Dataset and batch loaders (`ipt_experiments/data.py`, `ipt_experiments/manifest.py`);
- Sanitized configuration snapshot, pinned environment dependencies (`requirements.txt`), release metadata and verification checksums.

Weights and datasets are **not** stored in Git. Internal research reports, legacy experiment runners, external comparison-model adapters and author-side private paths are not included in this public release.

## Installation

Requirements: Python 3.11 and a CUDA GPU. The validated environment used Python 3.11.15, PyTorch `2.10.0+cu128` (CUDA 12.8), NumPy 2.3.5, OpenCV 4.13.0.92, einops 0.7.0, Pillow 12.0.0, PyWavelets 1.9.0 and pytorch-wavelets 1.3.0.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Checkpoint download and verification

Download the final Block AUX-Q E10 checkpoint from **GitHub Release v2.0.0**:

```bash
mkdir -p checkpoints
curl -L -o checkpoints/mtrc_net_aux_q_e10_v2.0.0.pt \
  https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v2.0.0/mtrc_net_aux_q_e10_v2.0.0.pt
(cd checkpoints && sha256sum -c ../CHECKPOINT_SHA256SUMS.txt)
# Expected SHA256: 10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a
```

`CHECKPOINT_SHA256SUMS.txt` uses the asset filename `mtrc_net_aux_q_e10_v2.0.0.pt`. See [docs/WEIGHTS_USAGE.md](docs/WEIGHTS_USAGE.md) for checkpoint structure, policy details and the distinction from the separate General AUX-Q E18 model.

**Do not substitute the General AUX-Q E18 checkpoint** (SHA256 `a8bd882e789584de467fb7faef529cc03633fd3dc2fc1d061bf993bddaebdc03`) for the Block-v1 AUX-Q E10 checkpoint. They use different training datasets/protocols and are not interchangeable; the General checkpoint is not part of this release.

## Quick inference

`infer_auxq.py` accepts five grayscale frames in temporal order (`T-2, T-1, T0, T+1, T+2`; `T0` is the center frame), verifies the checkpoint and config SHA256, and runs `C1_FP16_TRUNK` by default. The validated input size is 512×640 full-frame, batch 1, without tiling.

```bash
python infer_auxq.py \
  --checkpoint checkpoints/mtrc_net_aux_q_e10_v2.0.0.pt \
  --config configs/final_block_aux_q_inference.cfg \
  --inputs frame_t-2.png frame_t-1.png frame_t0.png frame_t+1.png frame_t+2.png \
  --output result.npy
# default policy: C1_FP16_TRUNK; optional reference policies: original_fp32 | FP32_FAST
```

`--output result.npy` saves float32 `Y_final` in `[0,1]`; any other suffix writes a uint8 PNG (`round(clip(Y_final,0,1)*255)`). Model/config/path overrides use the CLI options above or environment variables `MTRC_AUXQ_CONFIG` / `MTRC_AUXQ_CHECKPOINT`; no author-side absolute paths are required.

Policy notes:
- **`C1_FP16_TRUNK` (default, locked final):** FP16 autocast only on the pre-registered IMAN/MGDF trunk scope; Spatial Res, IBPD probability head, `f_conv2/f_conv3`, photometric/nonlinear ops, outer warps, D/V/Q construction, `trc_head`/`aux_proj`, masks and final fusion remain FP32. Weights/buffers are stored and loaded as FP32.
- **`FP32_FAST`:** source-audited dead-branch elimination under `paper_fill`, all active arithmetic FP32; bitwise equal to `original_fp32` on the 316 validation centers.
- **`original_fp32`:** untouched original FP32 forward path.

## Final sealed results (summary)

- **316-center Block-v1 validation:** `C1_FP16_TRUNK` passed all gates; Full pooled PSNR `33.034434 dB` vs original FP32 `33.034635 dB`; worst single-frame drop `0.025784 dB`; `Y_Res` bitwise equal; IBPD mask changes 0.
- **Q30 461-center Test (locked C1):** Full pooled PSNR `33.200185 dB` vs sealed FP32 `33.199657 dB`; all eight pooled regions within gates; worst single-frame drop `0.031357 dB`; `Y_Res` bitwise equal to archived Spatial Res; `B_pred`/`M_b` changed pixels 0/0.
- **Unified complexity (30 fixed Q30 windows):** Original FP32 `3572.746 ms / 19786.8 MiB`; FP32-FAST `3059.052 ms / 19855.7 MiB`; locked C1 `2318.501 ms / 11626.1 MiB` (1.541× faster and 41.24% lower peak allocated memory than original FP32). Supported FLOPs count conv/bmm only and are not a complete theoretical cost.

Full region values, formula and reproduction steps are in [docs/PAPER_RESULTS_REPRODUCTION.md](docs/PAPER_RESULTS_REPRODUCTION.md). The sealed benchmark results are scoped to the stated Block-v1/General protocols; this release does not claim universal SOTA or real-time inference.

## Documentation and code map

- [docs/DATASET_USAGE.md](docs/DATASET_USAGE.md) — General and Block-v1 dataset formats, masks and loading.
- [docs/WEIGHTS_USAGE.md](docs/WEIGHTS_USAGE.md) — Block-v1 AUX-Q E10 vs General AUX-Q E18 checkpoints, hash and policy details.
- [docs/TRAINING.md](docs/TRAINING.md) — retained training code, configuration and protocol summary.
- [docs/PAPER_RESULTS_REPRODUCTION.md](docs/PAPER_RESULTS_REPRODUCTION.md) — inference/evaluation commands and sealed metric tables.
- [LICENSE_AND_PROVENANCE.md](LICENSE_AND_PROVENANCE.md) — upstream FMA-Net notice, provenance and pending license confirmations.

## License and provenance

This implementation builds upon [FMA-Net](https://github.com/KAIST-VICLab/FMA-Net). The upstream MIT copyright notice (`Copyright (c) 2024 KAIST-VICLab`) is retained unchanged in `LICENSE`; see `LICENSE_AND_PROVENANCE.md`. New MTRC-Net code copyright subject, model-weight release license and dataset release license still require explicit confirmation by the authors. No third-party source trees or external baseline weights are bundled.

## Citation

Tiantian Qin, Zifei Yu, Haixin Jiang, Dandan Li, and Peng Rao. *MTRC-Net: Motion-Guided Temporal Residual Compensation Network for Large Contiguous Blind-Pixel Restoration in Infrared Images.* Manuscript submitted to IEEE J-STARS (repository v2.0.0).
