# Paper results and reproduction

This document describes how to reproduce inference and the Block-v1 metric tables using the public code and the released Block-v1 AUX-Q E10 checkpoint. Datasets are not bundled; prepare them in the layout described in `docs/DATASET_USAGE.md`.

## 1. Environment and checkpoint

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128

mkdir -p checkpoints
curl -L -o checkpoints/mtrc_net_aux_q_e10_v2.0.0.pt \
  https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v2.0.0/mtrc_net_aux_q_e10_v2.0.0.pt
(cd checkpoints && sha256sum -c ../CHECKPOINT_SHA256SUMS.txt)
```

Locked identities:

| Item | Value |
|---|---|
| Block AUX-Q E10 checkpoint SHA256 | `10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a` |
| Sanitized config SHA256 | `ea5e2360e578b988874b528e6b8f785ca212f8af49352596f533e7872da7ec9d` |
| Default policy | `C1_FP16_TRUNK` |
| Parameters | 9,958,678 total / 3,546,187 trainable (head 35,905; `aux_proj` 10,368) |

The sanitized config changes only author-side deployment path strings to relative paths; architecture, loss, fusion, training protocol and inference fields are unchanged. Model computation and the `C1_FP16_TRUNK` policy are unchanged; independent acceptance reproduced the sealed C1 Q30 predictions bitwise for all 461 centers.

## 2. Single-window inference

```bash
python infer_auxq.py \
  --checkpoint checkpoints/mtrc_net_aux_q_e10_v2.0.0.pt \
  --config configs/final_block_aux_q_inference.cfg \
  --inputs frame_t-2.png frame_t-1.png frame_t0.png frame_t+1.png frame_t+2.png \
  --output result.npy
# default is C1_FP16_TRUNK; add --policy original_fp32 or --policy FP32_FAST for references
```

For batch reproduction, run each Block-v1 center's five frames (`previous_2`, `previous_1`, `input_path`, `next_1`, `next_2` from the manifest built by `ipt_experiments.manifest.build`) and save float32 `.npy` predictions under `<predictions>/<sequence>/<frame>.png.npy` (for example `001/3.png.npy`).

## 3. Block-v1 official evaluation

`evaluation/evaluate_blockv1.py` implements the exact Block-v1 pooled-region protocol:

- prediction values are unquantized float32 in `[0,1]`; error = `prediction_float32 * 255 - uint8 GT`;
- float64 SSE is accumulated over all pixels of each region across all center frames;
- pooled PSNR = `10*log10(255^2 / max(SSE/N, 1e-12))`;
- SSIM is the arithmetic mean over frames of uint8-rounded SSIM;
- regions: Full, Blind, Interior, Depth 2–4/4–6/≥6, Boundary, Non-blind, using GT blind masks offline only.

```bash
python evaluation/evaluate_blockv1.py \
  --dataset-root ./data_block_v1 \
  --severity Q30 \
  --predictions /path/to/float_npy_predictions \
  --output q30_metrics.json
```

## 4. Sealed Q30 461-center results

| Region | FP32 reference (dB) | Locked C1_FP16_TRUNK (dB) |
|---|---:|---:|
| Full | 33.199657 | 33.200185 |
| Blind | 18.470602 | 18.471126 |
| Interior | 17.515549 | 17.516056 |
| Depth 2–4 | 20.927164 | 20.927967 |
| Depth 4–6 | 17.477451 | 17.478602 |
| Depth ≥ 6 | 15.349931 | 15.350012 |
| Boundary | 26.773140 | 26.774168 |
| Non-blind | 53.701071 | 53.702121 |
| SSIM mean | 0.98474644 | 0.98474638 |

Sealed C1 test gates: all passed; worst single-frame Full drop 0.031357 dB; `Y_Res` bitwise equal to archived Spatial Res on 461/461 centers; `B_pred`/`M_b` changed pixels 0/0.

## 5. Validation, FP32-FAST and complexity

- 316-center Block-v1 validation: original FP32 Full `33.034635 dB`; `FP32_FAST` bitwise equal; `C1_FP16_TRUNK` Full `33.034434 dB` (drop 0.000201 dB), worst single-frame drop 0.025784 dB, SSIM drop 1.53e-6, `Y_Res` bitwise equal, mask changes 0. Rejected candidates C2/C3 failed the worst-frame gate and are not exposed by the public entry.
- Unified complexity (30 fixed Q30 windows, 512×640, batch 1, warmup 10, repeat 3, synchronized end-to-end including H2D/clamp+uint8/sync):

| Policy | E2E mean (ms) | Peak allocated (MiB) | Supported conv/bmm FLOPs (G) |
|---|---:|---:|---:|
| Original FP32 | 3572.746 | 19786.8 | 32076.73 |
| FP32-FAST | 3059.052 | 19855.7 | 26827.72 |
| Locked C1_FP16_TRUNK | 2318.501 | 11626.1 | 26827.72 |

Supported FLOPs count conv/bmm only via `FlopCounterMode`; grid_sample/unfold/probability interpolation/normalization/elementwise operations are not counted, and lower precision does not reduce counted MACs.

## 6. Protocol scope

The reported results are for the final Block-v1 AUX-Q E10 model and the `paper_fill` fusion under the stated Block-v1 protocol. The separate General AUX-Q E18 model (checkpoint SHA256 `a8bd882e789584de467fb7faef529cc03633fd3dc2fc1d061bf993bddaebdc03`) is not part of this release and must not be mixed with Block-v1 results or substituted for the Block-v1 checkpoint.
