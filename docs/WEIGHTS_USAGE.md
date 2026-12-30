# Model weights usage

## Block-v1 AUX-Q E10 (this release)

- **Checkpoint asset:** `mtrc_net_aux_q_e10_v2.0.0.pt` (not stored in Git; attached to GitHub Release v2.0.0)
- **SHA256:** `10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a`
- **Parameters:** 9,958,678 total; 3,546,187 trainable when built for training; TRCM head 35,905; `aux_proj` 10,368.
- **Storage/inference precision:** weights and buffers are stored and loaded as FP32.
- **Default inference policy:** `C1_FP16_TRUNK` (locked final policy). Inside the IMAN/MGDF trunk only the pre-registered autocast scope uses FP16; Spatial Res, IBPD probability head, `f_conv2/f_conv3`, photometric/nonlinear operations, outer warps, D/V/Q construction, `trc_head`/`aux_proj`, binary masks and final fusion remain FP32.
- **Fusion:** `paper_fill`: `M_b = Fill(1[IBPD >= 0.5])` (enclosed-hole filling only), `Y_final = clip(Y_Res + M_b * Delta_T, 0, 1)`.
- **Input:** five grayscale frames T-2..T+2, 512×640 full-frame, batch 1; center frame T0 is restored.

Download and verify:

```bash
mkdir -p checkpoints
curl -L -o checkpoints/mtrc_net_aux_q_e10_v2.0.0.pt \
  https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v2.0.0/mtrc_net_aux_q_e10_v2.0.0.pt
(cd checkpoints && sha256sum -c ../CHECKPOINT_SHA256SUMS.txt)
```

Alternatively point `infer_auxq.py --checkpoint` at a local copy, or set `MTRC_AUXQ_CHECKPOINT`.

The checkpoint contains `model_D_state_dict` and `model_R_state_dict` (plus optimizer/scheduler/RNG metadata as saved during training). `infer_auxq.py` and `auxq_mixed_precision.core.load_final_model` verify the checkpoint SHA256, model flags, parameter budgets, FP32 parameter/buffer dtypes and frozen-model identity hashes before inference.

## General AUX-Q E18 (separate model — not released here)

- **SHA256:** `a8bd882e789584de467fb7faef529cc03633fd3dc2fc1d061bf993bddaebdc03`
- Trained on the General dataset under a different initialization/protocol; the sealed General result showed no gain over Spatial Res and is retained as a negative result.
- **Not included in v2.0.0 assets.** It is a distinct model and must not be substituted for, or mixed with, the Block-v1 AUX-Q E10 checkpoint or its Block-v1 evaluation results.

## Configuration snapshot

`configs/final_block_aux_q_inference.cfg` (SHA256 `ea5e2360e578b988874b528e6b8f785ca212f8af49352596f533e7872da7ec9d`) is the sanitized deployment/training configuration snapshot. Relative deployment paths replace author-side absolute paths; network, loss, fusion, training protocol and `C1`-related fields are unchanged. The legacy `[inference] precision_mode = original_fp32` field is not used by `infer_auxq.py`; the public default is enforced as `C1_FP16_TRUNK`.

## Licensing note

The released Block-v1 AUX-Q E10 model weights are licensed under the MIT License (`Copyright (c) 2026 Tiantian Qin`); see `WEIGHTS_LICENSE.md`. The upstream FMA-Net MIT license and copyright notice are retained unchanged in `LICENSE`; see `LICENSE_AND_PROVENANCE.md`. Datasets are not included in this release.
