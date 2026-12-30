# MTRC-Net AUX-Q v2.0.0 Release Notes

## Highlights
- Public release of the final **Block-v1 AUX-Q E10** model and locked **`C1_FP16_TRUNK`** mixed-precision inference policy.
- Checkpoint: `10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a` (9,958,678 parameters; asset `mtrc_net_aux_q_e10_v2.0.0.pt`).
- Sanitized config snapshot: `configs/final_block_aux_q_inference.cfg` (SHA256 `ea5e2360e578b988874b528e6b8f785ca212f8af49352596f533e7872da7ec9d`).
- Public inference entry: `infer_auxq.py` (default `C1_FP16_TRUNK`; optional references `original_fp32`, `FP32_FAST`).

## Release cleanup
- Unified version, documentation, asset naming and download URL to **v2.0.0**.
- Removed author-side absolute paths from configuration, code defaults and docs; replaced with relative paths, environment variables or CLI arguments.
- Moved internal research reports, debug/audit logs, legacy experiment implementations and failed-experiment records to a private archive (not part of the public tree).
- Removed external comparison-model adapters (BPCNet, WBTSN, EDVR, BasicVSR++, BasicSR/MMEditing SPyNet), legacy experiment runners/configuration matrices, diagnostics and old ablation configs.
- Rewrote the README for public readers and added dataset usage, weight usage, training and paper-result reproduction documentation.
- Preserved the network computation, final model weights, `paper_fill` fusion and `C1_FP16_TRUNK` policy unchanged; inference output was independently verified bitwise against sealed Q30 predictions (461/461 centers) and FP32 spot checks (12/12 centers).

## Final sealed results (unchanged)
- 316-center Block-v1 validation: C1 Full pooled PSNR `33.034434 dB` (FP32 `33.034635 dB`); all gates passed; worst single-frame drop `0.025784 dB`.
- Q30 461-center Test: C1 Full pooled PSNR `33.200185 dB` (FP32 `33.199657 dB`); all eight pooled regions within gates; worst single-frame drop `0.031357 dB`.
- Unified complexity: C1 `2318.501 ms / 11626.1 MiB` vs Original FP32 `3572.746 ms / 19786.8 MiB` (1.541× faster, 41.24% lower peak allocated memory).

## Compatibility / scope
- The separate **General AUX-Q E18** checkpoint (SHA256 `a8bd882e789584de467fb7faef529cc03633fd3dc2fc1d061bf993bddaebdc03`) is not included and must not be substituted for Block-v1 AUX-Q E10.
- Weights and datasets are not included in the source package; see `docs/WEIGHTS_USAGE.md` and `docs/DATASET_USAGE.md`.
- The FMA-Net upstream MIT notice is retained unchanged in `LICENSE` (`Copyright (c) 2024 KAIST-VICLab`). MTRC-Net-specific code additions and the final Block-v1 AUX-Q E10 model weights are licensed under the MIT License (`Copyright (c) 2026 Tiantian Qin`; see `LICENSE` and `WEIGHTS_LICENSE.md`). Datasets are not included in this release.
