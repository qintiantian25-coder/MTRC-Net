# Training code and protocol

The public release retains the training implementation for the final Block-v1 AUX-Q E10 model, but does **not** include training/validation datasets, pretrained stage checkpoints (stage-1, stage-2 or `stage3_init.pt`), or a new training run.

## Retained training components

| File | Role |
|---|---|
| `training/train.py` | Base `Trainer`: optimizers, schedulers, checkpointing, training/validation loops |
| `training/train_semantic_stage2.py` | `Trainer_SemanticStage2`: stage-2/3 semantic training loop |
| `training/train_blockv1.py` | `Trainer_BlockV1`: final Block-v1 loss (`paper_l1`), BLOCK region selection and `model_best_blockv1_trc.pt` tracking |
| `ipt_experiments/stage3.py` | Stage-3 fit/verification bookkeeping (`fit`, `verify`, `audit`, `checkpoint_meta`) |
| `ipt_experiments/training.py` | Checkpoint/JSON/status utility functions used by the Stage-3 trainer |
| `ipt_experiments/telemetry.py` | Optional passive gradient/parameter telemetry (`EpochMeter`) |
| `ipt_experiments/data.py`, `ipt_experiments/manifest.py` | Dataset and five-frame manifest loaders |
| `ipt_experiments/settings.py`, `ipt_experiments/config/paths.toml` | Relative/env-configurable data and checkpoint paths |
| `configs/final_block_aux_q_inference.cfg` | Sanitized training/inference configuration snapshot (architecture, optimization, loss and fusion fields) |
| `models/` | Network architecture including IMAN, Spatial Res, TRCM/`aux_proj` and IBPD |

The final AUX-Q model uses `candidate_reliability = aux_q`, dense geometry sampling with explicit differences, residual reconstruction, `ablation_mode = full`, `paper_fill` fusion and threshold 0.5.

## Retained protocol summary (Block-v1 AUX-Q E10)

- Five-frame windows; training batch size 4; patch size 224; center supervision window 128 (`s2_blockv1_central_size = 128`).
- 10 epochs × 264 updates = 2,640 updates on the 1,057 training windows; 316 validation centers.
- Adam optimizer, learning rate 5e-5, MultiStepLR at epoch 10 with γ=0.2 (the scheduled decay falls after the final epoch for the 10-epoch run); seed 1234.
- Frozen IMAN/IBPD/Spatial-Res groups; TRCM trainable groups; BF16 AMP enabled; gradient clipping 0.5.
- Loss: `paper_l1`, λ0 = 0.2, region mode `blind`.
- Checkpoint selection: strict minimum validation `val_L_TRC`; tie keeps the earlier epoch. The final selected model is epoch 10 (`val_L_TRC = 0.061204344440911766`), checkpoint SHA256 `10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a`.

## Using the training code

The retained code exposes the trainer implementation and bookkeeping helpers; it does not ship a turnkey training CLI or the author-side datasets/initialization checkpoints. For reuse, implement a small launcher that:

1. Loads `configs/final_block_aux_q_inference.cfg` (or a copy with updated relative `dataset_path`, `save_dir`, `stage1_pretrained_checkpoint` and `resume_from` paths).
2. Builds the model with `models.mtrc_net.build_mtrc_net` and instantiates `training.train_blockv1.Trainer_BlockV1`.
3. Builds loaders with `ipt_experiments.data.PairedFrameDataset` and validates through the trainer.
4. Runs the epoch loop with `ipt_experiments.stage3.fit` (or the trainer methods directly), ensuring the frozen/trainable parameter checks and final checkpoint identity are preserved.

The training path was not re-run for this release. The inference and evaluation paths were independently accepted against the sealed results; see `docs/PAPER_RESULTS_REPRODUCTION.md`.
