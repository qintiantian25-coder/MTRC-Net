# MTRC-IPT server handoff

## Scope and guardrails

The local branch `ipt-supplementary-experiments` contains the experiment code.
Formal training, monitoring, prediction and test evaluation run on the server.
Do not edit or remove files under the formal repository or its dated archive.
Do not run the full MTRC-Net training recipe. The two TRCM ablations load the
existing Stage-1 and Stage-3 initialization checkpoints and train only the
configured TRCM experiment.

The server profile paths are centralized in
[`../config/paths.toml`](../config/paths.toml). They are also overridable using
`MTRC_IPT_*` environment variables. Set `MTRC_IPT_PROFILE=server` on the
server. No code requires mounting `/root` on the local development machine.

## Pinned third-party sources

The sources are Git submodules; their gitlink commits are the reproducible pins:

| Experiment | Official source | Pinned commit |
|---|---|---|
| BPCNet | `Richard-153/Wave` | `c8100c8492031a9e1619afc93d8e87a7b9e5e7c9` |
| WBTSN | `Richard-153/WBTSN` | `492b2c2d4d526404fc005d189c2d1530312b91f4` |
| EDVR / BasicSR | `XPixelGroup/BasicSR` | `8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a` |
| BasicVSR++ | `ckkelvinchan/BasicVSR_PlusPlus` | `bbd417c6ac3b995148e98960f4b7458900774889` |

Retain the upstream license/readme files in each submodule. Do not edit the
third-party source to work around an API or CUDA-operator failure.

## Experiment plan

| ID | Job | Training/checkpoint |
|---|---|---|
| Exp01 | BPCNet | Train from scratch; `best.pt`, `last.pt`, resumable optimizer and RNG state |
| Exp02 | WBTSN Stage I + Stage II | Stage I trains first; Stage II initializes from Stage-I best and trains the configured correction/discriminator modules. Resume state includes both optimizers and RNG. |
| Exp03 | EDVR | Same-resolution grayscale adapter with `hr_in=True`, pre-deblur enabled, one-channel pre-deblur input/output, 32 feature channels and 4 deformable groups. Requires pinned BasicSR and compatible CUDA DCN. |
| Exp04 | BasicVSR++ | Five-frame, center-frame output; grayscale is replicated to RGB and model output averaged to grayscale. `is_low_res_input=False`; both source frames and training crop must be at least 256x256. Requires compatible MMCV/MMEditing operators. |
| Exp05 | TRCM Point Sampling (1x1) | Preserve full motion estimation/refinement and compensation. For each of four non-center frames keep only the `(0,0)` center tap at original slot indices `4, 13, 22, 31`; zero the other 32 feature and geometry slots. Keep the 72-channel TRCM head and all residual/fusion paths. |
| Exp06 | TRCM Without Explicit Differences | Preserve all 36 motion-compensated candidates and geometry. Change only the feature input from `(V - Y_Res) * G` to `V * G`; retain Spatial Res, signed residual prediction, IBPD, loss and masked fusion. This is not Learned Direct. |

Exp05/Exp06 defaults and training values are editable in
[`../config/experiments.toml`](../config/experiments.toml). All baseline
training data must be paired grayscale frames under the formal dataset root.
The loader uses the five-frame temporal context for EDVR/BasicVSR++ and TRCM,
and center-frame input/target pairs for the image models. Sequence inference
uses only complete five-frame windows and predicts their center frames; it
does not duplicate sequence-boundary frames.

## First-time server setup

From the experiment checkout:

```bash
git submodule update --init --recursive
./scripts/setup_server.sh
./scripts/server_preflight.sh
```

`server_preflight.sh` prints GPU/disk/revision information, runs random-tensor
forward/backward checks, and then performs a strict asset dry-run. It does not
start training. Inspect the GPU inventory, free VRAM, disk, model operator
checks, missing assets and the configured epoch budget before approving the
training launch.

The video dependencies are binary/CUDA-sensitive. To isolate the video checks:

```bash
MTRC_IPT_PROFILE=server .venv/bin/python -m ipt_experiments.cli smoke \
  --gpu cuda:0 --components edvr basicvsrpp
```

If `mmcv-full` or BasicSR's
DCN extension cannot be built for the server's installed PyTorch/CUDA, save the
complete install error and stop only the affected video experiment; continue
independent baseline experiments after updating the enabled experiment list.
Do not patch the upstream submodules or change MTRC model/loss/evaluation code
on the server.

## Launch, resume and monitor

The scheduler runs independent jobs on available GPUs and starts Exp02 Stage
II only after Stage I has completed. It starts prediction/evaluation after
successful training and resumes from latest checkpoints when rerun. Confirm
preflight and receive explicit approval before launching:

```bash
./scripts/launch_server.sh
tmux attach -t mtrc-ipt-supplementary
```

The scheduler selects GPUs with at least the configured free-memory reserve
and low utilization, assigns no more than one new experiment to each GPU, and
keeps independent jobs running when another job fails. Exp02's Stage I and II
remain ordered within that job. The scheduler indexes completed evaluations;
it does not generate empty paper-table templates or alter metric values.

For compact monitoring:

```bash
source .venv/bin/activate
MTRC_IPT_PROFILE=server python -m ipt_experiments.cli monitor
MTRC_IPT_PROFILE=server python -m ipt_experiments.cli status
```

For periodic monitoring in a separate tmux pane:

```bash
tmux new-session -d -s mtrc-ipt-monitor ./scripts/monitor_server.sh
```

Use the experiment `status.json`, `epochs.csv`, and individual log files for
latest progress; do not dump all logs during routine checks. Status includes
epoch, step, train loss, validation MAE/PSNR, device, best/last checkpoints and
errors. The monitor reports GPU utilization/memory, free disk and a projected
remaining time from observed epoch durations. Non-finite loss is fatal and
recorded; OOM and other exceptions preserve the traceback in `status.json`.

`last.pt` is the resume point and contains model, optimizer, scaler, epoch,
step, best metric, experiment config and RNG state for image/video baselines.
WBTSN Stage II retains generator/discriminator and both optimizer states.
TRCM's existing trainer retains its own `latest.pt` and best-strategy
checkpoint; `training.cfg` distinguishes first-time `finetune` from `resume`.
Confirm restore paths on the server with the real checkpoints.

## Outputs and table status

Predictions and evaluations are namespaced by dataset-root fingerprint,
severity, experiment, checkpoint fingerprint and split under
`/root/Qtt/MTRC-IPT-Results/` by default:

- `Exp*/best.pt`, `last.pt`, `status.json`, `epochs.csv`, `training.log`
- `predictions/<dataset>/<severity>/<experiment>/<checkpoint>/<split>/` — every predicted PNG
- `evaluation/<dataset>/<severity>/<experiment>/<checkpoint>/<split>/full_precision.csv` — image-level metrics and pooled sufficient statistics
- `paper_format.csv/.md` — per-image-average PSNR/SSIM, pooled blind MAE/RMSE/PSNR and blind OR@5/10/20
- `pooled_metrics.csv` — pooled PSNR for Full, Blind, Interior, Depth 2–4, Depth 4–6, Depth >=6 and Boundary
- `tables/evaluation_index.csv/.md` — index of completed measured evaluations only

Q06/Q12/Q18/Q30 evaluation requires exactly 461 complete center-frame samples
per severity and writes pooled region statistics. Q30 uses the formal
`blind_region_gate_np` implementation from the existing MTRC code; do not
reimplement its component-area, connectivity or distance-depth rules.

The requested Table I/II/IV/V/VIII slot counts do not specify a
row-to-experiment/severity/metric mapping in the supplied repository. The
evaluation index deliberately does not pretend to be those paper tables and
does not write `UNCONFIGURED` or fabricated rows. Table VII needs no new
comparison. Provide a mapping before producing paper-layout tables.

Table IX requires an existing `sequence,motion_group` manifest and one exact
evaluation CSV for each configured method: `spatial_res`, `learned_direct`,
`edvr`, `basicvsrpp`, `mtrc_net`. It pools Full, Blind, Interior and Depth >=6
PSNR by motion group and reports gain relative to Spatial Res. Do not infer or
create motion groups from expected results.

The repository names real-infrared metrics R5/R10/R20/R30/R50/LocalStd but
does not define their formulas, data layout or LocalStd window. This remains
blocked until the protocol owner provides those definitions; the current
GT evaluation CLI must not be used to fabricate no-GT metrics.

## Missing-asset/error handoff

The local checkout intentionally contains no formal dataset or model
checkpoints. The server dry-run identifies missing assets at their configured
paths. Exp05/Exp06 require `stage1_model.pt` and `stage3_init.pt`; the configured
`stage2_model.pt` path is retained for table/baseline use but is not used to
initialize TRCM. Obtain only missing data/checkpoints from the server archive
owner; never reconstruct or substitute metric values.

## Manual evaluation commands

If training completed but the scheduler did not finish evaluation, use the
configured experiment ID and original dataset root. For example:

```bash
MTRC_IPT_PROFILE=server .venv/bin/python -m ipt_experiments.cli evaluate \
  --experiment exp01_bpcnet --split test --severity general
MTRC_IPT_PROFILE=server .venv/bin/python -m ipt_experiments.cli evaluate-severities \
  --experiment exp01_bpcnet --root /root/Qtt/MTRC-Net/data_block_v1
MTRC_IPT_PROFILE=server .venv/bin/python -m ipt_experiments.cli results-index
```

Repeat the two evaluation commands for each trained experiment. The severity
command requires `Q06`, `Q12`, `Q18`, and `Q30` subdirectories containing the
formal split and masks. It checks 461 center frames for each severity.

After the official motion manifest and all five method evaluations are
available, generate Table IX with:

```bash
MTRC_IPT_PROFILE=server .venv/bin/python -m ipt_experiments.cli table-ix \
  --manifest /root/Qtt/MTRC-IPT-Results/tables/motion_groups.csv \
  --baseline spatial_res \
  --method spatial_res=/path/to/spatial_res/full_precision.csv \
  --method learned_direct=/path/to/learned_direct/full_precision.csv \
  --method edvr=/path/to/edvr/full_precision.csv \
  --method basicvsrpp=/path/to/basicvsrpp/full_precision.csv \
  --method mtrc_net=/path/to/mtrc_net/full_precision.csv
```

If failure requires changing model architecture, objective/loss, evaluation
formula, or a complex interface, stop that experiment and report:

1. The full traceback and the preserved log/status paths.
2. The exact command from `status.json` or the run log.
3. The source file and line reported by the traceback.
4. A short, evidence-based suspected cause.

Continue independent jobs, but return the failure to local development for a
reviewed fix. Do not commit or push server-side hotfixes.
