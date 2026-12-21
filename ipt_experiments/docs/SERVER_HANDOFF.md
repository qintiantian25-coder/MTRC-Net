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
| Exp02 | WBTSN Stage I + Stage II | Stage I trains first; Stage II initializes from Stage-I best, then trains the published correction/discriminator modules |
| Exp03 | EDVR | BasicSR EDVR same-resolution infrared adapter; requires the pinned CUDA deformable-convolution extension |
| Exp04 | BasicVSR++ | Official MMEditing model, grayscale input replicated to RGB and output averaged back; requires compatible `mmcv-full` 1.x operators |
| Exp05 | TRCM Point Sampling | `grid_sample` gathers the configured `ks x ks` non-center-frame taps with the same replicated border and geometric-validity mask |
| Exp06 | TRCM Without Explicit Differences | Keeps masked neighbor features and geometry but does not subtract the spatial-residual baseline |

Exp05/Exp06 defaults and training values are editable in
[`../config/experiments.toml`](../config/experiments.toml). All baseline
training data must be paired grayscale frames under the formal dataset root.
The loader uses the five-frame temporal context for EDVR/BasicVSR++ and
center-frame input/target pairs for the image models.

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

The video dependencies are binary/CUDA-sensitive. If `mmcv-full` or BasicSR's
DCN extension cannot be built for the server's installed PyTorch/CUDA, save the
complete install error and stop only the affected video experiment; continue
independent baseline experiments after updating the enabled experiment list.
Do not patch the upstream submodules or change MTRC model/loss/evaluation code
on the server.

## Launch, resume and monitor

Only after explicit training approval:

```bash
./scripts/launch_server.sh
tmux attach -t mtrc-ipt-supplementary
```

The scheduler selects GPUs with at least the configured free-memory reserve
and low utilization, assigns no more than one new experiment to each GPU, and
keeps independent jobs running when another job fails. Exp02's Stage I and II
remain ordered within that job. The scheduler evaluates completed jobs after
training and always writes the table-slot templates. It does not alter metric
values to match expectations.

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

`last.pt` is the resume point and contains optimizer/scaler/RNG state for the
image/video baselines. TRCM's existing trainer retains its own `latest.pt` and
best-strategy checkpoint. Stage-II WBTSN retains generator and discriminator
states plus both optimizer states.

## Outputs and table status

All generated artifacts go under `/root/Qtt/MTRC-IPT-Results/` by default:

- `Exp*/best.pt`, `last.pt`, `status.json`, `epochs.csv`, `training.log`
- `predictions/<experiment>/test/` — every predicted PNG
- `evaluation/<experiment>/test/full_precision.csv`
- `evaluation/<experiment>/test/paper_format.csv` and `.md`
- `tables/table_i.csv/.md`, `table_ii.csv/.md`, `table_iv.csv/.md`,
  `table_v.csv/.md`, `table_viii.csv/.md`, and `table_ix.csv/.md`

The requested table slot counts are exactly 32, 16, 20, 12 and 24. Since no
row-to-model/severity/metric matrix was supplied, those files are explicitly
marked `UNCONFIGURED`; they contain no fabricated measurements. Table IX has
low/medium/high motion slots, but remains `SERVER_ONLY` until the sequence
motion-group manifest and gain comparison are configured. Tables III, VI and
VII are not generated.

## Missing-asset/error handoff

The local checkout intentionally contains no formal dataset or model
checkpoints. The server dry-run identifies missing assets at their configured
paths. Exp05/Exp06 require `stage1_model.pt` and `stage3_init.pt`; the configured
`stage2_model.pt` path is retained for table/baseline use but is not used to
initialize TRCM. Obtain only missing data/checkpoints from the server archive
owner; never reconstruct or substitute metric values.

If failure requires changing model architecture, objective/loss, evaluation
formula, or a complex interface, stop that experiment and report:

1. The full traceback and the preserved log/status paths.
2. The exact command from `status.json` or the run log.
3. The source file and line reported by the traceback.
4. A short, evidence-based suspected cause.

Continue independent jobs, but return the failure to local development for a
reviewed fix. Do not commit or push server-side hotfixes.
