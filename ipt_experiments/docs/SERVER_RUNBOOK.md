# MTRC-IPT server runbook

## Checkout and path configuration

The local development workspace is
`/home/tianyu/Pythonproject/MTRC-IPT-Experiments`; the formal repository and
archive must remain read-only during this work. On the server, pull the
approved experiment branch into `/root/Qtt/MTRC-IPT-Experiments`. Keep the
branch and commit SHA in the run record. Do not force-reset an existing
checkout.

`ipt_experiments/config/paths.toml` has local and server profiles. The server
profile maps:

- formal source: `/root/Qtt/MTRC-Net`
- archive: `/root/Qtt/MTRC-Net_Research_Archive_20261217`
- experiment code: `/root/Qtt/MTRC-IPT-Experiments`
- new result root: `/root/Qtt/MTRC-IPT-Results`
- dataset: `/root/Qtt/MTRC-Net/data_block_v1`
- reusable Stage-1 and Stage-3-init checkpoints under formal `results/`

Override any path with the documented `MTRC_IPT_*` environment variables. Do
not copy the dataset or checkpoints into Git.

## Preflight sequence (no training)

```bash
cd /root/Qtt/MTRC-IPT-Experiments
git status --short --branch
git rev-parse HEAD
git submodule status
./scripts/setup_server.sh
./scripts/server_preflight.sh
```

Record:

```bash
nvidia-smi
df -h /root/Qtt
MTRC_IPT_PROFILE=server .venv/bin/python -m ipt_experiments.cli dry-run --strict
```

The preflight should confirm the dataset tree has `train/val/test` blur, sharp,
and mask directories; Exp05/Exp06 additionally require the two formal init
checkpoints. The random smoke test uses no dataset/checkpoint and does not
train. If formal assets are missing, preserve the list and do not launch the
strict scheduler.

Before approval, report GPU model/count, used/free VRAM, filesystem free space,
branch/SHA, dependency/operator smoke status, enabled experiment/epoch plan,
and observed/estimated duration inputs. Do not promise a total run duration
until the server has measured an epoch on its actual dataset and GPU.

## Approved launch

After explicit confirmation only:

```bash
./scripts/launch_server.sh
```

The command starts a detached tmux session, checks for a duplicate session,
and schedules the configured experiments. The scheduler does not use a fixed
GPU number: it rechecks free memory and utilization before allocating an idle
GPU. It keeps at most one scheduled job per device. If a target is already
busy, wait for a suitable idle device rather than competing for its memory.

## Monitoring checklist

Run the concise status command at the configured interval:

```bash
MTRC_IPT_PROFILE=server .venv/bin/python -m ipt_experiments.cli monitor
```

Inspect only the current status/last epoch plus exception tail when needed.
Verify epoch and step are advancing, train loss finite, validation metrics
present, and best/last checkpoint paths exist. Check GPU utilization/memory,
free disk, ETA, and failure state. For a failure, capture its exact log and
reproduction command before taking action. Never silently restart an OOM or
edit a model on the server.

## Evaluation and artifacts

Successful jobs run prediction and evaluation after training. If the
orchestrator was interrupted after training, resume only the missing evaluation:

```bash
MTRC_IPT_PROFILE=server .venv/bin/python -m ipt_experiments.cli evaluate \
  --experiment exp01_bpcnet --gpu cuda:0
```

Prediction PNGs, per-image full-precision CSV, paper-format sequence CSV,
Markdown, and table templates are saved under `/root/Qtt/MTRC-IPT-Results`.
Do not compare unconfigured template rows or fill them with expected results.
Table IX stays `SERVER_ONLY` until its sequence-motion grouping and gain
definition have been supplied.
