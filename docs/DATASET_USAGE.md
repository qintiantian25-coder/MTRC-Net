# Dataset usage

The datasets are **not** redistributed in this source package. Dataset release and licensing require explicit confirmation by the authors. The layouts below are the formats expected by the released loaders, training code and evaluation scripts.

## Block-v1 (final model training/evaluation)

Expected root (override with `MTRC_IPT_DATASET_ROOT`, `MTRC_IPT_BLOCK_V1_ROOT`, or the `--dataset-root` argument of the evaluation script):

```text
data_block_v1/
  train_blur/<sequence>/<frame>.png
  train_sharp/<sequence>/<frame>.png
  train_mask/<sequence>/blind_pixel_coords.csv
  val_blur/<sequence>/<frame>.png
  val_sharp/<sequence>/<frame>.png
  val_mask/<sequence>/blind_pixel_coords.csv
  test_blur/<sequence>/<frame>.png
  test_sharp/<sequence>/<frame>.png
  test_mask/<sequence>/blind_pixel_coords.csv
  test_severity/
    Q06/test_blur/<sequence>/<frame>.png
    Q06/test_mask/<sequence>/blind_pixel_coords.csv
    Q12/...
    Q18/...
    Q30/...
```

- Images are 8-bit grayscale, 512×640, ordered `<frame>.png` within each sequence directory.
- A five-frame center window uses `T-2, T-1, T0, T+1, T+2`; `T0` is the center frame.
- Mask coordinates are CSV files with `x,y` columns (plus optional diagnostic columns); an optional `flash_pixel_coords.csv` may supply additional per-frame coordinates via a `frame_name` column.
- The canonical Block-v1 Q30 test split has **461 centers across 6 sequences**; validation has **316 centers**; the training split yields **1,057 temporal windows**. The shared sharp test tree supplies `test_sharp/<sequence>/<frame>.png` for every severity.
- `ipt_experiments.manifest.build` builds the center manifest (fields include the five frame paths, GT path, mask path, severity and image ID). `ipt_experiments.data.PairedFrameDataset` reads the paired/sequence training data.

## General blind-pixel dataset

Expected root (`--dataset-root` / `MTRC_IPT_DATASET_ROOT`):

```text
data/
  train_blur/<sequence>/<frame>.png
  train_sharp/<sequence>/<frame>.png
  train_mask/<sequence>/blind_pixel_coords.csv (+ optional flash_pixel_coords.csv)
  val_blur/..., val_sharp/..., val_mask/...
  test_blur/..., test_sharp/..., test_mask/...
```

The General split uses the same grayscale image and mask-coordinate conventions. Its evaluation protocol is the General per-image metric convention implemented in `evaluation/evaluate.py` (PSNR/SSIM/blind MAE/RMSE/PSNR and operable-pixel rates), which is distinct from the Block-v1 pooled-region protocol.

## Protocol separation

- **Block-v1** uses the 461-center severity splits, five-frame windows, pooled region PSNR and the `paper_fill` fusion; the released Block-v1 checkpoint is trained for this protocol.
- **General** uses its own training/validation/test split and per-image metric convention. The separate General AUX-Q E18 checkpoint (not included in this release) must not be substituted for the Block-v1 checkpoint; do not mix results from different training protocols.

## Loading examples

```bash
# Block-v1 manifest (Python)
PYTHONPATH=$PWD python - <<'PY'
from pathlib import Path
from ipt_experiments.manifest import build
root = Path("./data_block_v1")
rows = build(root / "test_severity/Q30/test_blur", root / "test_sharp",
             root / "test_severity/Q30/test_mask", "Q30", 461)
print(len(rows), rows[0]["image"])
PY
```

See `evaluation/evaluate_blockv1.py` for the official Block-v1 pooled-region evaluation and `evaluation/evaluate.py` for the General metric script.
