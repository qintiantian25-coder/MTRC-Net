<h2 align="center">
  MTRC-Net: Motion-Guided Temporal Residual Compensation Network for Large Contiguous Blind-Pixel Restoration in Infrared Images
</h2>

## 1. Quick start

### Setup

```shell
conda create -n mtrc python=3.11
conda activate mtrc
pip install -r requirements.txt
```

## 2. Data Preparation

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

Each sequence must contain at least five consecutive frames. Images are
single-channel grayscale PNGs. The mask CSV uses:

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

## 3. Usage

1. Training

```shell
python main.py --train --config_path ./stage1.cfg
python main.py --train --config_path ./stage2.cfg
python main.py --train --config_path ./stage3.cfg
```

2. Testing

```shell
python main.py --test --config_path ./stage3.cfg
```

3. Inference

Single image:

```shell
python inference/infer_single.py image.png ./stage3.cfg ./results/stage3_model.pt \
  --model mtrc --tile 512 --overlap 64
```

Image sequence:

```shell
python inference/infer_ceshi.py ./stage3.cfg ./results/stage3_model.pt \
  --model mtrc --adjacent --input-dir ./path/to/sequence \
  --output-dir ./results/sequence_restored
```

The released Stage-3 model is initialized from `results/stage3_init.pt`.

## 4. Citation

```latex
@article{MTRC-Net,
  title={MTRC-Net: Motion-Guided Temporal Residual Compensation Network for Large Contiguous Blind-Pixel Restoration in Infrared Images},
  author={Qin, Tiantian and others},
  year={2026}
}
```

## 5. Acknowledgement

Our work is built upon [FMA-Net](https://github.com/KAIST-VICLab/FMA-Net).
