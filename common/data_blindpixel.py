import os
import glob
import torch
import cv2
import numpy as np
import random
import re
import csv
from torch.utils.data import Dataset
from torch.utils.data import DataLoader


def natural_sort_key(s):


    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]


class BlindPixelDataset(Dataset):
    def __init__(self, data_root, mode='train', num_seq=5, patch_size=256, blur_root_override=None):


        self.mode = mode
        self.num_seq = num_seq
        self.patch_size = patch_size


        self.blur_root = blur_root_override if blur_root_override else os.path.join(data_root, f'{mode}_blur')
        self.sharp_root = os.path.join(data_root, f'{mode}_sharp')
        self.mask_root = os.path.join(data_root, f'{mode}_mask')


        self.seq_list = sorted(
            [d for d in os.listdir(self.blur_root) if os.path.isdir(os.path.join(self.blur_root, d))],
            key=natural_sort_key
        )


        self.samples = []
        for seq in self.seq_list:

            raw_frames = glob.glob(os.path.join(self.blur_root, seq, '*.png'))
            frames = sorted(raw_frames, key=natural_sort_key)
            num_frames = len(frames)


            for i in range(num_frames - num_seq + 1):
                self.samples.append({
                    'seq': seq,
                    'start_idx': i,
                    'frame_names': [os.path.basename(f) for f in frames[i: i + num_seq]]
                })

        print(
            f"===> {mode} dataset initialized. Found {len(self.samples)} samples across {len(self.seq_list)} sequences.")

    def __len__(self):
        return len(self.samples)

    def _load_gray_img(self, path):

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {path}")
        return img.astype(np.float32) / 255.0

    def _load_gt_mask(self, seq, center_frame_name, h, w):


        mask_2d = np.zeros((h, w), dtype=np.float32)
        mask_dir = os.path.join(self.mask_root, seq)
        if not os.path.isdir(mask_dir):
            return mask_2d, False
        blind_csv = os.path.join(mask_dir, 'blind_pixel_coords.csv')
        flash_csv = os.path.join(mask_dir, 'flash_pixel_coords.csv')

        mask_available = os.path.exists(blind_csv)
        if os.path.exists(blind_csv):
            with open(blind_csv, 'r', encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    x, y = int(row['x']), int(row['y'])
                    if 0 <= y < h and 0 <= x < w:
                        mask_2d[y, x] = 1.0
        if os.path.exists(flash_csv):
            with open(flash_csv, 'r', encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['frame_name'].strip() == center_frame_name:
                        x, y = int(row['x']), int(row['y'])
                        if 0 <= y < h and 0 <= x < w:
                            mask_2d[y, x] = 1.0
        return mask_2d, mask_available

    def __getitem__(self, index):
        sample = self.samples[index]
        seq = sample['seq']
        frame_names = sample['frame_names']

        blur_frames = []
        sharp_frames = []


        for name in frame_names:
            b_path = os.path.join(self.blur_root, seq, name)
            s_path = os.path.join(self.sharp_root, seq, name)
            blur_frames.append(self._load_gray_img(b_path))

            if os.path.exists(s_path):
                sharp_frames.append(self._load_gray_img(s_path))
            else:
                sharp_frames.append(np.zeros_like(blur_frames[-1]))

        blur_seq = np.stack(blur_frames, axis=0)
        sharp_seq = np.stack(sharp_frames, axis=0)


        center_idx = self.num_seq // 2


        if self.mode == 'test':
            lr_blur_seq = torch.from_numpy(blur_seq.copy()).unsqueeze(0)
            center_name_with_ext = frame_names[center_idx]
            relative_path = os.path.join(seq, center_name_with_ext)
            return lr_blur_seq, relative_path


        h0, w0 = blur_frames[0].shape[:2]
        center_frame_name = frame_names[center_idx]
        mask_2d, mask_available = self._load_gt_mask(seq, center_frame_name, h0, w0)


        if self.mode == 'train':
            t, h, w = blur_seq.shape
            th, tw = self.patch_size, self.patch_size

            # If image is smaller than required patch, pad (reflect) to avoid negative ranges
            pad_h = max(0, th - h)
            pad_w = max(0, tw - w)
            if pad_h > 0 or pad_w > 0:
                pad_top = pad_h // 2
                pad_bottom = pad_h - pad_top
                pad_left = pad_w // 2
                pad_right = pad_w - pad_left

                def pad_stack(arr):
                    # arr shape: [T, H, W]
                    return np.pad(arr, ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)), mode='reflect')

                blur_seq = pad_stack(blur_seq)
                sharp_seq = pad_stack(sharp_seq)
                mask_2d = np.pad(mask_2d, ((pad_top, pad_bottom), (pad_left, pad_right)),
                                 mode='constant', constant_values=0)

                # update sizes
                t, h, w = blur_seq.shape

            # now safe to sample
            x1 = random.randint(0, w - tw)
            y1 = random.randint(0, h - th)

            blur_seq = blur_seq[:, y1:y1 + th, x1:x1 + tw]
            sharp_seq = sharp_seq[:, y1:y1 + th, x1:x1 + tw]
            mask_2d = mask_2d[y1:y1 + th, x1:x1 + tw]

            if random.random() < 0.5:
                blur_seq = blur_seq[:, :, ::-1]
                sharp_seq = sharp_seq[:, :, ::-1]
                mask_2d = mask_2d[:, ::-1]

            if random.random() < 0.5:
                blur_seq = blur_seq[:, ::-1, :]
                sharp_seq = sharp_seq[:, ::-1, :]
                mask_2d = mask_2d[::-1, :]


        lr_blur_seq = torch.from_numpy(blur_seq.copy()).unsqueeze(0)
        hr_sharp_seq = torch.from_numpy(sharp_seq.copy()).unsqueeze(0)
        lr_sharp_seq = hr_sharp_seq.clone()

        mask_tensor = torch.from_numpy(mask_2d.copy()).unsqueeze(0)

        return lr_blur_seq, hr_sharp_seq, lr_sharp_seq, mask_tensor, mask_available


def get_dataset(config, type='train'):


    dataset = BlindPixelDataset(
        data_root=config.dataset_path,
        mode=type,
        num_seq=config.num_seq,
        patch_size=config.patch_size
    )

    is_train = (type == 'train')
    num_workers = int(config.nThreads)
    pin_memory = bool(getattr(config, 'pin_memory', True))
    persistent_workers = bool(getattr(config, 'persistent_workers', True)) and (num_workers > 0)
    prefetch_factor = int(getattr(config, 'prefetch_factor', 2))

    loader_kwargs = dict(
        dataset=dataset,
        batch_size=config.batch_size if is_train else 1,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=is_train,
        persistent_workers=persistent_workers,
    )

    if num_workers > 0:
        loader_kwargs['prefetch_factor'] = prefetch_factor

    dataloader = DataLoader(
        **loader_kwargs
    )

    return dataloader
