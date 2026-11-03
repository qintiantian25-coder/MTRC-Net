import os
import random

import cv2
import numpy as np
import torch

from common.data_blindpixel import BlindPixelDataset


class _capture_random:


    def __init__(self, mod=random):
        self.mod = mod
        self.ints = []
        self.floats = []

    def __enter__(self):
        self._ri, self._rf = self.mod.randint, self.mod.random

        def ri(a, b):
            v = self._ri(a, b)
            self.ints.append(int(v))
            return v

        def rf():
            v = self._rf()
            self.floats.append(v)
            return v

        self.mod.randint, self.mod.random = ri, rf
        return self

    def __exit__(self, *exc):
        self.mod.randint, self.mod.random = self._ri, self._rf
        return False


class BlindPixelDatasetCropAware(BlindPixelDataset):


    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)

    # ---------------------------------------------------------------- util
    def _frame_mask_full(self, seq, frame_name, h0, w0):

        m, _ = self._load_gt_mask(seq, frame_name, h0, w0)
        return (m > 0.5).astype(np.uint8)

    def _neighbor_masks(self, index, y1, x1, fh, fv, th, tw, pad):

        s = self.samples[index]
        seq, names = s['seq'], s['frame_names']
        p0 = os.path.join(self.blur_root, seq, names[0])
        img0 = cv2.imread(p0, cv2.IMREAD_GRAYSCALE)
        if img0 is None:
            raise FileNotFoundError(f'无法读取图片: {p0}')
        h0, w0 = img0.shape[:2]
        out = []
        pt, pb, pl, pr = pad
        for nm in names:
            m = self._frame_mask_full(seq, nm, h0, w0)
            if any(pad):
                m = np.pad(m, ((pt, pb), (pl, pr)), mode='constant', constant_values=0)
            if y1 is not None:
                m = m[y1:y1 + th, x1:x1 + tw]
            if fh:
                m = m[:, ::-1]
            if fv:
                m = m[::-1, :]
            out.append(np.ascontiguousarray(m))
        return torch.from_numpy(np.stack(out, axis=0)).contiguous()

    # ------------------------------------------------------------- getitem
    def __getitem__(self, index):
        if self.mode != 'train':
            return super().__getitem__(index)

        with _capture_random(random) as cap:
            item = super().__getitem__(index)


        if len(cap.ints) < 2 or len(cap.floats) < 2:
            raise RuntimeError(
                f'随机调用捕获失败：randint={cap.ints} random={cap.floats} —— '
                f'父类 __getitem__ 的裁剪/翻转流程可能已变，拒绝返回可能对不齐的 nb_mask')
        x1, y1 = cap.ints[0], cap.ints[1]
        fh, fv = cap.floats[0] < 0.5, cap.floats[1] < 0.5


        s = self.samples[index]
        p0 = os.path.join(self.blur_root, s['seq'], s['frame_names'][0])
        img0 = cv2.imread(p0, cv2.IMREAD_GRAYSCALE)
        h, w = img0.shape[:2]
        th = tw = int(self.patch_size)
        pad_h, pad_w = max(0, th - h), max(0, tw - w)
        pt, pl = pad_h // 2, pad_w // 2
        pad = (pt, pad_h - pt, pl, pad_w - pl)
        if any(pad):
            h, w = h + pad_h, w + pad_w
        if not (0 <= x1 <= w - tw and 0 <= y1 <= h - th):
            raise RuntimeError(f'裁剪坐标越界：x1={x1} y1={y1} (h={h}, w={w}, tw={tw}, th={th})')

        nb = self._neighbor_masks(index, y1, x1, fh, fv, th, tw, pad)
        return tuple(item) + (nb,)
