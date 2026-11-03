import os
import re
import sys
import cv2
import math
import torch
import numpy as np
from pathlib import Path


# --------------------------------------------

# --------------------------------------------
def write(log, string):
    sys.stdout.flush()
    log.write(string + '\n')
    log.flush()


def denorm(x):

    x = x.cpu().detach().numpy()
    x = np.clip(x, 0, 1) * 255.0
    return np.round(x).astype(np.uint8)


# --------------------------------------------

# --------------------------------------------
def natural_sort_key(s):

    return [int(t) if t.isdigit() else t.lower() for t in re.split('([0-9]+)', str(s))]


def tile_grid(h, w, tile, overlap):


    tile_h, tile_w = min(tile, h), min(tile, w)
    overlap = max(0, min(overlap, min(tile_h, tile_w) // 4))
    step_y = max(1, tile_h - overlap)
    step_x = max(1, tile_w - overlap)
    y_starts = sorted(set(min(y, h - tile_h) for y in range(0, h, step_y)))
    x_starts = sorted(set(min(x, w - tile_w) for x in range(0, w, step_x)))
    return y_starts, x_starts, tile_h, tile_w, overlap


def blend_window_1d(length, overlap, touches_start, touches_end):


    win = np.ones(length, dtype=np.float32)
    if overlap <= 0:
        return win
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(overlap, dtype=np.float32) + 0.5) / overlap)
    if not touches_start:
        win[:overlap] = ramp
    if not touches_end:
        win[length - overlap:] = ramp[::-1]
    return win


def tile_blend_mask(tile_h, tile_w, overlap, y_start, x_start, h, w):

    wy = blend_window_1d(tile_h, overlap, y_start == 0, y_start + tile_h >= h)
    wx = blend_window_1d(tile_w, overlap, x_start == 0, x_start + tile_w >= w)
    return wy[:, None] * wx[None, :]


# --------------------------------------------

# --------------------------------------------
def RGB_PSNR(img1, img2, border=0):

    # Fast path: keep tensor math on device to avoid CPU sync/NumPy conversion in val loop.
    if torch.is_tensor(img1) and torch.is_tensor(img2):
        if img1.shape != img2.shape:
            raise ValueError(f'Input images must have the same dimensions. {img1.shape} vs {img2.shape}')
        if border > 0:
            img1 = img1[..., border:-border, border:-border]
            img2 = img2[..., border:-border, border:-border]
        img1 = img1.float()
        img2 = img2.float()
        # Be robust to both [0,1] tensors (training/validation) and [0,255] tensors (test utilities).
        scale = 1.0 if (img1.detach().max() > 1.5 or img2.detach().max() > 1.5) else 255.0
        mse = torch.mean(((img1 * scale) - (img2 * scale)) ** 2)
        if mse.item() == 0:
            return float('inf')
        return float(20.0 * torch.log10(torch.tensor(255.0, device=img1.device) / torch.sqrt(mse)).item())


    if torch.is_tensor(img1):
        img1 = img1.squeeze().cpu().detach().numpy()
        img2 = img2.squeeze().cpu().detach().numpy()

    if not img1.shape == img2.shape:
        raise ValueError(f'Input images must have the same dimensions. {img1.shape} vs {img2.shape}')

    h, w = img1.shape[:2]
    img1 = img1[border:h - border, border:w - border, ...]
    img2 = img2[border:h - border, border:w - border, ...]

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(255.0 / math.sqrt(mse))


def SSIM(img1, img2, border=0):

    if torch.is_tensor(img1):
        img1 = img1.squeeze().cpu().detach().numpy()
        img2 = img2.squeeze().cpu().detach().numpy()

    h, w = img1.shape[:2]
    img1 = img1[border:h - border, border:w - border, ...]
    img2 = img2[border:h - border, border:w - border, ...]

    if img1.ndim == 2:
        return ssim(img1, img2)
    else:
        ssims = []
        for i in range(img1.shape[2]):
            ssims.append(ssim(img1[:, :, i], img2[:, :, i]))
        return np.array(ssims).mean()


def ssim(img1, img2):
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


# --------------------------------------------

# --------------------------------------------
class Train_Report:
    def __init__(self, save_dir=None, type='train', stage=1):
        self.reset()
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            filename = os.path.join(save_dir, f'stage{stage}_{type}_log.txt')
            self.logFile = open(filename, 'a', encoding='utf-8')
        else:
            self.logFile = None

    def reset(self):
        self.restoration_loss = []
        self.recon_loss = []
        self.hr_warping_loss = []
        self.lr_warping_loss = []
        self.D_TA_loss = []
        self.R_TA_loss = []
        self.total_loss = []
        self.psnr = []
        self.recon_psnr = []
        self.num_examples = 0

    def update(self, batch_size, restoration_loss, recon_loss, hr_warping_loss, lr_warping_loss, D_TA_loss,
               R_TA_loss, total_loss):
        self.num_examples += batch_size
        self.restoration_loss.append(restoration_loss * batch_size)
        self.recon_loss.append(recon_loss * batch_size)
        self.hr_warping_loss.append(hr_warping_loss * batch_size)
        self.lr_warping_loss.append(lr_warping_loss * batch_size)
        self.D_TA_loss.append(D_TA_loss * batch_size)
        self.R_TA_loss.append(R_TA_loss * batch_size)
        self.total_loss.append(total_loss * batch_size)

    def update_restoration_metric(self, output, y):
        self.psnr.append(RGB_PSNR(output, y))

    def update_recon_metric(self, output, y):
        self.recon_psnr.append(RGB_PSNR(output, y))

    def compute_mean(self, val_list):
        if len(val_list) == 0: return 0
        return np.sum(val_list) / self.num_examples

    def result_str(self, lr_D, lr_R, period_time):
        avg_total = self.compute_mean(self.total_loss)
        avg_recon = self.compute_mean(self.recon_loss)
        if lr_R == 0 or lr_R is None:  # Stage 1
            res = f"Recon: {avg_recon:.6f} | Total: {avg_total:.6f} | LR_D: {lr_D:.7f} | Time: {period_time:.2f}s"
        else:  # Stage 2
            avg_res = self.compute_mean(self.restoration_loss)
            res = f"Res: {avg_res:.6f} | Recon: {avg_recon:.6f} | LR_D: {lr_D:.7f} | LR_R: {lr_R:.7f} | Time: {period_time:.2f}s"
        return res

    def val_result_str(self, period_time):

        avg_psnr = np.mean(self.psnr) if self.psnr else 0
        avg_recon_psnr = np.mean(self.recon_psnr) if self.recon_psnr else 0
        return f"Val PSNR: {avg_psnr:.3f} | Recon PSNR: {avg_recon_psnr:.3f} | Time: {period_time:.2f}s"

    def write(self, string):
        print(string)
        if self.logFile:
            self.logFile.write(string + '\n')
            self.logFile.flush()

    def __del__(self):
        if hasattr(self, 'logFile') and self.logFile:
            self.logFile.close()


# --------------------------------------------

# --------------------------------------------
class TestReport:
    def __init__(self, base_dir=None):
        self.total_rgb_psnr = []
        self.total_ssim = []


    def update_metric(self, gt, output, filename):
        # Keep uint8 numpy path to avoid accidental value-range mismatch in PSNR.
        psnr = RGB_PSNR(output, gt)
        ssim_val = SSIM(output, gt)

        self.total_rgb_psnr.append(psnr)
        self.total_ssim.append(ssim_val)
        print(f"Image: {filename} | PSNR: {psnr:.3f} | SSIM: {ssim_val:.4f}")

    def print_final_result(self):
        print("=" * 30)
        print(f"Final Average PSNR: {np.mean(self.total_rgb_psnr):.3f}")
        print(f"Final Average SSIM: {np.mean(self.total_ssim):.4f}")
        print("=" * 30)


# --------------------------------------------

# --------------------------------------------
class SaveManager:
    def __init__(self, config):
        self.config = config

    def save_batch_images(self, src, batch_size, iter_step, prefix='step'):

        num = min(batch_size, 2)
        save_dir = self.config.log_dir
        os.makedirs(save_dir, exist_ok=True)

        for i in range(num):
            combined = []
            for img_tensor in src:

                img = denorm(img_tensor[i])  # [C, H, W]


                if img.shape[0] == 1:
                    img = img.squeeze(0)  # [H, W]


                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                else:

                    img = np.transpose(img, (1, 2, 0))
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

                combined.append(img)


            final_img = np.concatenate(combined, axis=1)


            filename = f"{prefix}_{iter_step:06d}_batch_{i}.png"
            cv2.imwrite(os.path.join(save_dir, filename), final_img)
