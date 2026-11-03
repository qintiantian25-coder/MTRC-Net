# MTRC-Net

**Motion-Guided Temporal Residual Compensation Network for Large Contiguous Blind-Pixel Restoration in Infrared Images**

## Abstract

Existing infrared blind-pixel restoration methods primarily rely on
single-frame spatial information and often result in blurred textures and loss
of structural details within large contiguous blind-pixel blocks due to
insufficient valid spatial context. To address this limitation, we propose
MTRC-Net, a motion-guided temporal residual compensation network. A spatial
reconstruction branch (Res) generates an initial reconstruction of the center
frame, while a temporal residual compensation module (TRCM) predicts signed
residuals using the spatial reconstruction result and neighboring-frame
observations aligned by an inter-frame motion alignment network (IMAN). An
independent blind-pixel detector (IBPD) provides a blind-pixel mask that
restricts temporal residual compensation to defective locations, thereby
preserving valid pixels. We construct two simulated datasets: a general
dataset covering seven blind-pixel defect patterns and a dedicated dataset
containing contiguous blind-pixel blocks. On the general dataset, MTRC-Net
achieves a full-image peak signal-to-noise ratio (PSNR) of 42.806 dB and a
blind-pixel PSNR of 29.217 dB. Under the most severe degradation setting of the
dedicated dataset (Q30, containing 30 blind-pixel blocks), MTRC-Net improves
full-image PSNR by 3.460 dB over Spatial Res, with more pronounced gains in
deeper blind-pixel regions. Experiments on a real infrared sequence further
demonstrate its potential for practical applications.

## Method

### Overall architecture

Given five consecutive grayscale infrared frames, the input sequence is

$$
\mathbf{X} = [I_{c-2}, I_{c-1}, I_c, I_{c+1}, I_{c+2}],
\tag{1}
$$

where $I_c$ is the center frame to be restored and the other four frames are
its neighboring observations.

IMAN processes $\mathbf{X}$ and produces multiframe features together with
initial inter-frame motion fields $f_Y$. Res processes only the center frame
and produces the spatial reconstruction

$$
Y_{\mathrm{Res}} = \mathcal{R}(I_c).
\tag{2}
$$

TRCM refines the motion estimates, aligns neighboring-frame observations, and
predicts a signed temporal residual relative to the spatial reconstruction:

$$
\Delta_T = \mathcal{F}_{\mathrm{TRCM}}(\mathbf{X}_T, Y_{\mathrm{Res}}),
\tag{3}
$$

where $\mathbf{X}_T$ denotes the motion-aligned neighboring-frame
observations. IBPD predicts a blind-pixel mask $M_b$. The final restored
center frame is

$$
\hat{I}_c = \mathrm{clip}\left(Y_{\mathrm{Res}} + M_b \odot \Delta_T,\;0,\;1\right),
\tag{4}
$$

where $\mathrm{clip}(\cdot)$ restricts intensities to $[0,1]$ and $\odot$
denotes elementwise multiplication. This formulation preserves the spatial
reconstruction as the primary estimate and applies temporal compensation only
where the predicted mask indicates a defective pixel.

### Inter-frame motion alignment network (IMAN)

IMAN uses a three-dimensional feature extractor followed by three successive
motion-guided cross-attention refinement (**MCAR**) stages. At refinement stage
$l$, the previous motion estimate $f^{(l-1)}$ warps the multiframe features
into the center-frame coordinate system:

$$
\mathbf{F}^l = \mathcal{W}\left(\mathbf{F}^{l-1}, f^{(l-1)}\right).
\tag{5}
$$

The aligned features are processed by cross-attention with the center-frame
features $F_c$, and a residual motion update predicts a correction:

$$
f^l = f^{(l-1)} + \Phi^l\left(F_c, f^{(l-1)}, \mathbf{F}^l\right),
\tag{6}
$$

where $\Phi^l$ is the residual motion update mapping. The updated motion and
refined features are passed to the next stage.

For supervision, the final motion representation is mapped to image
coordinates. Clean neighboring frames are warped into the center-frame
coordinate system:

$$
\tilde{I}^{gt}_t = \mathcal{W}\left(I^{gt}_t, f_{Y,t}\right),
\tag{7}
$$

where $t$ is the frame index and the center-frame motion field is set to zero.
Alignment errors are computed separately over blind-pixel and non-blind-pixel
regions to account for their strongly imbalanced pixel counts.

### Spatial reconstruction branch (Res)

Res uses only the center frame. Shallow features capture local spatial
relationships, while successive convolutions integrate information from a
broader neighborhood. The aggregated spatial features are mapped back to the
image domain to produce $Y_{\mathrm{Res}}$. Where sufficient valid spatial
context exists, Res provides a reliable initial reconstruction; deep inside
large contiguous blind-pixel blocks, the lack of valid observations can
smooth local structures, which motivates the temporal residual compensation.

### Temporal residual compensation module (TRCM)

IMAN's motion estimates are further refined by three successive multi-head
attention motion refinement (**MMAR**) stages. For each pixel in a contiguous
blind-pixel block, TRCM samples a $3 \times 3$ local patch around the
motion-corresponding location in each of the four neighboring frames
($t-2$, $t-1$, $t+1$, $t+2$), yielding 36 candidate observations per pixel:

$$
\mathbf{X}_T(p) = \left\{x_i^T(p)\right\}_{i=1}^{36}.
\tag{8}
$$

Collecting multiple candidates reduces dependence on any single unreliable
observation, since a motion-corresponding location may remain defective in a
neighboring frame or may be affected by alignment error. The candidate
observations, their intensity differences relative to $Y_{\mathrm{Res}}$, and
validity information are used to predict a signed residual $\Delta_T$. A
positive residual increases the reconstructed intensity, a negative residual
decreases it, and a residual near zero leaves the spatial reconstruction
largely unchanged.

During training, the target residual is constructed from the clean center
frame:

$$
\Delta_T^*(p) = I_c^{gt}(p) - Y_{\mathrm{Res}}(p).
\tag{9}
$$

### Independent blind-pixel detector (IBPD)

IBPD takes the spatial features from Res and the center frame as inputs. A
stop-gradient operation is applied to both inputs, so the detection loss can
use reconstruction features during the forward pass without updating the
reconstruction branch:

$$
Z = \mathrm{Concat}\left(\mathrm{SG}(F_{\mathrm{Res}}^b),\; \mathrm{SG}(I_c)\right),
\tag{10}
$$

where $\mathrm{SG}(\cdot)$ denotes stop-gradient and $\mathrm{Concat}(\cdot)$
denotes channel-wise concatenation.

Two parallel paths capture complementary spatial evidence. The Local Path uses
two successive $3 \times 3$ convolutions with ReLU, giving a $5 \times 5$
receptive field:

$$
F_L = \phi_{3\times3}\left(\phi_{3\times3}(Z)\right).
\tag{11}
$$

The Context Path uses two $3 \times 3$ dilated convolutions with dilation rates
2 and 4, giving a $13 \times 13$ receptive field:

$$
F_C = \phi_{3\times3,d=4}\left(\phi_{3\times3,d=2}(Z)\right).
\tag{12}
$$

The two feature maps are concatenated,

$$
F_{cat} = \mathrm{Concat}(F_L, F_C),
\tag{13}
$$

and a $3 \times 3$ convolution with ReLU followed by a $1 \times 1$ convolution
produces a single-channel response. A sigmoid gives the blind-pixel
probability map:

$$
P_b = \sigma\left(\mathrm{Conv}_{1\times1}\left(\mathrm{ReLU}\left(\mathrm{Conv}_{3\times3}(F_{cat})\right)\right)\right).
\tag{14}
$$

The binary mask is obtained by thresholding at $\tau_B = 0.5$:

$$
M_b(i,j) = \mathbf{1}\left[P_b(i,j) \ge \tau_B\right].
\tag{15}
$$

Enclosed holes in the binary mask are then filled to obtain the final
compensation mask $M_b$. This filling step improves the completeness of
contiguous blind-pixel regions without applying area or depth filtering.

### Loss functions

MTRC-Net uses separate supervision objectives for motion alignment, spatial
reconstruction, blind-pixel detection, and temporal residual compensation.

**Motion alignment loss.** Clean neighboring frames are warped into the
center-frame coordinate system, and normalized L1 alignment errors are
computed separately over blind-pixel and non-blind-pixel regions:

$$
\mathcal{L}_{align} = \frac{1}{2}\left(\mathcal{L}_{align}^{b} + \mathcal{L}_{align}^{nb}\right).
\tag{16}
$$

**Spatial reconstruction loss.** With $\Omega_b$ and $\Omega_{nb}$ denoting the
ground-truth blind and non-blind regions, region-normalized L1 losses are

$$
\mathcal{L}_{rec} = \lambda_b \mathcal{L}_1^{\Omega_b}\left(Y_{\mathrm{Res}}, I_c^{gt}\right)
+ \lambda_{nb} \mathcal{L}_1^{\Omega_{nb}}\left(Y_{\mathrm{Res}}, I_c^{gt}\right).
\tag{17}
$$

**Blind-pixel detection loss.** Binary cross-entropy is computed separately
over blind and non-blind regions and combined with equal weights:

$$
\mathcal{L}_{det} = \frac{1}{2}\left(\mathcal{L}_{BCE}^{b} + \mathcal{L}_{BCE}^{nb}\right).
\tag{18}
$$

Each regional term is normalized by its pixel count. Gradient isolation
prevents $\mathcal{L}_{det}$ from modifying the spatial representations
learned by Res.

**Temporal residual loss.** The predicted residual is supervised against the
target residual in blind-pixel regions, while unnecessary corrections in
non-blind regions are suppressed:

$$
\mathcal{L}_{TRC} = \mathcal{L}_1^{\Omega_T}\left(\Delta_T, \Delta_T^*\right)
+ \lambda_0 \mathcal{L}_1^{\bar{\Omega}_T}\left(\Delta_T, 0\right),
\tag{19}
$$

where $\Omega_T$ is the set of ground-truth blind pixels,
$\bar{\Omega}_T$ is the non-blind region, and $\lambda_0 = 0.2$.

## Datasets

The experimental data are constructed from consecutive infrared images with a
resolution of $640 \times 512$ pixels and single-channel intensities normalized
to $[0,1]$. Each sample uses five consecutive frames, with the center frame as
the restoration target; a sequence of $N$ frames therefore yields $N-4$ valid
samples.

### General blind-pixel dataset

The general dataset covers seven blind-pixel patterns: scattered blind pixels,
linear blind pixels, circular bright spots, localized irregular blind-pixel
clusters, large contiguous blind-pixel clusters, cross-shaped blind-pixel
clusters, and flickering blind pixels.

| Split | Sequences | Frames | Valid samples |
|---|---:|---:|---:|
| Training | 7 | 1085 | 1057 |
| Validation | 2 | 324 | 316 |
| Test | 6 | 485 | 461 |

### Large contiguous blind-pixel dataset

The dedicated dataset contains only contiguous blind-pixel blocks at four
degradation levels. The levels are nested: each higher level retains the
regions of the preceding level and adds more blocks.

| Level | Blind-pixel blocks | Average blind-pixel ratio |
|---|---:|---:|
| Q06 | 6 | ~0.67% |
| Q12 | 12 | ~1.35% |
| Q18 | 18 | ~2.02% |
| Q30 | 30 | ~3.40% |

Q30 is the degradation configuration used for the dedicated test set.

### Real infrared data

A real infrared sequence containing 128 consecutive frames is used for
qualitative comparison and no-reference evaluation. The sequence contains
abnormal pixel responses from actual imaging and has no clean ground truth.

## Training setup

MTRC-Net is implemented in PyTorch and trained on an NVIDIA RTX PRO 6000
Blackwell Workstation Edition GPU with the Adam optimizer, a batch size of 4,
and bfloat16 mixed precision. Training is stagewise:

| Stage | Objective | Patch size | Epochs |
|---|---|---:|---:|
| 1 | IMAN motion alignment pretraining | 320 x 320 | pretraining |
| 2 | Spatial reconstruction (Res) and blind-pixel detection (IBPD) | 128 x 128 | 600 |
| 3 | Temporal residual compensation (TRCM) | 224 x 224 | 10 |

At inference, the blind-pixel probability map is binarized at 0.5 and enclosed
holes are filled to obtain the final compensation mask.

## Evaluation metrics

For simulated data with ground truth, full-image **PSNR** and **SSIM** are
averaged across test images. Blind-region metrics are computed over the set
$\Omega$ of all ground-truth blind pixels and pooled across the test set. With
$N_B = |\Omega|$ and $e(p)$ the restoration error at pixel $p$ on the 8-bit
intensity scale,

$$
\mathrm{Blind\ PSNR} = 10 \log_{10}\left(\frac{255^2}{\frac{1}{N_B}\sum_{p \in \Omega} e(p)^2}\right),
\tag{20}
$$

$$
\mathrm{Blind\ OR@}\tau = \frac{100}{N_B}\sum_{p \in \Omega}\mathbf{1}\left[e(p) < \tau\right],
\tag{21}
$$

where $\tau \in \{5, 10, 20\}$. **Blind MAE** and **Blind RMSE** are computed
over the same pooled blind-pixel set.

For the large contiguous dataset, regional PSNR is additionally evaluated for
**Boundary**, **Interior**, and the interior-depth ranges **Depth 2-4**,
**Depth 4-6**, and **Depth >= 6**, using the same pooling strategy.

IBPD detection performance is reported as pixel-level precision, recall, and
F1-score, computed from true positives, false positives, and false negatives
pooled across the evaluated frames using the final compensation masks.

For real infrared images without ground truth, the no-reference metrics are
the residual outlier ratio $R_\tau$ (percentage of pixels whose absolute
residual magnitude exceeds $\tau$, with $\tau \in \{5, 10, 20, 30, 50\}$ on the
8-bit scale) and **LocalStd** (local intensity standard deviation). Lower
values indicate fewer residual outliers and reduced local intensity
fluctuations. Since these metrics cannot independently assess structural
fidelity, visual comparisons are also provided.

## Results

### Comparison on the general blind-pixel dataset

| Model | PSNR (dB) | SSIM | Blind MAE | Blind RMSE | Blind PSNR (dB) | OR@5 (%) | OR@10 (%) | OR@20 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Input | 17.690 | 0.5815 | 123.866 | 146.616 | 4.807 | 3.11 | 5.81 | 8.85 |
| Threshold-Median | 17.870 | 0.5968 | 108.682 | 137.497 | 5.365 | 13.27 | 16.17 | 18.87 |
| Gu | 19.782 | 0.7363 | 82.924 | 113.305 | 7.046 | 22.00 | 27.12 | 31.15 |
| SwinIR | 34.855 | 0.9857 | 6.010 | 21.555 | 21.460 | 85.57 | 90.31 | 94.05 |
| NAFNet | 34.922 | 0.9925 | 5.902 | 21.166 | 21.618 | 85.28 | 89.59 | 92.76 |
| AACNet | 35.591 | 0.9536 | 9.972 | 21.905 | 21.320 | 57.74 | 65.75 | 90.80 |
| LaMa | 31.519 | 0.9748 | 11.321 | 28.713 | 18.969 | 57.19 | 81.61 | 88.65 |
| MPRNet | 36.136 | 0.9947 | 4.766 | 19.876 | 22.164 | 89.17 | 92.53 | 95.33 |
| Spatial Res | 41.967 | 0.9968 | 2.224 | 9.343 | 28.722 | 92.30 | 94.88 | 97.00 |
| **MTRC-Net** | **42.806** | **0.9976** | **1.973** | **8.825** | **29.217** | **92.96** | **95.59** | **97.53** |

MTRC-Net improves full-image PSNR and Blind PSNR over MPRNet, the best
external baseline, by **6.670 dB** and **7.053 dB**, respectively. Compared
with Spatial Res, it improves full-image and Blind PSNR by **0.839 dB** and
**0.495 dB**, showing that neighboring-frame observations provide additional
benefits even when the spatial reconstruction is already strong.

### Comparison on the large contiguous blind-pixel dataset

Full-image PSNR (dB) under the four degradation levels:

| Model | Q06 | Q12 | Q18 | Q30 |
|---|---:|---:|---:|---:|
| Input | 27.368 | 24.351 | 22.443 | 20.101 |
| SwinIR | 36.124 | 33.105 | 30.783 | 28.324 |
| NAFNet | 34.703 | 31.592 | 29.102 | 26.152 |
| AACNet | 35.337 | 32.236 | 29.618 | 27.129 |
| LaMa | 35.806 | 32.661 | 30.034 | 27.686 |
| MPRNet | 34.105 | 30.910 | 28.512 | 25.930 |
| Spatial Res | 36.360 | 33.310 | 30.980 | 29.380 |
| **MTRC-Net** | **39.856** | **36.709** | **34.712** | **32.840** |

MTRC-Net outperforms all compared methods at every severity level. Relative
to Spatial Res, the improvements range from **3.399 dB** to **3.732 dB**; at
Q30, the gain is **3.460 dB**.

Regional PSNR (dB) under Q30 degradation:

| Model | Interior | Depth 2-4 | Depth 4-6 | Depth >= 6 | Boundary |
|---|---:|---:|---:|---:|---:|
| Input | 5.286 | 5.220 | 5.306 | 5.352 | 5.242 |
| SwinIR | 12.418 | 18.247 | 14.131 | 9.076 | 24.867 |
| NAFNet | 10.181 | 13.467 | 10.201 | 8.029 | 21.220 |
| AACNet | 10.307 | 14.877 | 10.039 | 7.930 | 23.211 |
| LaMa | 13.421 | 13.072 | 13.317 | 13.980 | 10.964 |
| MPRNet | 9.959 | 16.089 | 10.740 | 6.852 | 24.765 |
| Spatial Res | 13.951 | 18.397 | 14.213 | 11.357 | 24.986 |
| **MTRC-Net** | **17.166** | **20.651** | **17.295** | **14.895** | **26.147** |

MTRC-Net improves the entire block interior from 13.951 dB to 17.166 dB, a
gain of **3.215 dB**. The gain increases with depth, reaching **3.538 dB** at
Depth >= 6, compared with **1.161 dB** at the boundary. This indicates that
motion-aligned neighboring-frame observations are particularly beneficial in
deep blind-pixel regions, where spatial reconstruction alone is less reliable.

### Ablation and component analysis

Ablation under Q30 degradation (PSNR in dB):

| Model | PSNR | Interior | Depth 2-4 | Depth 4-6 | Depth >= 6 | Boundary |
|---|---:|---:|---:|---:|---:|---:|
| Spatial Res | 29.380 | 13.951 | 18.397 | 14.213 | 11.357 | 24.986 |
| Without Motion Alignment | 28.684 | 13.059 | 17.782 | 13.522 | 10.328 | 24.613 |
| **MTRC-Net** | **32.840** | **17.166** | **20.651** | **17.295** | **14.895** | **26.147** |

Without Motion Alignment reaches 28.684 dB, **0.696 dB lower** than Spatial
Res, indicating that unaligned neighboring-frame observations can introduce
inaccurate corrections. MTRC-Net outperforms Without Motion Alignment by
**4.156 dB** in full-image PSNR. The corresponding gains at Depth 2-4,
Depth 4-6, and Depth >= 6 are **2.869 dB**, **3.773 dB**, and **4.567 dB**,
respectively, highlighting the importance of motion alignment in deeper
blind-pixel regions.

### Blind-pixel detection performance

IBPD is evaluated on 266 selected center frames from each of the General and
Q30 datasets, using the final compensation masks:

| Dataset | Precision (%) | Recall (%) | F1-score (%) |
|---|---:|---:|---:|
| General | 94.70 | 99.70 | 97.14 |
| Q30 | 97.04 | 99.29 | 98.15 |

IBPD identifies scattered blind pixels on the general dataset while
maintaining the spatial coverage and shapes of large contiguous blocks under
Q30 degradation. Missed detections may limit temporal compensation within
large contiguous blind-pixel blocks.

### Experiments on real infrared images

No-reference comparison on the 128-frame real infrared sequence:

| Method | R5 (%) | R10 (%) | R20 (%) | R30 (%) | R50 (%) | LocalStd |
|---|---:|---:|---:|---:|---:|---:|
| Input | 18.027 | 10.561 | 5.314 | 3.070 | 1.412 | 10.239 |
| Threshold-Median | 17.426 | 10.124 | 4.987 | 2.846 | 1.253 | 9.832 |
| Gu | 16.982 | 9.763 | 4.623 | 2.597 | 1.082 | 9.314 |
| LaMa | 15.864 | 9.127 | 4.186 | 1.953 | 0.674 | 8.416 |
| SwinIR | 16.173 | 9.218 | 4.132 | 1.946 | 0.592 | 8.297 |
| NAFNet | 16.662 | 9.443 | 4.243 | 2.053 | 0.583 | 8.329 |
| AACNet | 15.592 | 8.976 | 4.084 | 1.864 | 0.547 | 8.183 |
| MPRNet | 15.238 | 8.714 | 3.956 | 1.782 | 0.512 | 8.046 |
| Spatial Res | 12.486 | 6.873 | 3.127 | 1.394 | 0.386 | 7.742 |
| **MTRC-Net** | **11.637** | **6.284** | **2.784** | **1.218** | **0.329** | **7.619** |

MTRC-Net achieves the lowest residual anomaly ratios at all evaluated
thresholds and the lowest LocalStd. Compared with Spatial Res, it further
reduces R5 from 12.486% to 11.637%, indicating that temporal residual
compensation helps suppress residual anomalies beyond spatial reconstruction.

## Conclusion

MTRC-Net restores large contiguous blind-pixel regions by combining a
center-frame spatial reconstruction with motion-aligned temporal residuals.
IMAN establishes inter-frame correspondences, TRCM predicts position-dependent
signed corrections, and IBPD confines compensation to defective locations
through a gradient-isolated detection branch. Experiments on the general and
large contiguous datasets, together with the real infrared sequence, show that
motion-aligned neighboring-frame observations improve restoration especially
in deep blind-pixel regions. Future work will focus on more lightweight and
efficient multiframe restoration and on datasets that better reflect real
blind-pixel distributions.
