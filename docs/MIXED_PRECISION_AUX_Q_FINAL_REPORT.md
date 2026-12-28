# MTRC-IPT V0.2 混合精度推理最终报告（MIXED_PRECISION_AUX_Q_FINAL_REPORT）

- 生成时间（UTC）：2026-12-28T01:44:05Z
- 结果根目录：`/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z`
- 工作区：`/root/Qtt/MTRC-IPT-PaperFinalization-20261226`
- 锁定的最终模型：Block AUX-Q E10 checkpoint SHA256 `10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a`
- 配置 `inference.cfg` SHA256 `562b0600b3c1fac65f3432fed5a208064baa88bfc353bd5cf2dfcfc5d79de579`；参数量 9,958,678（trainable 3,546,187；head 35,905；aux_proj 10,368），权重/缓冲全程 FP32
- 策略锁：`/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/POLICY_LOCK.json` SHA256 `3921d6359fd7c24eee1421135d4bcbb026da140f9c19ce039c45a8cd2f887292`；锁定策略 `C1_FP16_TRUNK`
- 验证数据：316 Block-v1 验证中心，manifest SHA256 `2e453532ada35d1c434a9ea943094dcbd553a264f4e4026d8b384da3c4ca7612`
- 正式 Test：Q30 461 中心（canonical manifest SHA256 `5efef08dff4de7e5dd46bef937634602da0b6badeee0f7089d36cb13c7c93e72`，digest `40a0e60d6c7505745e838a1f608c46adf63abe170f0c1e9ecf2698a0bbcaf14c`），仅运行锁定策略一次

## 执行摘要

- FP32-FAST 源依赖 CPU 审计：`all_checks_passed=True`；固定 2 中心 smoke 逐位等价：通过；316 验证中心等价门禁：`True`（mismatch_count=0）。
- 三个预注册混合候选验证门禁：C1_FP16_TRUNK=True，C2_BF16_TRUNK=False，C3_BF16_TRUNK_NBRFEAT=False。
- 按授权规则（通过全部精度门禁的候选中按验证集统一端到端平均耗时最快；仅耗时完全相同时选峰值 allocated 更低、再按 C1→C2→C3）锁定策略：`C1_FP16_TRUNK`（选择模式 `fastest_passing_mixed_by_validation_mean_e2e`）。
- Q30 正式 Test（锁定策略）：`test_passed=True`；正式论文策略：`C1_FP16_TRUNK`。
- Q30 Test Full pooled PSNR：锁定策略 33.200185 dB vs 封存 FP32 参考 33.199657 dB（差 0.000529 dB）。
- 合并验证（316 帧，含 245 帧崩溃前保留行 + 71 帧续跑，见附录 A）：全部门禁与逐帧指标覆盖 316 中心；特征动态范围/精确直方图为续跑 71 帧范围并已显式标注。

## 1. 验证集准确率与效率（全部策略，316 中心）

### 1.1 验证协议与门禁

- 数据：316 Block-v1 验证中心（manifest SHA256 `2e453532ada35d1c434a9ea943094dcbd553a264f4e4026d8b384da3c4ca7612`）；输入 512×640、5 帧窗口、batch 1、`paper_fill` 阈值 0.5；权重 FP32 存储；TF32-off / cuDNN deterministic（seed 1234）。
- 精度口径：Block float32 prediction×255 vs uint8 GT，float64 SSE，pooled PSNR，8 区域；SSIM 为 uint8 取整逐图 SSIM 算术平均（额外稳定门禁）。
- 预注册门禁：Y_Res 逐位相等；B_pred/M_b 改变像素=0；Full pooled PSNR 下降 ≤0.01 dB；其余 7 区域各下降 ≤0.05 dB；平均 SSIM 下降 ≤0.0001；最差单帧 Full PSNR 下降 ≤0.05 dB；无 NaN/Inf；确定性 smoke 最大差 ≤1e-6；全部受保护算子 dtype=float32；权重/身份不变。

### 1.2 八区域 pooled PSNR 与 SSIM

| Policy | Full | Blind | Interior | Depth 2-4 | Depth 4-6 | Depth >=6 | Boundary | Non-blind | SSIM mean |
|---|---|---|---|---|---|---|---|---|---|
| original_fp32 | 33.03463 | 18.38981 | 17.41629 | 21.91533 | 17.88125 | 14.68391 | 27.52895 | 55.99852 | 0.9860698 |
| FP32_FAST | 33.03463 | 18.38981 | 17.41629 | 21.91533 | 17.88125 | 14.68391 | 27.52895 | 55.99852 | 0.9860698 |
| C1_FP16_TRUNK | 33.03443 | 18.38961 | 17.41606 | 21.91570 | 17.88089 | 14.68360 | 27.52978 | 55.99768 | 0.9860683 |
| C2_BF16_TRUNK | 33.03486 | 18.39007 | 17.41675 | 21.92617 | 17.88227 | 14.68174 | 27.52200 | 55.99299 | 0.9860564 |
| C3_BF16_TRUNK_NBRFEAT | 33.03484 | 18.39005 | 17.41675 | 21.92569 | 17.88219 | 14.68188 | 27.52120 | 55.99267 | 0.9860563 |

### 1.3 门禁逐项结果（混合候选与 FP32-FAST）

| Policy | Y_Res 逐位相等 | B_pred 改变像素 | M_b 改变像素 | Full drop (dB) | 其余区域最大 drop (dB) | SSIM drop | 最差单帧 drop (dB) | max|ΔY_final| | 受保护 dtype float32 | 全部通过 |
|---|---|---|---|---|---|---|---|---|---|---|
| FP32_FAST | 是 | 0 | 0 | 0（逐位等价） | 0 | 0 | 0 | 0 | 是 | 是 |
| C1_FP16_TRUNK | 是 | 0 | 0 | 0.000201 | 0.000840 | 0.00000153 | 0.025784 | 0.147940 | 是 | 是 |
| C2_BF16_TRUNK | 是 | 0 | 0 | -0.000229 | 0.006951 | 0.00001344 | 0.129730 | 0.223318 | 是 | 否 |
| C3_BF16_TRUNK_NBRFEAT | 是 | 0 | 0 | -0.000209 | 0.007743 | 0.00001347 | 0.130221 | 0.223189 | 是 | 否 |

- `max|ΔY_final| > 0.10` 诊断警告候选：['C1_FP16_TRUNK', 'C2_BF16_TRUNK', 'C3_BF16_TRUNK_NBRFEAT']（按计划仅披露，不自动通过 Test；具体最大值：C1_FP16_TRUNK=0.147940，C2_BF16_TRUNK=0.223318，C3_BF16_TRUNK_NBRFEAT=0.223189）。
- 受保护 dtype 观测范围：续跑帧 245..315 直接观测全部受保护键为 `torch.float32`；崩溃前 245 帧未保留逐帧 dtype 记录（同一冻结代码路径与相同权重，见附录 A）。

### 1.4 验证效率（316 帧逐帧端到端时间与显存峰值）

| Policy | Mean (ms) | Median (ms) | P95 (ms) | Std (ms) | Speedup vs original | Peak alloc max (MiB) | Peak alloc mean (MiB) | Peak reserved max (MiB) |
|---|---|---|---|---|---|---|---|---|
| original_fp32 | 3655.65 | 3689.07 | 3739.53 | 91.85 | 1.0000 | 21967.6 | 20512.7 | 31762.0 |
| FP32_FAST | 3120.68 | 3145.20 | 3189.45 | 76.13 | 1.1714 | 22266.8 | 20634.0 | 31762.0 |
| C1_FP16_TRUNK | 2368.40 | 2384.69 | 2412.70 | 54.02 | 1.5435 | 14269.1 | 12495.2 | 31762.0 |
| C2_BF16_TRUNK | 2329.78 | 2348.73 | 2378.42 | 55.70 | 1.5691 | 14495.4 | 12616.0 | 31762.0 |
| C3_BF16_TRUNK_NBRFEAT | 1844.16 | 1859.49 | 1881.19 | 46.36 | 1.9823 | 14722.3 | 12667.2 | 31762.0 |

- 验证计时口径：输入 xg 在计时前已驻留 GPU（每帧 5 个策略共享同一 xg，H2D 不计入逐帧时间）；计时范围=完整策略前向 + `Y_final.clamp` + CPU 拷贝 + uint8 转换 + CUDA synchronize；不含评分/CSV 写入。统一复杂度基准（第 5 节）及 Q30 Test 计时包含 CPU 输入 H2D。
- 崩溃前 245 帧的逐帧计时/峰值行原样保留；续跑 71 帧使用相同预热（10 次）与计时口径；续跑前执行 frame 244 新进程 seam check：最大差 0.0（逐位一致）。
- 显存峰值说明：续跑脚本为逐帧保留全部策略捕获张量以完成跨策略差分/精确性检查，续跑帧的 peak allocated 相对崩溃前同策略（original ~20.1 GiB、混合 ~12.1 GiB）偏高（合并表 original 21,968 MiB、C1 14,269 MiB）；该验证峰值不用于筛选（唯一通过候选 C1，耗时无平局），锁定后统一复杂度基准给出干净的单策略峰值（第 5 节）。

### 1.5 区域 PSNR 下降（候选相对 original FP32，pooled）

| Policy | Full | Blind | Interior | Depth 2-4 | Depth 4-6 | Depth >=6 | Boundary | Non-blind |
|---|---|---|---|---|---|---|---|---|
| C1_FP16_TRUNK | 0.00020 | 0.00020 | 0.00023 | -0.00037 | 0.00037 | 0.00031 | -0.00083 | 0.00084 |
| C2_BF16_TRUNK | -0.00023 | -0.00026 | -0.00046 | -0.01084 | -0.00101 | 0.00217 | 0.00695 | 0.00553 |
| C3_BF16_TRUNK_NBRFEAT | -0.00021 | -0.00024 | -0.00046 | -0.01036 | -0.00094 | 0.00202 | 0.00774 | 0.00585 |

### 1.6 最差单帧与最差区域

| Policy | 最差单帧 Full drop (dB) | 帧 (ref→cand PSNR) | 最差区域 drop | max|ΔY_final| | max|Δ(D,V,Q)| |
|---|---|---|---|---|---|
| C1_FP16_TRUNK | 0.02578 | 001/17.png (38.3224→38.2966) | Boundary 0.06584 dB @ 001/80.png | 0.147940 @ 002/26.png | 1464.933960 (D) @ 002/14.png |
| C2_BF16_TRUNK | 0.12973 | 001/18.png (38.3874→38.2577) | Boundary 0.56008 dB @ 001/86.png | 0.223318 @ 002/9.png | 3355.153076 (D) @ 002/3.png |
| C3_BF16_TRUNK_NBRFEAT | 0.13022 | 001/18.png (38.3874→38.2572) | Boundary 0.56060 dB @ 001/86.png | 0.223189 @ 002/9.png | 3355.153076 (D) @ 002/3.png |

### 1.7 输出差异分布

**(a) 续跑帧（245..315，71 帧）精确直方图（Y_final 与 Δ_T）**：

| Policy | [0.0,1e-06) | [1e-06,1e-05) | [1e-05,0.0001) | [0.0001,0.001) | [0.001,0.01) | [0.01,0.05) | [0.05,0.1) | [0.1,0.25) | [0.25,0.5) | [0.5,1.0) | mean_abs | rms | max_abs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1_FP16_TRUNK | 0.966786 | 0.002150 | 0.008191 | 0.013071 | 0.009582 | 0.000220 | 0.000001 | 0.000000 | 0.000000 | 0.000000 | 0.00003545 | 0.00040021 | 0.147940 |
| C2_BF16_TRUNK | 0.966531 | 0.000368 | 0.002971 | 0.009936 | 0.013960 | 0.006114 | 0.000114 | 0.000006 | 0.000000 | 0.000000 | 0.00018539 | 0.00184512 | 0.223318 |
| C3_BF16_TRUNK_NBRFEAT | 0.966530 | 0.000368 | 0.002970 | 0.009931 | 0.013961 | 0.006120 | 0.000114 | 0.000006 | 0.000000 | 0.000000 | 0.00018546 | 0.00184489 | 0.223189 |

**(b) 全部 316 帧逐帧输出差异分布（来自逐帧 CSV/new rows；mean/RMS/max 的逐帧分位数）**：

| Policy | 逐帧 mean_abs (mean/median/P95/max) | 逐帧 rms (mean/median/P95/max) | 逐帧 max_abs (mean/median/P95/max) |
|---|---|---|---|
| C1_FP16_TRUNK | 0.00002857/0.00002741/0.00003953/0.00004708 | 0.00031580/0.00030528/0.00044340/0.00059080 | 0.02317556/0.02057314/0.04338444/0.14793983 |
| C2_BF16_TRUNK | 0.00015211/0.00014687/0.00020470/0.00023657 | 0.00154500/0.00154127/0.00199095/0.00233215 | 0.08224194/0.07719961/0.12946955/0.22331756 |
| C3_BF16_TRUNK_NBRFEAT | 0.00015212/0.00014692/0.00020471/0.00023659 | 0.00154488/0.00154144/0.00199110/0.00233128 | 0.08219106/0.07718626/0.12898839/0.22318858 |

说明：exact bin histograms 仅续跑 71 帧可得（崩溃前 245 帧的逐帧数值已在 CSV 中但像素级直方图计数未落盘）；全部 316 帧的逐帧 mean/RMS/max 分布完整可得。

### 1.8 邻居 IBPD 概率差异与 D/V/Q 数值变化（全 316 帧）

| Policy | Key | Max abs diff | Mean abs diff | RMS diff | Max rel L2 | 非零帧/总帧 | equal_all |
|---|---|---|---|---|---|---|---|
| FP32_FAST | neighbor_probs | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| FP32_FAST | center_prob | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| FP32_FAST | D | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| FP32_FAST | V | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| FP32_FAST | Q | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| FP32_FAST | out_Y_final | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| FP32_FAST | out_delta_T | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| FP32_FAST | out_Y_Res | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| C1_FP16_TRUNK | neighbor_probs | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| C1_FP16_TRUNK | center_prob | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| C1_FP16_TRUNK | D | 1464.93395996 | 0.00882778 | 0.50902359 | 0.11709733 | 316/316 | 否 |
| C1_FP16_TRUNK | V | 1.00000000 | 0.00037981 | 0.01948880 | 0.04240073 | 316/316 | 否 |
| C1_FP16_TRUNK | Q | 1.00000000 | 0.00091776 | 0.01263572 | 0.07222752 | 316/316 | 否 |
| C1_FP16_TRUNK | out_Y_final | 0.14793983 | 0.00002857 | 0.00032275 | 0.00204253 | 316/316 | 否 |
| C1_FP16_TRUNK | out_delta_T | 0.17943978 | 0.00009616 | 0.00070432 | 0.01717023 | 316/316 | 否 |
| C1_FP16_TRUNK | out_Y_Res | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| C2_BF16_TRUNK | neighbor_probs | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| C2_BF16_TRUNK | center_prob | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| C2_BF16_TRUNK | D | 3355.15307617 | 0.05829406 | 2.91351172 | 0.53542217 | 316/316 | 否 |
| C2_BF16_TRUNK | V | 1.00000000 | 0.00142144 | 0.03770193 | 0.06454109 | 316/316 | 否 |
| C2_BF16_TRUNK | Q | 1.00000000 | 0.00734185 | 0.06327228 | 0.33851479 | 316/316 | 否 |
| C2_BF16_TRUNK | out_Y_final | 0.22331756 | 0.00015211 | 0.00156495 | 0.00808624 | 316/316 | 否 |
| C2_BF16_TRUNK | out_delta_T | 0.45582071 | 0.00034552 | 0.00225321 | 0.05612710 | 316/316 | 否 |
| C2_BF16_TRUNK | out_Y_Res | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| C3_BF16_TRUNK_NBRFEAT | neighbor_probs | 0.75814247 | 0.00019470 | 0.00367915 | 0.02688711 | 316/316 | 否 |
| C3_BF16_TRUNK_NBRFEAT | center_prob | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |
| C3_BF16_TRUNK_NBRFEAT | D | 3355.15307617 | 0.05829406 | 2.91351172 | 0.53542217 | 316/316 | 否 |
| C3_BF16_TRUNK_NBRFEAT | V | 1.00000000 | 0.00142144 | 0.03770193 | 0.06454109 | 316/316 | 否 |
| C3_BF16_TRUNK_NBRFEAT | Q | 1.00000000 | 0.00742082 | 0.06332915 | 0.33858505 | 316/316 | 否 |
| C3_BF16_TRUNK_NBRFEAT | out_Y_final | 0.22318858 | 0.00015212 | 0.00156482 | 0.00808879 | 316/316 | 否 |
| C3_BF16_TRUNK_NBRFEAT | out_delta_T | 0.45581362 | 0.00034562 | 0.00225306 | 0.05612806 | 316/316 | 否 |
| C3_BF16_TRUNK_NBRFEAT | out_Y_Res | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0/316 | 是 |

说明：D/V/Q/neighbor_probs/out_Y_final 的 mean/RMS/rel-L2 覆盖全 316 帧（部分帧由保存的逐帧 CSV 重放，见附录 A）；center_prob/fx/delta_scale/warped_X/trc_candidate/head_out/aux_input 在崩溃前 CSV 仅保存 max diff，故其 max/frames/equal 覆盖 316 帧、mean/RMS 为续跑 71 帧范围；`out_blind_detect/out_res` 的聚合仅续跑 71 帧（二进制掩膜由 B_pred/M_b 全 316 帧零改变覆盖）。

### 1.9 候选特征动态范围（续跑帧 245..315，71 帧；原始值统计）

说明：崩溃前 245 帧的 raw 特征张量未落盘（内存中统计量随宿主 BSOD 丢失），下表动态范围来自续跑 71 帧的完整 Capture；全 316 帧的逐帧差异统计见 1.8。

**C1_FP16_TRUNK**

| Key | min | max | abs_max | RMS | nonzero frac | dtypes | finite |
|---|---|---|---|---|---|---|---|
| D | -1.07954 | 3617.64893 | 3617.64893 | 13.09694 | 0.96924 | torch.float32 | 是 |
| V | 0.00000 | 1.00000 | 1.00000 | 0.98450 | 0.96924 | torch.float32 | 是 |
| Q | 0.00000 | 1.00000 | 1.00000 | 0.20122 | 0.96924 | torch.float32 | 是 |
| neighbor_probs | 0.00000 | 1.00000 | 1.00000 | 0.17730 | 1.00000 | torch.float32 | 是 |
| center_prob | 0.00000 | 1.00000 | 1.00000 | 0.17734 | 1.00000 | torch.float32 | 是 |
| fx | -42.49498 | 50.59222 | 50.59222 | 7.12208 | 1.00000 | torch.float32 | 是 |
| delta_scale | 0.39094 | 3618.65674 | 3618.65674 | 20.46210 | 1.00000 | torch.float32 | 是 |
| warped_X | 0.00000 | 1.00000 | 1.00000 | 0.28334 | 0.49830 | torch.float32 | 是 |
| trc_candidate | -0.84082 | 1.04905 | 1.04905 | 0.37937 | 1.00000 | torch.float32 | 是 |
| head_out | -1.00000 | 0.00511 | 1.00000 | 0.05289 | 1.00000 | torch.float32 | 是 |
| aux_input | 0.00000 | 1.00000 | 1.00000 | 0.20122 | 0.96924 | torch.float32 | 是 |
| out_Y_Res | 0.00000 | 1.00000 | 1.00000 | 0.38966 | 0.98862 | torch.float32 | 是 |
| out_delta_T | -1.00000 | 0.00511 | 1.00000 | 0.05289 | 1.00000 | torch.float32 | 是 |
| out_Y_final | 0.00000 | 1.00000 | 1.00000 | 0.38009 | 0.98804 | torch.float32 | 是 |
| out_M_b | 0.00000 | 1.00000 | 1.00000 | 0.18589 | 0.03456 | torch.float32 | 是 |

**C2_BF16_TRUNK**

| Key | min | max | abs_max | RMS | nonzero frac | dtypes | finite |
|---|---|---|---|---|---|---|---|
| D | -1.07940 | 3793.34644 | 3793.34644 | 13.64708 | 0.97043 | torch.float32 | 是 |
| V | 0.00000 | 1.00000 | 1.00000 | 0.98510 | 0.97043 | torch.float32 | 是 |
| Q | 0.00000 | 1.00000 | 1.00000 | 0.20120 | 0.97043 | torch.float32 | 是 |
| neighbor_probs | 0.00000 | 1.00000 | 1.00000 | 0.17730 | 1.00000 | torch.float32 | 是 |
| center_prob | 0.00000 | 1.00000 | 1.00000 | 0.17734 | 1.00000 | torch.float32 | 是 |
| fx | -44.03910 | 50.48359 | 50.48359 | 7.14246 | 1.00000 | torch.float32 | 是 |
| delta_scale | 0.39336 | 4085.37744 | 4085.37744 | 21.85178 | 1.00000 | torch.float32 | 是 |
| warped_X | 0.00000 | 1.00000 | 1.00000 | 0.28255 | 0.49833 | torch.float32 | 是 |
| trc_candidate | -0.86528 | 1.05307 | 1.05307 | 0.37935 | 1.00000 | torch.float32 | 是 |
| head_out | -1.00000 | 0.00505 | 1.00000 | 0.05295 | 1.00000 | torch.float32 | 是 |
| aux_input | 0.00000 | 1.00000 | 1.00000 | 0.20120 | 0.97043 | torch.float32 | 是 |
| out_Y_Res | 0.00000 | 1.00000 | 1.00000 | 0.38966 | 0.98862 | torch.float32 | 是 |
| out_delta_T | -1.00000 | 0.00505 | 1.00000 | 0.05295 | 1.00000 | torch.float32 | 是 |
| out_Y_final | 0.00000 | 1.00000 | 1.00000 | 0.38007 | 0.98804 | torch.float32 | 是 |
| out_M_b | 0.00000 | 1.00000 | 1.00000 | 0.18589 | 0.03456 | torch.float32 | 是 |

**C3_BF16_TRUNK_NBRFEAT**

| Key | min | max | abs_max | RMS | nonzero frac | dtypes | finite |
|---|---|---|---|---|---|---|---|
| D | -1.07940 | 3793.34644 | 3793.34644 | 13.64708 | 0.97043 | torch.float32 | 是 |
| V | 0.00000 | 1.00000 | 1.00000 | 0.98510 | 0.97043 | torch.float32 | 是 |
| Q | 0.00000 | 1.00000 | 1.00000 | 0.20145 | 0.97043 | torch.float32 | 是 |
| neighbor_probs | 0.00000 | 1.00000 | 1.00000 | 0.17743 | 1.00000 | torch.float32 | 是 |
| center_prob | 0.00000 | 1.00000 | 1.00000 | 0.17734 | 1.00000 | torch.float32 | 是 |
| fx | -44.03910 | 50.48359 | 50.48359 | 7.14246 | 1.00000 | torch.float32 | 是 |
| delta_scale | 0.39336 | 4085.37744 | 4085.37744 | 21.85178 | 1.00000 | torch.float32 | 是 |
| warped_X | 0.00000 | 1.00000 | 1.00000 | 0.28255 | 0.49833 | torch.float32 | 是 |
| trc_candidate | -0.86528 | 1.05307 | 1.05307 | 0.37935 | 1.00000 | torch.float32 | 是 |
| head_out | -1.00000 | 0.00506 | 1.00000 | 0.05295 | 1.00000 | torch.float32 | 是 |
| aux_input | 0.00000 | 1.00000 | 1.00000 | 0.20145 | 0.97043 | torch.float32 | 是 |
| out_Y_Res | 0.00000 | 1.00000 | 1.00000 | 0.38966 | 0.98862 | torch.float32 | 是 |
| out_delta_T | -1.00000 | 0.00506 | 1.00000 | 0.05295 | 1.00000 | torch.float32 | 是 |
| out_Y_final | 0.00000 | 1.00000 | 1.00000 | 0.38007 | 0.98804 | torch.float32 | 是 |
| out_M_b | 0.00000 | 1.00000 | 1.00000 | 0.18589 | 0.03456 | torch.float32 | 是 |

- Scope 元数据：`{"resumed_frames": 71, "unavailable_partial_frames": 245, "note": "raw feature dynamic-range samples for frames 0..244 were in-memory only and lost in host BSOD; per-frame diff stats cover all 316"}`

### 1.10 固定工程 smoke（2 中心，确定性/回退检查）

| Policy | FP32-FAST 最大失配 | 确定性最大差 | smoke Full PSNR (2帧) | smoke Blind PSNR (2帧) | smoke SSIM (2帧) |
|---|---|---|---|---|---|
| original_fp32 |  | 0.000000000 | 36.90137/29.60141 | 22.26160/14.96235 | 0.988289/0.979527 |
| FP32_FAST | 0.000000 | 0.000000000 | 36.90137/29.60141 | 22.26160/14.96235 | 0.988289/0.979527 |
| C1_FP16_TRUNK |  | 0.000000000 | 36.89377/29.60022 | 22.25390/14.96117 | 0.988241/0.979524 |
| C2_BF16_TRUNK |  | 0.000000000 | 36.85374/29.63256 | 22.21365/14.99370 | 0.988243/0.979628 |
| C3_BF16_TRUNK_NBRFEAT |  | 0.000000000 | 36.85343/29.63233 | 22.21333/14.99347 | 0.988243/0.979628 |

## 2. FP32-FAST 等价性证据与实际加速

### 2.1 CPU/源码依赖审计

- `/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/fp32_fast_audit/dependency_audit.json`：`all_checks_passed=True`
  - `trcm_forward_ignores_KR`：True — models/stage3_trcm.py::TRCM.forward (line ~171) never reads KR; r_conv output is passed only as KR.
  - `mgafnet_stage2_restoration_inputs`：True — models/model.py::MGAFNet.forward stage-2 call: restoration_network(x, F, f, KD, ...).
  - `brnet_spatial_dead_branches_do_not_feed_active_outputs`：True — AST def-use of BRNet_SemanticStage2_Spatial.forward: F_all->anchor, raw_blind_res/blind_gate/blind_mask/base_* feed only overwritten return fields; none reach res, f_X_final, warped_X, fdf_output, blind_feat or blind_detect.
  - `mtrc_paper_fusion_ignores_dead_branches`：True — models/mtrc_net.py::MTRCNet._paper_fusion uses only c['blind_detect'], c['res'], c.get('direct'), c['delta_T'] plus _fill_only_mask/clamp; no dead branch names.
  - `trcm_restoration_paper_fill_cache_fields`：True — models/stage3_trcm.py::TRCMRestorationNet.forward calls neighbor_probabilities, super().forward, and returns fields; MTRCNet.forward overwrites output/Y_final/M_b via _paper_fusion from cache blind_detect/res/delta_T/direct.
  - `mtrc_cache_keys_unchanged`：True — models/mtrc_net.py::MTRCNet.forward caches blind_detect/res/delta_T/delta_T_res/direct and calls _paper_fusion.
  - `fast_path_active_calls_preserved_and_dead_calls_absent`：True — auxq_mixed_precision/core.py::fast_forward_aux_q calls all active modules/hooks and contains no dead-branch module calls.
  - `fast_path_preserves_hooks_and_caches`：True — fast_forward_aux_q calls rn.res_conv2, rn.f_conv3, rn._prepare_fx, rn.fdf and populates _bv1_cache/_trc_candidate/_trc_delta/_res_baseline exactly for downstream mtrc_outputs/_paper_fusion.
  - `original_fp32_path_unchanged_in_new_code`：True — core.infer_policy delegates original_fp32 to untouched inference.mtrc_inference.infer_window; fast path is opt-in only.
- 跳过的死分支（仅在 paper_fill 最终输出不使用、且原默认 FP32 路径不变）：IMAN.f_conv/f_Y (stage-2 does not consume f_Y)；IMAN.a_conv/anchor_D (stage-2 does not consume anchor_D)；BRNet F_all=feature_extractor(x) and anchor=a_conv(F_all) (paper_fill does not consume anchor/F_sharp_R)；BRNet r_conv(KR) (TRCM.forward ignores KR)；BRNet raw_blind_res=blind_res_conv2(blind_feat), blind_gate=sigmoid(blind_gate_conv(blind_feat)), base_alpha/base_beta/blind_res_scale, blind_res, blind_area_fill, output/y_trc, final_blind_mask, base_output, base_fill (MTRCNet._paper_fusion overwrites output/Y_final/M_b from blind_detect/res/delta_T)
- 保留的活跃路径：IMAN feature_extractor + MMAR_blocks + d_conv (F, KD, f)；neighbor_probabilities/neighbor_probabilities_c3 (4 neighbor frame_probability calls)；center feature_extractor + SRB_blocks + res_conv1/res_conv2/upsample (Y_Res)；MGDF feature_extractor + mgdf_MMAR_blocks + mgdf_f_conv1 + mgdf_d_conv；f_conv2, bwarp(x,f_X_initial), f_conv3, _prepare_fx, bwarp(x,f_X_final), fdf/TCM (D,V,Q,trc_head/aux_proj,delta_T)；blind_res_conv1 + detect_net center IBPD；MTRCNet._paper_fusion: threshold 0.5, CPU fill_enclosed_holes, M_b, Y_Res clamp, Y_final clamp
- 不删除参数/不改 checkpoint、不改 hook/cache/state 语义、原 `original_fp32` 默认路径未改动；所有候选共用同一 FP32-FAST 活跃路径。

### 2.2 固定 smoke 与 316 验证中心逐元素等价

- 固定 smoke 中心 001/3.png、002/3.png：FP32_FAST 相对 original 的 active outputs 与全部捕获键 `torch.equal`/`np.array_equal` 逐位相等；`max_fp32fast_mismatch=0.0`；重复运行确定性最大差 0.0。
- 316 验证中心：`exact_all_active_and_captured=True`，`mismatch_count=0`，`mismatches=[]`；`active_yres_equal=True`；`active_bpred_changed_pixels=0`；`active_mb_changed_pixels=0`；权重/身份不变 `True`。
- 校验键（续跑帧全量 `torch.equal` + 崩溃前帧全部 CSV 差异列零值）：`D, Q, V, active_B_pred, active_M_b, active_Y_Res, active_Y_final, active_blind_detect, active_delta_T, active_res, aux_input, c_base, center_prob, delta_scale, fx, head_out, log_q, neighbor_probs, out_B_pred, out_M_b, out_Y_Res, out_Y_final, out_blind_detect, out_delta_T, out_res, partial_csv_D_max_abs_diff, partial_csv_D_mean_abs_diff, partial_csv_D_rms_diff, partial_csv_Q_max_abs_diff, partial_csv_Q_mean_abs_diff, partial_csv_Q_rms_diff, partial_csv_V_max_abs_diff, partial_csv_V_mean_abs_diff, partial_csv_V_rms_diff, partial_csv_aux_input_max_abs_diff, partial_csv_bpred_changed_pixels, partial_csv_center_prob_max_abs_diff, partial_csv_deltaT_max_abs_diff, partial_csv_delta_scale_max_abs_diff, partial_csv_fx_max_abs_diff, partial_csv_head_out_max_abs_diff, partial_csv_mb_changed_pixels, partial_csv_neighbor_prob_max_abs_diff, partial_csv_neighbor_prob_mean_abs_diff, partial_csv_neighbor_prob_rms_diff, partial_csv_output_max_abs_diff, partial_csv_output_mean_abs_diff, partial_csv_output_rms_diff, partial_csv_trc_candidate_max_abs_diff, partial_csv_warped_X_max_abs_diff, partial_csv_yres_max_abs_diff, res_baseline, s_final, trc_candidate, trc_delta, warped_X, warped_corr, x_raw, x_trc`
- 崩溃恢复覆盖：`{"pooled_sse": "Reconstructed from preserved per-frame PSNR and CPU region pixel counts: sse=n*255^2*10^(-psnr/10); max roundtrip PSNR error 3.553e-15 dB", "per_frame_rows": "Preserved exact rows reused verbatim for frames 0..244", "diff_stats": "D,V,Q,neighbor_probs,out_Y_final full stats replayed for all 316; max-only keys replayed for max/frames/equal over all 316, mean/rms continuation-only; out_blind_detect/out_res continuation-only", "feature_stats_scope": {"resumed_frames": 71, "unavailable_partial_frames": 245, "note": "raw feature dynamic-range samples for frames 0..244 were in-memory only and lost in host BSOD; per-frame diff stats cover all 316"}, "histogram_scope": {"resumed_frames": 71, "unavailable_partial_frames": 245, "note": "exact output/delta_T diff histograms computed on resumed frames 245..315; per-frame output-diff distribution covers all 316 frames"}, "protected_dtypes_scope": "resumed_frames_245_315_only", "fp32fast_equivalence": "Resumed frames full torch.equal; preserved frames verified zero across all stored per-frame CSV diff columns (required outputs and key candidate representations)"}`
- 不放松等价性：任一输出或关键表示不逐位相等即 FP32-FAST 失败；实际结果全部逐位相等。

### 2.3 实际加速与分解（死分支消除 vs 混合精度）

- 验证集 316 帧（同口径、GPU 驻留输入）原始 FP32 mean 3655.65 ms vs FP32-FAST mean 3120.68 ms：仅死分支消除加速 1.171×（耗时降低 14.63%）；验证峰值 allocated 21967.6 → 22266.8 MiB（含续跑捕获开销，非干净峰值；干净复杂度峰值见第 5 节）。
- 统一复杂度 30 窗口（含 H2D/forward/clamp+uint8/sync）原始 FP32 mean 3572.75 ms vs FP32-FAST mean 3059.05 ms：1.168×；峰值 allocated 19786.8 → 19855.7 MiB（降低 -0.35%）；supported FLOPs 32076.73 → 26827.72 G（仅 conv/bmm 计数，死分支消除的真实 FLOPs 降低）。
- 锁定混合策略 `C1_FP16_TRUNK` 相对 FP32-FAST（仅混合精度增量，同一活跃路径）：统一复杂度 mean 3059.05 → 2318.50 ms（1.319×）；supported FLOPs 保持 26827.72 G（混合精度不减少 conv/bmm MAC 计数）。

## 3. 最终策略选择过程

- 选择模式：`fastest_passing_mixed_by_validation_mean_e2e`
- 通过全部精度门禁的混合候选：['C1_FP16_TRUNK']
- 通过候选（或回退比较）的验证集统一端到端平均耗时：
  - `C1_FP16_TRUNK`：2368.399 ms
- 平局规则：耗时完全相同→峰值 allocated 更低→预注册顺序 C1→C2→C3；`tie_resolution=['C1_FP16_TRUNK']`；锁定 `C1_FP16_TRUNK`。
- 仅使用验证集 316 结果选择；未使用 Q30 Test PSNR 或 Test 时间；未新增精度组合、未修改容差。
- 锁定实现文件 SHA256：`{"__init__.py": "d13a1600fa44c514aaa187bf9fab4b493f4c86946761b098c15b89a48d248801", "audit_cpu.py": "5913e9cf601fe611ecbbf087501dc13a49a44f0ff563931cd27ece5d40d029de", "core.py": "706efe183518c76991555180e8367429d6b0e173ffa1f6f3239964d2f23721b5", "smoke.py": "62d87aa3766175748db9a7036a4c56d16fa7d3fb1c7171405aba97e922d22e6a", "validate.py": "09f03bdbf544b31a108a09b87428c9c84adb602677ffc416edb879560240e846", "validate_resume.py": "824569272930cf4c2468c3f7112e7e306db39fb033bfcc1eb38f08c8ca11fc2f"}`
- 策略锁与验证结果哈希：validation_summary `5cf9907622fda83ca8cf48f995edf38d7559d72c667bf02adc935e89ec92c21e`；per-frame `032a63e0e32d84640f55d0f259ff7c39918a2d54b9731733479fd3f712bc8533`；pooled `752b7c6a5e331372e062db0420ecdeab3a6159fe341dbb66ad09a69552963fcd`；smoke `8b5e74ae90b70f56bf00e149f4b96f3f36827b03af1a34c168f59c872dfecbe2`；audit `3bd44343e815abc09b5c7b1af9d9f5e7de26187cc037871c643cd0d32f9e7bb6`。

## 4. Q30 461 中心正式评价（锁定策略单次）

- 锁定策略：`C1_FP16_TRUNK`；输出目录：`/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/test_q30/C1_FP16_TRUNK`；source.json SHA256 `e204093c9f25e9ea7de6d1580228b53d960ab392ff1aec3af5905d67809201a8`；test_summary.json SHA256 `ec0ff7d1ec4be229854b9a93c1357b71c5a1947886241de3df70b71548b20725`。
- 参考：封存 FP32 Q30 float 预测（source.json SHA256 `4c0396b1020ff253e06ab238467ac6ef25202a1115bd8660a4c1062c4e3af9df`；prediction_hashes SHA256 `9a24e95f6abb70f53aac83b0f20a8043f1624996c60d6d06976d0e327fc8ac62`）；封存 evaluation_summary SHA256 `2301b6a2daab523a83247b36b39f0b7a098aebb207b5e1b3e090f3a29081199f`；封存 pooled 指标交叉校验最大差 `0.000000000000` dB。
- 同步端到端逐帧计时（含 H2D→forward→clamp→CPU→uint8→sync；不含磁盘/评分）：mean 2309.03 ms，median 2310.42 ms，P95 2364.82 ms；峰值 allocated 11639.5 MiB，reserved 16680.0 MiB；GPU 时间 1178.3 s；调用 461 窗口前向。

### 4.1 Q30 八区域 pooled PSNR 与 SSIM（锁定策略 vs 封存 FP32 参考）

| Region | 封存 FP32 PSNR (dB) | 锁定策略 PSNR (dB) | Drop (dB, 正=降) | Pixels |
|---|---|---|---|---|
| Full | 33.199657 | 33.200185 | -0.000529 | 151060480 |
| Blind | 18.470602 | 18.471126 | -0.000524 | 5040677 |
| Interior | 17.515549 | 17.516056 | -0.000507 | 3911656 |
| Depth 2-4 | 20.927164 | 20.927967 | -0.000804 | 1550042 |
| Depth 4-6 | 17.477451 | 17.478602 | -0.001151 | 1071612 |
| Depth >=6 | 15.349931 | 15.350012 | -0.000080 | 1290002 |
| Boundary | 26.773140 | 26.774168 | -0.001028 | 1129021 |
| Non-blind | 53.701071 | 53.702121 | -0.001050 | 146019803 |
| SSIM mean | 0.98474644 | 0.98474638 | 0.00000006 |  |

| Test 门禁 | 实测 | 通过 |
|---|---|---|
| All finite / range | 是 | 是 |
| Full PSNR drop ≤0.01 dB | -0.000529 | 是 |
| 其余7区域各 drop ≤0.05 dB | {"full": -0.0005285761551121482, "blind": -0.0005240457506374696, "interior": -0.0005068005902764128, "depth_2_4": -0.0008036134525148952, "depth_4_6": -0.0011507074652357119, "depth_ge6": -8.037321844156509e-05, "boundary": -0.0010276750905795495, "non_blind": -0.001050115734514634} | 是 |
| SSIM mean drop ≤0.0001 | 0.00000006 | 是 |
| 最差单帧 Full drop ≤0.05 dB | 0.031357 | 是 |
| Y_Res 与封存 spatial_res 逐位相等（461 帧） | 0 mismatch | 是 |
| B_pred/M_b 改变像素=0 | 0/0 | 是 |
| 权重/身份不变 | 是 | 是 |
| Test 全部精度门禁 |  | 是 |

- 精确门（适用于 original/FP32-FAST）：`{"exact_required": false, "y_final_exact_all_frames": false, "y_final_mismatch_frames": 461, "max_abs_output_diff": 0.0748099684715271, "mean_abs_output_diff": 3.6997366242403245e-05, "rms_output_diff": 0.0004052300622112307, "passed": true}`
- 最差单帧/最差单帧区域（注意：区域门禁按 pooled 8 区域判定，均通过；此处为最差单帧内区域下降，仅诊断记录）：`worst['full_drop']={'drop_db': 0.031356696565140396, 'frame': '001/117.png', 'ref_psnr': 40.95450747094989, 'test_psnr': 40.92315077438475}`；最差单帧区域最大 drop：`('boundary', {'drop_db': 0.07013558841859435, 'frame': '001/152.png', 'ref_psnr': 33.94490007320969, 'test_psnr': 33.87476448479109})`
- `test_passed=True`；`official_paper_policy=C1_FP16_TRUNK`。
- 若 Test 未通过预注册门禁：照实报告，不依据 Test 修改策略或重新选优；论文正式结论采用上述 official_paper_policy（原始 FP32 或等价更快 FP32-FAST）。

## 5. 统一复杂度表（策略锁定后，30 固定 Q30 窗口）

- 协议：NVIDIA RTX PRO 6000 Blackwell GPU0, same session post-lock；输入 30 fixed Q30 windows (5/sequence), 512x640, batch 1；warmup 10、repeat 3（每配置 100 次窗口前向：预热 10 + 计时 30×3）；CPU input H2D + full policy forward + Y_final clamp + CPU + uint8 + CUDA sync; no disk/scoring；精度：FP32/TF32-off deterministic for FP32 paths; locked mixed policy uses its pre-registered autocast scope only。
- 策略锁 SHA256 `3921d6359fd7c24eee1421135d4bcbb026da140f9c19ce039c45a8cd2f887292`；验证 summary SHA256 `5cf9907622fda83ca8cf48f995edf38d7559d72c667bf02adc935e89ec92c21e`；基准仅报告，不反馈策略选择。

| Method | Role | Policy | Params | Supported FLOPs (G) | E2E mean (ms) | Median (ms) | P95 (ms) | Peak alloc (MiB) | Peak reserved (MiB) | Speedup vs FP32 | Alloc reduction vs FP32 | 一致性 max|Δ| vs formal | 一致性逐位 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BasicVSR++ Exp14 (Block-finetuned) | reference_basicvsrpp |  | 7396783 | 1401.36 | 233.323 | 193.825 | 425.980 | 3871.4 | 4186.0 | 15.3125 | 80.43% | 0.000000 | 是 |
| MTRC-Net Exp16-AUX-Q (original FP32) | original_fp32 |  | 9958678 | 32076.73 | 3572.746 | 3565.092 | 3622.365 | 19786.8 | 33628.0 | 1.0000 | 0.00% | 0.000000 | 是 |
| MTRC-Net Exp16-AUX-Q (FP32-FAST) | fp32_fast_exact |  | 9958678 | 26827.72 | 3059.052 | 3055.271 | 3078.343 | 19855.7 | 32178.0 | 1.1679 | -0.35% | 0.000000 | 是 |
| MTRC-Net Exp16-AUX-Q (locked mixed: C1_FP16_TRUNK) | locked_mixed_policy |  | 9958678 | 26827.72 | 2318.501 | 2318.142 | 2326.739 | 11626.1 | 17534.0 | 1.5410 | 41.24% | 0.039282 | 否 |

- 口径说明：Supported FLOPs 来自 `torch.utils.flop_counter.FlopCounterMode`（2 FLOPs/MAC，仅 conv/bmm）；grid_sample/unfold/概率插值/归一化/逐元素算子以及 BasicVSR++ SPyNet/deformable 等未覆盖算子不计入，不能当作完整理论计算量。FP32-FAST 的 conv/bmm 计数低于 original FP32（死分支消除所致）；混合策略与 FP32-FAST 的活跃 conv/bmm 计数相同（精度降低不减少 MAC 数）。
- 测量调用：4 配置 × (warmup 10 + timed 90) = 400 窗口前向；另每配置 1 次一致性窗口 + 1 次 FLOPs 窗口（诊断，共 8 次，其中 BasicVSR++ FLOPs 诊断因输入形状检查失败，由补充单窗口测量修正）；基准进程 GPU 时间 978.7 s + FLOPs 补充 1.8 s。
- BasicVSR++ Exp14 supported FLOPs 补充测量：`/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/flops_exp14_basicvsrpp_block_supplement.json` SHA256 `e88dafdf1a2a349c53d615c74be63f872d425338ac8795dd32f8db26cbe49eaf`（原 `exp14_basicvsrpp_block.json` 的 timing/consistency 有效且未改动，仅 FLOPs 字段因脚本输入形状 bug 报错；补充同输入同模型 FlopCounterMode 单窗口测量得 1401.36 G，与封存参考 1401.3648 G 一致）。
- 原始测量 JSON/CSV：`/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/complexity_unified.json` SHA256 `bc1053acf4e3cae3e9e85e71e4e9389667480bdb4587858d11b5934c349badce`；`/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/complexity_unified.csv`；各配置测量与 raw timing 见该目录。
- 独立论文复杂度导出版本：`/root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE`，SEAL SHA256 `b784afd2c965aa08f51c05d7ed6298d0f589dc3c76a38190c1b5a06432a44f21`，manifest SHA256 `77e28e99b429f99a446ac43ef44dc83bd218d31b4daeb3b1330f552be87a3fbf`（258 entries）；原 `PAPER_RESULTS_V02` manifest SHA256 `2bcdd6dde96c3bdbc46e3957a3ccdbee1c30a6ad1ef962226f80d04aef3e5fd2` 已验证未改动。

### 5.1 三角色对照：Original FP32 / FP32-FAST / 锁定 C1（恢复精度、推理耗时、显存）

| 配置 | 恢复精度（验证 316 / Q30 Test） | 推理耗时 | 显存峰值 |
|---|---|---|---|
| Original FP32（封存参考） | 验证 Full 33.034635 dB / SSIM 0.9860698；Q30 Test 参考 Full 33.199657 dB（封存 FP32 预测） | 验证 mean 3655.65 ms；复杂度 mean 3572.746 ms | 验证峰值 21967.6 MiB（含续跑捕获开销）；复杂度峰值 19786.8 MiB / reserved 33628.0 MiB |
| FP32-FAST（精确死分支消除） | 验证逐位等价 Original（mismatch=0）；验证 Full 33.034635 dB / SSIM 0.9860698；未单独重跑 Q30 Test（按授权仅锁定策略单次 Test；验证集 316 中心逐位等价于 Original FP32，复杂度首窗预测与封存 FP32 逐位一致） | 验证 mean 3120.68 ms；复杂度 mean 3059.052 ms | 验证峰值 22266.8 MiB（含续跑捕获开销）；复杂度峰值 19855.7 MiB / reserved 32178.0 MiB |
| 锁定混合 C1_FP16_TRUNK | 验证 Full 33.034434 dB / SSIM 0.9860683（相对 Original Full drop 0.000201 dB）；Q30 Test Full 33.200185 dB / SSIM 0.9847464（相对封存参考 drop -0.000529 dB，Test passed=True） | 验证 mean 2368.40 ms；复杂度 mean 2318.501 ms | 验证峰值 14269.1 MiB（含续跑捕获开销）；复杂度峰值 11626.1 MiB / reserved 17534.0 MiB |

- 死分支消除贡献（Original FP32 → FP32-FAST，纯 FP32）：验证 mean 3655.65 → 3120.68 ms（1.171×，耗时降 14.63%）；复杂度 3572.75 → 3059.05 ms（1.168×）；supported FLOPs 32076.73 → 26827.72 G；复杂度峰值 allocated 19786.8 → 19855.7 MiB（降 -0.35%）。
- 混合精度增量贡献（FP32-FAST → 锁定 C1_FP16_TRUNK，同一活跃路径仅 autocast 范围）：验证 mean 3120.68 → 2368.40 ms（1.318×，额外耗时降 24.11%）；复杂度 3059.05 → 2318.50 ms（1.319×）；峰值 allocated 19855.7 → 11626.1 MiB（降 41.45%）；supported FLOPs 不变 26827.72 G。
- 总计（Original FP32 → 锁定 C1_FP16_TRUNK）：验证 mean 3655.65 → 2368.40 ms（1.544×）；复杂度 3572.75 → 2318.50 ms（1.541×）；复杂度峰值 allocated 降 41.24%。

## 6. 失败候选与原因

### C2_BF16_TRUNK

- 未通过项：
  - `worst_frame_full_psnr_drop_db ≤0.05`：实测 `0.12972990867196188`，限值 `>0.05 (frame 001/18.png)`
- 关键实测：Full drop -0.000229 dB；最差单帧 drop 0.129730 dB @ 001/18.png；SSIM drop 0.00001344；max|ΔY_final| 0.223318；Y_Res 逐位 True；掩膜改变 0/0。
- 全部门禁逐项（未放宽任何预注册容差）：
| Gate | Value | Threshold / status |
|---|---|---|
| all_finite | 是 | True |
| y_res_bitwise_equal | 是 | True |
| b_pred_changed_pixels | 0 | 0 |
| m_b_changed_pixels | 0 | 0 |
| full_psnr_drop_db | -0.000229 | <=0.01 |
| other_region_psnr_drop_le_0p05 | 是 | True |
| region_psnr_drops_db (8 regions) | {"full": -0.000229, "blind": -0.000258, "interior": -0.000459, "depth_2_4": -0.010839, "depth_4_6": -0.001014, "depth_ge6": 0.002167, "boundary": 0.006951, "non_blind": 0.005525} | each <=0.05 (full <=0.01) |
| ssim_mean_drop | 0.00001344 | <=0.0001 |
| worst_frame_full_psnr_drop_db | 0.129730 | <=0.05 |
| deterministic_smoke_max_diff | 0.000000000 | <=1e-6 |
| protected_dtypes_float32 | 是 | True |
| weights_and_identity_unchanged | 是 | True |
| max_abs_output_change (warning >0.10 disclosure only) | 0.223318 | diagnostic |
| passed | 否 | True |

- 未修改候选、未放宽门禁、未据 Test 重选；失败候选保留全部验证数据与诊断。

### C3_BF16_TRUNK_NBRFEAT

- 未通过项：
  - `worst_frame_full_psnr_drop_db ≤0.05`：实测 `0.1302213434951014`，限值 `>0.05 (frame 001/18.png)`
- 关键实测：Full drop -0.000209 dB；最差单帧 drop 0.130221 dB @ 001/18.png；SSIM drop 0.00001347；max|ΔY_final| 0.223189；Y_Res 逐位 True；掩膜改变 0/0。
- 全部门禁逐项（未放宽任何预注册容差）：
| Gate | Value | Threshold / status |
|---|---|---|
| all_finite | 是 | True |
| y_res_bitwise_equal | 是 | True |
| b_pred_changed_pixels | 0 | 0 |
| m_b_changed_pixels | 0 | 0 |
| full_psnr_drop_db | -0.000209 | <=0.01 |
| other_region_psnr_drop_le_0p05 | 是 | True |
| region_psnr_drops_db (8 regions) | {"full": -0.000209, "blind": -0.000239, "interior": -0.000462, "depth_2_4": -0.010359, "depth_4_6": -0.000938, "depth_ge6": 0.00202, "boundary": 0.007743, "non_blind": 0.005849} | each <=0.05 (full <=0.01) |
| ssim_mean_drop | 0.00001347 | <=0.0001 |
| worst_frame_full_psnr_drop_db | 0.130221 | <=0.05 |
| deterministic_smoke_max_diff | 0.000000000 | <=1e-6 |
| protected_dtypes_float32 | 是 | True |
| weights_and_identity_unchanged | 是 | True |
| max_abs_output_change (warning >0.10 disclosure only) | 0.223189 | diagnostic |
| passed | 否 | True |

- 未修改候选、未放宽门禁、未据 Test 重选；失败候选保留全部验证数据与诊断。

## 7. 实际调用次数与 GPU 秒数

**窗口前向实际调用台账（含崩溃前中断前向、warmup、seam check、重复评价与复杂度诊断调用；不重置原 3 h 预算）：**

| 阶段 | 窗口前向调用（实际尝试/完成） | trc_head 调用（完成） | 邻帧 IBPD 调用（完成） | 中心 IBPD 调用（完成） | GPU 秒 | GPU 小时 |
|---|---|---|---|---|---|---|
| CPU 源码依赖审计 | 0 | 0 | 0 | 0 | 0 | 0 |
| 固定工程 smoke（2 中心×5 策略 + 5 次重复确定性） | 15 completed | 15 | 60 | 15 | 50.6 | 0.0141 |
| 验证崩溃前（warmup 10 + 1229 完整行 + 1 中断尝试） | 1239 completed + 1 interrupted = 1240 attempted | 1239 (+1 中断未知) | 4956 (+中断未知) | 1239 (+1 中断未知) | 4059.0 (measured) / 4179.0 (conservative) | 1.1608 (conservative) |
| 验证续跑（warmup 10 + seam 5 + frames245..315 355） | 370 completed（含 seam 5 非评价样本） | 370 | 1480 | 370 | 1022.0 | 0.2839 |
| Q30 Test（锁定 C1 ×461） | 461 completed | 461 | 1844 | 461 | 1178.3 | 0.3273 |
| 统一复杂度基准（4 配置：BasicVSR++ 1 + AUX-Q 3） | 400 protocol + 8 diagnostics + 1 FLOPs supplement = 409 attempted / 408 completed（AUX-Q 306 completed；BasicVSR++ 102 completed + 1 failed shape-check attempt） | AUX-Q 306 | AUX-Q 1224 | AUX-Q 306 | 980.5 (main 978.7 + supplement 1.8) | 0.2724 |
| 合计（实际窗口前向尝试 / GPU 墙钟） | 2495 attempts = 2493 completed + 1 interrupted + 1 failed pre-forward shape-check（AUX-Q 2392 attempts = 2391+1；BasicVSR++ 102 completed +1 failed） | AUX-Q completed 2391 (+1 中断未知) | AUX-Q completed 9564 (+中断未知) | AUX-Q completed 2391 (+1 中断未知) | 7410.4 s（保守累计） | 2.0584 h |

- 预注册/锁定口径统计（仅 316 验证中心×5 策略=1580 已完成计分窗口前向）：`{"warmup_window_forwards": 10, "seam_check_window_forwards": 5, "resumed_validation_window_forwards": 355, "preserved_validation_window_forwards": 1225, "validation_window_forwards_total": 1580, "validation_frames": 316, "validation_policies": 5, "head_calls": 1595, "neighbor_probability_calls": 6380, "center_detect_calls": 1595, "note": "Original partial run performed 1229 window forwards (245 complete frames + 4 policies of frame 245) before host BSOD; preserved site; resume re-ran frame 244 seam + frames 245..315 (71 frames x 5 policies=355) plus warmup 10."}`
- 唯一计分验证样本=316 中心×5 策略=1580 次已完成前向：其中崩溃前保留 frames 0..244 的 1225 次 + 续跑 frames 245..315 的 355 次；崩溃前 frame245 已完成的前 4 策略（4 次）被丢弃并由续跑重算；seam check 重跑 frame244 的 5 次与两次 warmup（崩溃前 10 + 续跑 10）均为额外调用、不计入 316 评价样本；崩溃前 frame245 C3 前向在宿主 BSOD 时中断，按 **1 次中断窗口前向尝试** 计入台账（其内部邻帧/中心子调用精确次数因强制崩溃不可考，不计入“完成”列）。总验证相关调用 = 1580 + 4 + 5 + 20 + 1 = 1610 attempts（1609 completed）。
- 全局实际窗口前向：完成 2493 次 + 中断尝试 1 次 + BasicVSR++ FLOPs 形状检查失败尝试 1 次 = 2495 attempts；其中 AUX-Q 完成 2391 次（每次固定 1 次 trc_head、4 次邻帧 frame_probability、1 次中心 detect_net），中断尝试 1 次；BasicVSR++ 参考完成 102 次（无 AUX-Q 分支）。复杂度补充 FLOPs 仅修正 BasicVSR++ 输入形状诊断 bug（原耗时/显存/一致性测量 JSON 不变）：`/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/flops_exp14_basicvsrpp_block_supplement.json` SHA256 `e88dafdf1a2a349c53d615c74be63f872d425338ac8795dd32f8db26cbe49eaf`，补充 GPU 秒 1.8 s。
- GPU 时间：崩溃前验证进程由文件 mtime 与日志还原：起于 2026-12-27 17:53:02 CST，最后 CSV 写入 19:00:41 CST => measured 4059.0 s；保守计至 Windows 最后 VmSwitch 事件 19:02:41 CST (+120 s) => 4179.0 s。总 GPU 累计 = smoke 50.6 + 崩溃前 4179.0（保守） + 续跑 1022.0 + Test 1178.3 + 复杂度 980.5 = **7410.4 s = 2.058 h**；原 3.0 h 硬上限未重置，剩余 0.942 h。若崩溃前用 measured 值 4059.0 s，则总计 7290.4 s = 2.025 h。宿主宕机停机期间（约 2026-12-27 19:02 至 2026-12-28 08:36 CST）不计 GPU 时间。
- 未使用额外预算进行新候选、重复策略搜索、训练或 Test 调优；复杂度基准仅报告、不反馈选择。

## 8. 独立可复现推理脚本

- 独立脚本副本目录：`/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts`（SHA256 见第 9 节）；锁定的包实现文件 SHA256 记录于 `POLICY_LOCK.json`，验证后未修改。
- 主要脚本：
  - `auxq_mixed_precision/core.py`：最终 AUX-Q 模型加载/身份校验、`original_fp32`/`FP32_FAST`/C1/C2/C3 前向策略与 Capture。
  - `auxq_mixed_precision/audit_cpu.py`：CPU/AST 死分支依赖审计（原本保持不动）。
  - `auxq_mixed_precision/smoke.py`：固定 2 中心 smoke（逐位等价/确定性/身份）。
  - `auxq_mixed_precision/validate.py`：原 316 中心完整验证脚本（保留未改）。
  - `auxq_mixed_precision/validate_resume.py`：宿主 BSOD 后 316 中心验证续跑/重放/门禁/锁脚本（崩溃恢复专用，不改变候选与核心路径）。
  - `auxq_mp_eval/test_eval.py`：锁定策略 Q30 461 单次正式 Test（校验 lock/实现/封存参考）。
  - `auxq_mp_eval/complexity_benchmark.py`：锁定后统一复杂度基准（BasicVSR++ Exp14 / original FP32 / FP32-FAST / 锁定策略）。
  - `auxq_mp_eval/export_complexity_update.py`：独立复杂度论文导出版本生成（不覆盖原 PAPER_RESULTS_V02）。
  - `auxq_mp_eval/fix_basic_flops.py`：BasicVSR++ Exp14 FLOPs 补充单窗口测量（修正输入形状诊断 bug；原耗时/显存/一致性测量不变）。
  - `auxq_mp_eval/verify_integrity.py`：崩溃前后代码/权重/配置/环境/数据身份与 316 中心覆盖核验。
  - `auxq_mp_eval/make_report.py`：本报告、SHA 清单与封存生成。
- 复现命令示例（GPU 独占、TF32-off deterministic、新输出目录，避免覆盖已封存结果）：
```bash
cd /root/Qtt/MTRC-IPT-PaperFinalization-20261226
PY=/root/Qtt/MTRC-IPT-Experiments/.venv-ipt/bin/python
export PYTHONPATH=$PWD MKL_THREADING_LAYER=GNU
# 1) CPU audit / smoke / 316 validation (需按序先审计与 smoke；本工作区已冻结)
$PY auxq_mixed_precision/audit_cpu.py --root $ROOT
$PY auxq_mixed_precision/smoke.py --root $ROOT
$PY auxq_mixed_precision/validate.py --out $ROOT/validation --gpu 0
# 2) 锁定后单次 Q30 Test（校验 POLICY_LOCK 与全部实现 SHA）
$PY -m auxq_mp_eval.test_eval --root $ROOT --gpu 0
# 3) 锁定后统一复杂度基准与独立复杂度导出
$PY -m auxq_mp_eval.complexity_benchmark --root $ROOT --gpu 0
$PY -m auxq_mp_eval.export_complexity_update
```
- 注意：`test_eval.py` 对输出 float 文件使用独占写 (`xb`)，不会覆盖已有结果；`complexity_benchmark.py` 拒绝覆盖已有测量 JSON；本次实际使用 `validate_resume.py` 完成续跑（见附录 A）。

## 9. 代码/配置/权重/数据/结果 SHA256 清单

- 结构化清单文件：`/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/ARTIFACT_SHA256_MANIFEST.json` SHA256 `a2c926c2f2d3c99e5c4ba573d7f95dadf5309807f0a12ce35853598bf03f01d3`；完整结果树清单：`/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/SHA256SUMS.txt`（由 FINAL_SEAL.json 记录 SHA256）。

### 9.1 代码（包实现 + 独立推理/评估脚本 + 结果树副本）
| Asset | SHA256 | Path |
|---|---|---|
| auxq_mixed_precision/core.py | 706efe183518c76991555180e8367429d6b0e173ffa1f6f3239964d2f23721b5 | /root/Qtt/MTRC-IPT-PaperFinalization-20261226/auxq_mixed_precision/core.py |
| auxq_mixed_precision/audit_cpu.py | 5913e9cf601fe611ecbbf087501dc13a49a44f0ff563931cd27ece5d40d029de | /root/Qtt/MTRC-IPT-PaperFinalization-20261226/auxq_mixed_precision/audit_cpu.py |
| auxq_mixed_precision/smoke.py | 62d87aa3766175748db9a7036a4c56d16fa7d3fb1c7171405aba97e922d22e6a | /root/Qtt/MTRC-IPT-PaperFinalization-20261226/auxq_mixed_precision/smoke.py |
| auxq_mixed_precision/validate.py | 09f03bdbf544b31a108a09b87428c9c84adb602677ffc416edb879560240e846 | /root/Qtt/MTRC-IPT-PaperFinalization-20261226/auxq_mixed_precision/validate.py |
| auxq_mixed_precision/validate_resume.py | 824569272930cf4c2468c3f7112e7e306db39fb033bfcc1eb38f08c8ca11fc2f | /root/Qtt/MTRC-IPT-PaperFinalization-20261226/auxq_mixed_precision/validate_resume.py |
| auxq_mp_eval/test_eval.py | 3279c91dbb191527ee26ac085d77e4c37e8ee2ad7306566dde4a2f6bca1688ea | /root/Qtt/MTRC-IPT-PaperFinalization-20261226/auxq_mp_eval/test_eval.py |
| auxq_mp_eval/complexity_benchmark.py | ab96bf2914f67c85a232ae37f0e0c3e8ea3feaf0c4b9f1df1325565b7900a873 | /root/Qtt/MTRC-IPT-PaperFinalization-20261226/auxq_mp_eval/complexity_benchmark.py |
| auxq_mp_eval/export_complexity_update.py | 3d00ff74d2858f2e72aa7b77c2114e46e99d04d8a2e32d17ee06897bc52fb242 | /root/Qtt/MTRC-IPT-PaperFinalization-20261226/auxq_mp_eval/export_complexity_update.py |
| auxq_mp_eval/fix_basic_flops.py | cc4ed4e25a2b5bc799a3009c4f2539730f339e7097e29b94557d2ec9b9337a4d | /root/Qtt/MTRC-IPT-PaperFinalization-20261226/auxq_mp_eval/fix_basic_flops.py |
| auxq_mp_eval/verify_integrity.py | d2cf88b01abd78ea69133db4f638b8a86952deb20787ddd982d500a4efc23276 | /root/Qtt/MTRC-IPT-PaperFinalization-20261226/auxq_mp_eval/verify_integrity.py |
| auxq_mp_eval/make_report.py | 8c7d443ea13d387d9cb6bfb42c90be05e22921148f2f78479cfaa4e562b93d24 | /root/Qtt/MTRC-IPT-PaperFinalization-20261226/auxq_mp_eval/make_report.py |
| result_copy/auxq_mixed_precision____init__.py | d13a1600fa44c514aaa187bf9fab4b493f4c86946761b098c15b89a48d248801 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mixed_precision____init__.py |
| result_copy/auxq_mixed_precision__audit_cpu.py | 5913e9cf601fe611ecbbf087501dc13a49a44f0ff563931cd27ece5d40d029de | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mixed_precision__audit_cpu.py |
| result_copy/auxq_mixed_precision__core.py | 706efe183518c76991555180e8367429d6b0e173ffa1f6f3239964d2f23721b5 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mixed_precision__core.py |
| result_copy/auxq_mixed_precision__smoke.py | 62d87aa3766175748db9a7036a4c56d16fa7d3fb1c7171405aba97e922d22e6a | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mixed_precision__smoke.py |
| result_copy/auxq_mixed_precision__validate.py | 09f03bdbf544b31a108a09b87428c9c84adb602677ffc416edb879560240e846 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mixed_precision__validate.py |
| result_copy/auxq_mixed_precision__validate_resume.py | 824569272930cf4c2468c3f7112e7e306db39fb033bfcc1eb38f08c8ca11fc2f | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mixed_precision__validate_resume.py |
| result_copy/auxq_mp_eval____init__.py | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mp_eval____init__.py |
| result_copy/auxq_mp_eval__complexity_benchmark.py | ab96bf2914f67c85a232ae37f0e0c3e8ea3feaf0c4b9f1df1325565b7900a873 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mp_eval__complexity_benchmark.py |
| result_copy/auxq_mp_eval__export_complexity_update.py | 3d00ff74d2858f2e72aa7b77c2114e46e99d04d8a2e32d17ee06897bc52fb242 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mp_eval__export_complexity_update.py |
| result_copy/auxq_mp_eval__fix_basic_flops.py | cc4ed4e25a2b5bc799a3009c4f2539730f339e7097e29b94557d2ec9b9337a4d | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mp_eval__fix_basic_flops.py |
| result_copy/auxq_mp_eval__make_report.py | 8c7d443ea13d387d9cb6bfb42c90be05e22921148f2f78479cfaa4e562b93d24 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mp_eval__make_report.py |
| result_copy/auxq_mp_eval__test_eval.py | 3279c91dbb191527ee26ac085d77e4c37e8ee2ad7306566dde4a2f6bca1688ea | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mp_eval__test_eval.py |
| result_copy/auxq_mp_eval__verify_integrity.py | d2cf88b01abd78ea69133db4f638b8a86952deb20787ddd982d500a4efc23276 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/auxq_mp_eval__verify_integrity.py |
| result_copy/runner_run_auxq_complexity.sh | fa7ae8039658fad94b80e5d6ebf85ede43bc880763ee57dbad496dd687dea428 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/runner_run_auxq_complexity.sh |
| result_copy/runner_run_auxq_test.sh | 5f89d5f7a2f7cbc38f9c4dff46868c0afc937d21b444af0145f02e9a33a00081 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/runner_run_auxq_test.sh |
| result_copy/runner_run_auxq_validation_resume.sh | 4e3b6c463741afdb807238e0daf54fe0145af6e6a4d1ea10fa5ed4fa8cc89f12 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/scripts/runner_run_auxq_validation_resume.sh |

### 9.2 配置、权重、数据与封存参考
| Category | Asset | SHA256 | Path |
|---|---|---|---|
| config | inference.cfg | 562b0600b3c1fac65f3432fed5a208064baa88bfc353bd5cf2dfcfc5d79de579 | /root/Qtt/MTRC-IPT-Results/exp16_aux/20261224T161242Z-0027e64/runs/exp16_aux_q/inference.cfg |
| weights | final_auxq_checkpoint | 10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a | /root/Qtt/MTRC-IPT-Results/exp16_aux/20261224T161242Z-0027e64/runs/exp16_aux_q/model_stage2/model_best_blockv1_trc.pt |
| data | validation_manifest_316 | 2e453532ada35d1c434a9ea943094dcbd553a264f4e4026d8b384da3c4ca7612 | /root/Qtt/MTRC-IPT-Results/exp15/runs/20261224T041224Z-0027e64/evaluation/val/manifest.csv |
| data | q30_manifest_461 | 5efef08dff4de7e5dd46bef937634602da0b6badeee0f7089d36cb13c7c93e72 | /root/Qtt/MTRC-IPT-Results/manifests/Q30/40a0e60d6c7505745e838a1f608c46adf63abe170f0c1e9ecf2698a0bbcaf14c.csv |
| sealed_reference | sealed_q30_source_json | 4c0396b1020ff253e06ab238467ac6ef25202a1115bd8660a4c1062c4e3af9df | /root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64/evaluation/predictions/exp16_aux_q/Q30/source.json |
| sealed_reference | sealed_q30_prediction_hashes_json | 9a24e95f6abb70f53aac83b0f20a8043f1624996c60d6d06976d0e327fc8ac62 | /root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64/evaluation/predictions/exp16_aux_q/Q30/prediction_hashes.json |
| sealed_reference | sealed_evaluation_summary | 2301b6a2daab523a83247b36b39f0b7a098aebb207b5e1b3e090f3a29081199f | /root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64/evaluation/evaluation_summary.json |
| sealed_reference | sealed_final_test_manifest | 55f8f485f63e27c73b6334a74e8ab3e9a38395d1712d539498164e023fe9b5e1 | /root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64/logs/EXP16_FINAL_RESULTS_SHA256SUMS.txt |
| sealed_reference | archived_spatial_res_dir |  | /root/Qtt/MTRC-IPT-Results/evaluation/exp07_trcm_full/trcm/block_v1/full/ipt-phase2-20261222T041033Z-6cf760e/block_v1/Q30/best-be021b9617cf0641/test/40a0e60d6c750574/spatial_res/float |
| sealed_reference | ibpd_q30_masks_dir |  | /root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z/ibpd/masks/q30 |

### 9.3 关键结果与独立导出更新
| Result | SHA256 | Path |
|---|---|---|
| POLICY_LOCK.json | 3921d6359fd7c24eee1421135d4bcbb026da140f9c19ce039c45a8cd2f887292 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/POLICY_LOCK.json |
| INTEGRITY_AND_COVERAGE.json | 9a760179b86b030ea196c42469f1e44cf89aad184c69fa7e68f4eccf6a343f49 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/INTEGRITY_AND_COVERAGE.json |
| validation/validation_summary.json | 5cf9907622fda83ca8cf48f995edf38d7559d72c667bf02adc935e89ec92c21e | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/validation/validation_summary.json |
| validation/validation_per_frame.csv | 032a63e0e32d84640f55d0f259ff7c39918a2d54b9731733479fd3f712bc8533 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/validation/validation_per_frame.csv |
| validation/validation_pooled_metrics.csv | 752b7c6a5e331372e062db0420ecdeab3a6159fe341dbb66ad09a69552963fcd | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/validation/validation_pooled_metrics.csv |
| validation/FP32_FAST_EQUIVALENCE.json | 16c4f73535ef29aaf83d015faad50f2b6cee1c34848d4f59cbd1ee6eb1b2384d | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/validation/FP32_FAST_EQUIVALENCE.json |
| smoke/smoke_summary.json | 8b5e74ae90b70f56bf00e149f4b96f3f36827b03af1a34c168f59c872dfecbe2 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/smoke/smoke_summary.json |
| fp32_fast_audit/dependency_audit.json | 3bd44343e815abc09b5c7b1af9d9f5e7de26187cc037871c643cd0d32f9e7bb6 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/fp32_fast_audit/dependency_audit.json |
| TEST_STATUS.json | 5420d2ce9106356efd1d34dfe11e861c9016a72a60c27a350cb5031e7b3e8c04 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/TEST_STATUS.json |
| COMPLEXITY_STATUS.json | dfec1251b215d562f31751ef0ad9159e284b44fb0e22bb62f1c50ace84023238 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/COMPLEXITY_STATUS.json |
| complexity/complexity_unified.json | bc1053acf4e3cae3e9e85e71e4e9389667480bdb4587858d11b5934c349badce | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/complexity_unified.json |
| complexity/complexity_unified.csv | f79e45da37775b30054e70780383ddd7a3378e5a15f4aa909136100ab84a6d60 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/complexity_unified.csv |
| crash_incident/PARTIAL_SHA256SUMS.txt | a577492f5fa4e5103ffd91ee317147b0492a74e2907ae7a4692fc64f3f29bea5 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/crash_incident/PARTIAL_SHA256SUMS.txt |
| crash_incident/SEAM_CHECK.json | a96392d6fa96319edd6d815cfa6f666470f163be687934cdb6f7ab061c2023c7 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/crash_incident/SEAM_CHECK.json |
| crash_incident/VALIDATION_RESUME.json | 00789157dd8550d4e554a4f87957b6a0ee7feb27c483b60040048ee6dfe8c4c4 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/crash_incident/VALIDATION_RESUME.json |
| crash_incident/resume_attempt1_keyerror.log | 2143577874771fa7197e6c99ed8293d21921fe46e7f4d966dfd9831cdc8d6e0a | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/crash_incident/resume_attempt1_keyerror.log |
| crash_incident/validation_resume.log | 0f24aa92b4f63c2bde3be4a6a7c3df966632686106bf308703184239ad8ca414 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/crash_incident/validation_resume.log |
| complexity/flops_exp14_basicvsrpp_block_supplement.json | e88dafdf1a2a349c53d615c74be63f872d425338ac8795dd32f8db26cbe49eaf | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/flops_exp14_basicvsrpp_block_supplement.json |
| test_q30/test_summary.json | ec0ff7d1ec4be229854b9a93c1357b71c5a1947886241de3df70b71548b20725 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/test_q30/C1_FP16_TRUNK/test_summary.json |
| test_q30/source.json | e204093c9f25e9ea7de6d1580228b53d960ab392ff1aec3af5905d67809201a8 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/test_q30/C1_FP16_TRUNK/source.json |
| test_q30/pooled_metrics.csv | e2ebce6658e9bcd68d7858909701ceecd224a53a9a7e2fcfcd3469afdb683b94 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/test_q30/C1_FP16_TRUNK/pooled_metrics.csv |
| test_q30/per_image_metrics.csv | d32b9388775089ad1aeb97fd3542603212c4f6a109c71b477ac14e2e30427f8d | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/test_q30/C1_FP16_TRUNK/per_image_metrics.csv |
| test_q30/per_image_summary.csv | 76a6cc15abfb1d71bfc4a52a7b928304c9e97fe5814d00298ebd568a93eab205 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/test_q30/C1_FP16_TRUNK/per_image_summary.csv |
| test_q30/per_sequence_metrics.csv | 02aeb940b32dd51eae723aacc90b64a2fe12c79b1949846e3ceaf4e4bd4b18f1 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/test_q30/C1_FP16_TRUNK/per_sequence_metrics.csv |
| test_q30/prediction_hashes.csv | 4f3f8e0ca0d17c7d8650120168f6b410bfdc220d7b010ca146d452129bc30aa0 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/test_q30/C1_FP16_TRUNK/prediction_hashes.csv |
| complexity/C1_FP16_TRUNK.json | 8ef42c30f6582e97395f575bbd28d1c6dd9da29cb51db1ca191a4ecfecd06eef | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/C1_FP16_TRUNK.json |
| complexity/FP32_FAST.json | a3fd997263537e7f251c54ae939968aaed8491ecd81d3916be15f09963817bc2 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/FP32_FAST.json |
| complexity/exp14_basicvsrpp_block.json | 1e267136fcf36933cb2111ea8b369afc5b511c79b78c20ef730ce7347626ecaa | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/exp14_basicvsrpp_block.json |
| complexity/original_fp32.json | bea08024c8dbd1890773bef95296a01f315c6da8eca4b1a25d216b9130c27477 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/original_fp32.json |
| complexity/timing_C1_FP16_TRUNK.csv | 1abcea16c235202ecfd4e4d5c02bf4000dbb3305b196b60adcf98da9df514d79 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/timing_C1_FP16_TRUNK.csv |
| complexity/timing_FP32_FAST.csv | de8eb394f6113dba6563ded5ec98bd1e01850c86676f2e2e42bbe6243da90981 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/timing_FP32_FAST.csv |
| complexity/timing_exp14_basicvsrpp_block.csv | bd34ed7f5e8bcc6505bff3b499345cc4d97e563a0d209fd33eb8f9cac37f44e3 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/timing_exp14_basicvsrpp_block.csv |
| complexity/timing_original_fp32.csv | adfd198114229e418f43f0083cbfca5fdb5193a9b4e712f8ccec6ffd5bde6395 | /root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/timing_original_fp32.csv |
| SEAL.json | b784afd2c965aa08f51c05d7ed6298d0f589dc3c76a38190c1b5a06432a44f21 | /root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE/SEAL.json |
| SHA256SUMS.txt | 77e28e99b429f99a446ac43ef44dc83bd218d31b4daeb3b1330f552be87a3fbf | /root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE/SHA256SUMS.txt |
| 08_unified_complexity.csv | 22510342c065bccbd647b5b8496d55674e3a07e3c1099eb0c827e05e3efd6f42 | /root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE/tables/08_complexity/08_unified_complexity.csv |
| 08_unified_complexity.md | 15bc63e7941197a6118eb8128c8e26ea57a411cb2d14a552fe818898ef715137 | /root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE/tables/08_complexity/08_unified_complexity.md |
| 08_unified_complexity.tex | 87d04fa6208cec3132dda234b3959d87d64817907ff25d0fab0c244a91c56ef1 | /root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE/tables/08_complexity/08_unified_complexity.tex |
| 08_unified_complexity.metadata.json | 0fe14754a4c6ea667a606290b8989f810ba1b4504924ae51ebc060e04f228208 | /root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE/tables/08_complexity/08_unified_complexity.metadata.json |

- 原封存 `PAPER_RESULTS_V02` manifest SHA256 `2bcdd6dde96c3bdbc46e3957a3ccdbee1c30a6ad1ef962226f80d04aef3e5fd2`；封存 `final_test` manifest SHA256 `55f8f485f63e27c73b6334a74e8ab3e9a38395d1712d539498164e023fe9b5e1`；原 paper_finalization SEAL/报告未改动。

## 附录 B：崩溃前后身份一致性、CUDA/PyTorch 环境与 316 中心覆盖核验

- 核验总结果：`all_checks_passed=True`；结构化文件：`/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/INTEGRITY_AND_COVERAGE.json` SHA256 `9a760179b86b030ea196c42469f1e44cf89aad184c69fa7e68f4eccf6a343f49`。
- 代码身份：`lock_implementation_hashes_match=True`；`pre_crash_audit_source_files_match_current=True`（崩溃前 CPU 审计生成的 source SHA 与当前所有模型源文件/core.py 一致）；`pre_crash_core_matches_audit=True`；`audit_sha_matches_lock=True`；`smoke_sha_matches_lock=True`；`pre_crash_code_files_predate_crash=True`；`torch_package_predates_crash=True`。`validate_resume.py` 为崩溃后新增恢复脚本（不在崩溃前审计/原验证中调用），其 SHA 也记入 POLICY_LOCK。
- 权重/配置/数据身份：`checkpoint_sha_locked=True`（SHA `10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a`）；`config_sha_ok=True`（`562b0600b3c1fac65f3432fed5a208064baa88bfc353bd5cf2dfcfc5d79de579`）；`validation_manifest_sha_ok=True`；`q30_manifest_sha_ok=True`；`q30_manifest_digest_ok=True`；`sealed_reference_identity=True`；`smoke_state_unchanged_and_checkpoint_equal=True`；`partial_csv_sha_preserved=True`；`partial_log_sha_preserved=True`；`resume_log_preserved=True`。
- 316 中心覆盖：`validation_rows_1580=True`；`validation_unique_frame_policy_1580=True`；`validation_no_missing_unique_order=True`（missing=[]，extra=[]，image_mismatch=[]，seq_mismatch=[]）；`partial_complete_rows_1225=True`；`combined_resumed_rows_355=True`；`kept_partial_rows_exact_match_crash_site=True`；`partial_frame245_discarded_rows_4=True`；`frame245_recomputed_all_5_policies=True`；`frame244_count_5_seam_not_added=True`；`seam_check_passed=True`；`seam_frame_244_not_extra_sample=True`；`pooled_region_pixels_match_all_316_centers=True`。
- 环境快照：Python `3.11.15`（`/root/Qtt/MTRC-IPT-Experiments/.venv-ipt/bin/python`）；PyTorch `2.10.0+cu128`；torch CUDA `12.8`；cuDNN `91800`；GPU `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`（显存 `97886.6 MiB`，compute capability `[12, 0]`）；Windows NVIDIA 驱动 `32.0.15.8180`；崩溃前/续跑使用同一 venv 路径。
- 代码文件时间/哈希：`{"__init__.py": {"sha256": "d13a1600fa44c514aaa187bf9fab4b493f4c86946761b098c15b89a48d248801", "mtime_utc": "2026-12-27T09:41:37Z", "before_crash": true, "added_after_crash": false}, "audit_cpu.py": {"sha256": "5913e9cf601fe611ecbbf087501dc13a49a44f0ff563931cd27ece5d40d029de", "mtime_utc": "2026-12-27T09:44:58Z", "before_crash": true, "added_after_crash": false}, "core.py": {"sha256": "706efe183518c76991555180e8367429d6b0e173ffa1f6f3239964d2f23721b5", "mtime_utc": "2026-12-27T09:50:00Z", "before_crash": true, "added_after_crash": false}, "smoke.py": {"sha256": "62d87aa3766175748db9a7036a4c56d16fa7d3fb1c7171405aba97e922d22e6a", "mtime_utc": "2026-12-27T09:47:36Z", "before_crash": true, "added_after_crash": false}, "validate.py": {"sha256": "09f03bdbf544b31a108a09b87428c9c84adb602677ffc416edb879560240e846", "mtime_utc": "2026-12-27T09:52:03Z", "before_crash": true, "added_after_crash": false}, "validate_resume.py": {"sha256": "824569272930cf4c2468c3f7112e7e306db39fb033bfcc1eb38f08c8ca11fc2f", "mtime_utc": "2026-12-28T00:47:11Z", "before_crash": false, "added_after_crash": true}}`
- 审计源文件哈希核对：`{"/root/Qtt/MTRC-IPT-PaperFinalization-20261226/models/model.py": {"audit_sha256": "0d67336a4293650c3f4ae8a19eb3f8d97de07cf1c94597fbc19d808d262b36d6", "current_sha256": "0d67336a4293650c3f4ae8a19eb3f8d97de07cf1c94597fbc19d808d262b36d6", "matches": true}, "/root/Qtt/MTRC-IPT-PaperFinalization-20261226/models/stage2_spatial.py": {"audit_sha256": "88c8a66be63a82cd40044760892331262e3f657da974c369b9c14365ffe556d4", "current_sha256": "88c8a66be63a82cd40044760892331262e3f657da974c369b9c14365ffe556d4", "matches": true}, "/root/Qtt/MTRC-IPT-PaperFinalization-20261226/models/stage3_trcm.py": {"audit_sha256": "0e4f9ca111c2f55afe1eeb8aa7ab6de7e4ddaeb8e75b5d7a37ec48f93f1a9478", "current_sha256": "0e4f9ca111c2f55afe1eeb8aa7ab6de7e4ddaeb8e75b5d7a37ec48f93f1a9478", "matches": true}, "/root/Qtt/MTRC-IPT-PaperFinalization-20261226/models/mtrc_net.py": {"audit_sha256": "76ca0b0c9330ede15cd0b5b0e39dd06dd79201f1240abc9a504059b41b1aa18f", "current_sha256": "76ca0b0c9330ede15cd0b5b0e39dd06dd79201f1240abc9a504059b41b1aa18f", "matches": true}, "/root/Qtt/MTRC-IPT-PaperFinalization-20261226/models/candidate_reliability.py": {"audit_sha256": "f196c68a214ce862f0563fd35ca8d8025559f3dd42c6501e309a5bcedc159f2e", "current_sha256": "f196c68a214ce862f0563fd35ca8d8025559f3dd42c6501e309a5bcedc159f2e", "matches": true}, "/root/Qtt/MTRC-IPT-PaperFinalization-20261226/inference/mtrc_inference.py": {"audit_sha256": "cfb72452d709e5ccc04aa50c07f40b88baca2899411af89bfc3de6df271e4a55", "current_sha256": "cfb72452d709e5ccc04aa50c07f40b88baca2899411af89bfc3de6df271e4a55", "matches": true}, "/root/Qtt/MTRC-IPT-PaperFinalization-20261226/auxq_mixed_precision/core.py": {"audit_sha256": "706efe183518c76991555180e8367429d6b0e173ffa1f6f3239964d2f23721b5", "current_sha256": "706efe183518c76991555180e8367429d6b0e173ffa1f6f3239964d2f23721b5", "matches": true}}`
- 区域像素总数（316 中心）：`{"full": 103546880, "blind": 3536142, "interior": 2749372, "depth_2_4": 1091374, "depth_4_6": 765576, "depth_ge6": 892422, "boundary": 786770, "non_blind": 100010738}`

## 附录 A：WSL 崩溃事件调查与验证续跑说明

- 现象：2026-12-27 19:00:41 CST（11:00:41 UTC）验证正在处理 frame 245（C2 已落盘、C3 前向进行中）时 WSL 终端/进程突然中断；WSL 上一 boot journal 最后记录 19:00:39 CST，Windows 侧 Hyper-V VmSwitch 最后日志 19:02:41 CST；WSL 重启后为 2026-12-28 08:39 CST（Windows 启动 08:36:59 CST）。
- 根因证据（Windows 事件日志）：`Microsoft-Windows-Kernel-Power 41`（未正常关机）、`EventLog 6008`（意外关闭）、`Microsoft-Windows-WER-SystemErrorReporting 1001`：检测错误 `0x00000050 (0xfffff802000000cc, 0x0, 0xfffff8028d1f81b6, 0x2)` = `PAGE_FAULT_IN_NONPAGED_AREA`，dump `C:\Windows\Minidump\122826-90515-01.dmp`；`1019` 仅提示“可能相关的驱动程序：nvlddmkm.sys”（NVIDIA Windows 内核驱动 32.0.15.8180）。按审核要求：**Windows 宿主内核 BSOD 已确认；NVIDIA 驱动/`nvlddmkm.sys` 根因仍标记为疑似**，Minidump 因 Windows ACL 未能读取分析，尚无 dump 级明确证据。
- 排除项：WSL 上一 boot journal 无 OOM killer/内存耗尽/内核 panic（仅出现 WSL 网络 CheckConnection 日志与 18:23/18:41/18:44 systemd-journald watchdog 超时重启）；宿主物理内存 255.7 GB、无 WHEA/Resource-Exhaustion 事件；验证进程峰值显存 allocated ~20.1 GiB / reserved ~31.8 GiB（GPU 97,887 MiB 中），显存/内存均未触顶。结论：**已确认 Windows 宿主内核 BSOD 0x50 导致 WSL VM 被强制终止，非模型/评测代码异常或 WSL OOM；NVIDIA 驱动根因疑似但未由 Minidump 明确证实**。
- 现场保留：崩溃前 `validation_per_frame.csv`（1229 完整行，SHA256 `b4db13155df13f92ba0f2e5fc0de6af1be5ac4bb8a5052e4ff7326e5b96cac46`）与原 validation.log（SHA256 `6ed95bf64b201057e545e73f0ffed6065c8fcd532254c094932be0d6235bcea2`）已原样保存于 `crash_incident/validation_partial/` 与 `crash_incident/validation.log`，未被修改。
- 续跑一致性：新进程重跑崩溃前最后完整帧 frame 244（5 策略）对照保留 CSV：`ok=True`，`max_abs_diff=0.0`，`mismatch_count=0`；确认同实现/同权重/同确定性设置下续跑与崩溃前逐位一致。
- 续跑范围与重建：{"pooled_sse": "Reconstructed from preserved per-frame PSNR and CPU region pixel counts: sse=n*255^2*10^(-psnr/10); max roundtrip PSNR error 3.553e-15 dB", "per_frame_rows": "Preserved exact rows reused verbatim for frames 0..244", "diff_stats": "D,V,Q,neighbor_probs,out_Y_final full stats replayed for all 316; max-only keys replayed for max/frames/equal over all 316, mean/rms continuation-only; out_blind_detect/out_res continuation-only", "feature_stats_scope": {"resumed_frames": 71, "unavailable_partial_frames": 245, "note": "raw feature dynamic-range samples for frames 0..244 were in-memory only and lost in host BSOD; per-frame diff stats cover all 316"}, "histogram_scope": {"resumed_frames": 71, "unavailable_partial_frames": 245, "note": "exact output/delta_T diff histograms computed on resumed frames 245..315; per-frame output-diff distribution covers all 316 frames"}, "protected_dtypes_scope": "resumed_frames_245_315_only", "fp32fast_equivalence": "Resumed frames full torch.equal; preserved frames verified zero across all stored per-frame CSV diff columns (required outputs and key candidate representations)"}
- 续跑脚本 `auxq_mixed_precision/validate_resume.py` 仅做崩溃恢复（重放保留逐帧行、续跑 frame 245..315、合并/门禁/锁定）；核心推理 `core.py` 与候选策略、原 `validate.py` 均未改动。续跑中首次启动因脚本 `key_n` 初始化遗漏 FP32_FAST 报 KeyError（在任何正式续跑帧前停止），保留日志 `crash_incident/resume_attempt1_keyerror.log`，修复后重新执行。
- 教训/防护：后续 GPU 任务避免并发调用 `nvidia-smi`（崩溃前存在挂起的 nvidia-smi 查询）；建议在 Windows 侧更新/回退 NVIDIA 驱动前不要进行长时 GPU 训练/评测；本报告保留全部现场与续跑证据，未放宽任何门禁或修改封存权重/数据/历史结果。

