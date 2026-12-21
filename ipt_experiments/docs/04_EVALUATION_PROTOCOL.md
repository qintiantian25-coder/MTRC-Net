# 正式评价协议与结果溯源

## 根目录和清单

- General 的 general_root 为七类综合盲元。Block-v1 使用 block_v1_root。训练、验证、外层测试分别为 train、val、test 三组 `<split>_blur/<seq>/*.png`、`<split>_sharp/<seq>/*.png`、`<split>_mask/<seq>/blind_pixel_coords.csv`。可选 flash_pixel_coords.csv 含 frame_name,x,y。静态坐标须有 x,y 两列，均为零基像素。
- 四档分别读取 `severity_root/{Q06,Q12,Q18,Q30}/test_blur` 和同级 test_mask。GT 唯一来自 `block_v1_root/test_sharp`。不制作 val 链接，不在 test 上运行 trainer.validate。七类 General 和四档输入不能相互替代。
- manifest.py 按序列分组、自然排序，使用文件名末尾数字检查连续性，检查全序列 GT 相对路径、图像可读性和尺寸、坐标列与越界、闪烁帧归属。每序列至少 5 帧。若正式文件使用时间戳或非单位步长，先取得可靠的时序映射。不可跳过检查。
- 对全部方法去掉每个序列首尾各两帧。清单记 sequence、center_frame、previous_2、previous_1、next_1、next_2、input_path、gt_path、mask_path、flash_path、severity、image 及序列文件内容 SHA256。单帧网络只读中心帧。每档须有 461 个中心，且 ID 与共享 GT 的中心清单相等。汇总时再核对同一测试集的 ID 和同目标的 manifest 哈希。软件验证单独使用临时 verification_only 配置、独立结果目录和单中心小样本。
- 存储键为 `evaluation/<model>/<training_dataset>/<variant>/<run_id>/<test_dataset>/<severity>/<best-hash>/test/<manifest-hash>/`。比较完整文件集合及预测哈希，拒绝漏图、多图和尺寸错误。禁止测试集选优，不支持 latest 推理。若真实数据变更，指定新 run_id。

## Table I

执行 `evaluation/evaluate.py` 的 calculate_psnr、calculate_ssim、blind_psnr_from_stats 和坐标读取逻辑。对截断到 [0,1] 的预测乘 255 后四舍五入存 PNG。全图 PSNR 为逐图有限 PSNR 平均，无有限项时留空。SSIM 按逐图 11×11 高斯窗，sigma=1.5，有效区域平均。每图静态与当帧闪烁坐标取并集去重。盲元 MAE 为绝对误差总和除像素总数，RMSE 为总平方误差除像素总数再开方，Blind PSNR 使用正式函数。OR@t 按所有盲元中绝对误差严格小于 t 的比例乘 100，t 为 5、10、20。保留每图未经舍入的和与计数。禁止平均每图的盲元百分比。

## Table II、IV、V 和 IX

依据 `evaluation/eval_severity.py::per_sample` 与 `training/train_blockv1.py::Trainer_BlockV1.validate`。正式脚本通过映射的 val_* 目录评测，本工程从真实 test_* 读取并独立统计。使用裁剪后的浮点预测保存 .npy，PNG 仅供观察。按 255 灰度尺度以 float64 累加 SSE，PSNR = 10 log10(255² / max(SSE/N, 1e-12))。原实现部分中间量为 float32，末位可能存在浮点差异。区域无像素则不填值。

- Full 为全图，Blind 为 GT 盲元集合。
- Interior 使用 models.mtrc_net.blind_region_gate_np。8 连通，面积至少 21，OpenCV DIST_L2、maskSize=5，深度至少 2。
- Boundary 依据正式 validate 明确实现，取 Blind 减 Interior，包含被面积过滤的小分量。深度 [2,4)、[4,6)、[6,∞) 在全部盲元上独立分层，未先做面积过滤，三者之和未必等于 Interior。
- 上述区域仅用于评价。Stage-3 paper_l1 的正区为中心监督窗内的所有 GT 盲元，负区权重 0.2。推理对 IBPD >= 0.5 做封闭孔填充，使用 clip(clip(Res)+M_b×Delta_T,0,1)。点采样的时间优先布局去掉中心帧后仅 4、13、22、31 的特征和几何可用。Exp06 仅将 (V−Res)×G 改为 V×G，预测头仍是有符号残差。显式差分所用 Res 遵循正式 res_conv2 hook。
- 运动清单仅接受作者固定的 sequence,motion_group CSV，每序列一行，值 Low/Medium/High。五方法必须覆盖完全相同的 Q30 中心帧和逐图区域像素数。按组累加 SSE/N，给出序列数、中心数、像素数、PSNR 和相对 Spatial Res 的 dB 差值。运动量定义及阈值来自外部协议，程序不拟合阈值。

## Table VIII 与输出

真实红外 real_ir_root 直接指向按序列组织的原始帧，不读 GT。清单预检拒绝非 8 位输入，须先确认原始位深及归一化。使用作者提供的 real_evaluator，接口见 06。无评估器可先 infer，禁止自造 R 或 LocalStd。

每次实测保留 manifest.csv、predictions/、predicted.json、per_image_metrics.csv、pooled_metrics.csv 和 summary.json。后者关联模型、配置、训练集、测试集、Git、checkpoint、统计协议、清单和原始指标路径及摘要。tables/<run_id>/<摘要>/report.json 标记缺项并定位各实验的 summary。表格 CSV 保存计算精度，Markdown 展示精度默认 OR 两位、SSIM 四位、其余三位小数。没有实测的整张表不创建，部分行缺失值在报告中列出。Table IX 的来源单独写入 Table_IX.sources.json。只汇总新运行，不读取作者历史结果作为填充值。
