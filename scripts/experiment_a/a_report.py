"""Chinese audit report. Only completed, verified validation passes may enter."""

from a_metrics import REGIONS, DEEP, PRIMARY, ratio

NAMES = dict(
    full="Full",
    blind="Blind",
    interior="Interior",
    depth_2_4="Depth 2–4",
    depth_4_6="Depth 4–6",
    depth_ge6="Depth ≥6",
    boundary="Boundary",
    non_blind="Non-blind",
)
SCOPES = dict(all="总体", **{"001": "序列 001", "002": "序列 002"})


def n(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def pct(x):
    return "—" if x is None else f"{100 * x:.3f}%"


def join(labels):
    return "、".join(labels) or "无"


def grid(header, rows):
    return "\n".join(
        [
            "| " + " | ".join(row) + " |"
            for row in [header, ["---"] * len(header), *[[str(v) for v in r] for r in rows]]
        ]
    )


def findings(results, decision):
    def db(k, region="full"):
        return results[k]["regions"]["all"][region]["net_psnr"]

    exp = [k for k in results if k != "H0"]
    best = max(map(db, exp))
    higher = [k for k in exp if db("H0") > db(k)]
    lower = [k for k in exp if db("H0") < db(k)]
    ties = [k for k in exp if db("H0") == db(k)]
    ref = results["E1"]
    d = ref["regions"]["all"][DEEP]
    tail = ref["deep"]["all"]
    share = d["net_off_share"]
    causes = {
        "掩码关闭": tail["missed_sse"],
        "补偿方向相反": tail["opposite_sse"],
        "同向补偿不足或零补偿": tail["short_sse"],
        "补偿过量或目标为零": tail["excess_sse"],
        "目标与预测相等": tail["exact_sse"],
    }
    main = join([k for k, v in causes.items() if v == max(causes.values())])
    explanation = (
        f"关闭区占 {pct(share)}，开启区占 {pct(d['net_on_share'])}。按互斥类别，SSE 最大的是{main}。"
        if share is not None
        else "该区 SSE 为零，无剩余误差可归因。"
    )
    frac = tail["fraction_for_half_sse"]
    concentration = (
        "没有非零误差。"
        if frac is None
        else f"最差 1% 贡献深层 SSE 的 {pct(tail['top1_deep_share'])}，最差 10% 贡献 {pct(tail['top10_deep_share'])}。"
        f"累计到一半 SSE 需要 {pct(frac)} 的深层像素。"
        + (
            "最差 1% 已承担当中至少一半。"
            if tail["top1_deep_share"] >= 0.5
            else "仅消除最差 1% 仍会留下超过一半 SSE。"
        )
    )
    if decision["ceiling_blocks"]:
        b = (
            "不建议进入 B。固定掩码和 Spatial Res 时，理想上界仍不足以通过 "
            + join(NAMES[k] for k in decision["ceiling_blocks"])
            + " 的门槛。"
        )
        c = "不建议进入 C。更换残差损失无法突破相同的固定融合上界。"
    elif decision["selected"]:
        b = f"暂缓 B。{decision['selected']} 已通过 A 的预设晋级条件，按规划停止搜索。"
        c = "暂缓 C，保留本次诊断作为后续研究依据。"
    else:
        b = "建议另行批准 B 的单轮对照。A 没有候选通过全部标准，固定门控的理想上界尚未排除收益。"
        c = (
            "值得作为后续假设，限 B 未晋级且仍有可补偿的深层误差时再对照。"
            if d["net_on_sse"] > d["net_off_sse"]
            else "暂缓。关闭区贡献至少一半深层 SSE，先复查门控限制和 B 的结果。"
        )
    return [
        f"1. Exp07 中 Full 最高为 **{join(k for k in exp if db(k) == best)}**，{n(best, 6)} dB。"
        + "已复评的顺序为 "
        + "，".join(f"{k} {n(db(k), 6)}" for k in sorted(exp, key=db, reverse=True))
        + " dB。"
        + ("" if "E5" in exp else "E5 未复评，无法判断其排名。"),
        f"2. H0 的 Full 为 {n(db('H0'), 6)} dB。H0 严格胜过的候选有 {join(higher)}，落后于 {join(lower)}，持平项为 {join(ties)}。各区域单列，避免把全图优势推广到深层。",
        "3. E1 深层的误差分解显示"
        + explanation
        + "关闭区保留 Spatial Res 的误差。开启区偏差可观测，无法单靠本实验归因到学习率、损失或运动。",
        "4. E1 的深层误差集中度如下。" + concentration,
        f"5. **实验 B**　{b}E1 相对 H0 的 Full 变化 {n(db('E1') - db('H0'), 6)} dB，Depth ≥6 变化 {n(db('E1', DEEP) - db('H0', DEEP), 6)} dB。A 没有不同学习率的对照，无法证实低学习率有效。",
        f"6. **实验 C**　{c}E1 最差 1% 的 SSE 中开启区占 {pct(ratio(tail['top1_on_sse'], tail['top1_sse']))}。平方损失能否降低全帧误差、能否保持边界，仍需受控验证。",
    ]


def report(protocol, results, decision):
    a = protocol["audit"]
    checks = a["checkpoints"]

    def rows(scope):
        for label, item in results.items():
            for key in REGIONS:
                yield label, NAMES[key], item["regions"][scope][key]

    def tails(scope):
        return [(k, r["deep"][scope]) for k, r in results.items()]

    lines = [
        "# 实验 A　Block-v1 全帧验证复评审计",
        f"运行 `{protocol['run']}`。仅使用原始验证集的 316 个五帧中心，001 有 266 帧，002 有 50 帧。共 {316 * len(results)} 次前向，零更新。未调用正式测试，未更换历史权重或论文结果。",
        "## 结论与后续建议",
        *findings(results, decision),
        "## 权重和复评证据",
        f"Exp07 运行 `{a['run_id']}`，训练提交 `{a['training_head']}`，复评提交 `{protocol['code']['head']}`。验证中心 SHA256 为 `{protocol['validation']['ids_sha256']}`。完整内容、环境和协议见 `preregistered.json`。",
        grid(
            [
                "候选",
                "源轮次",
                "追加轮次",
                "来源步数",
                "D / R 张量",
                "严格加载",
                "耗时秒",
                "峰值 reserved MiB",
            ],
            [
                (
                    k,
                    c["source_epoch"],
                    c["epoch"],
                    c["source_step"],
                    f"{c['d_tensors']} / {c['r_tensors']}",
                    "通过",
                    n(results[k]["seconds"], 1),
                    n(results[k]["peak_reserved_mib"], 1),
                )
                for k, c in checks.items()
            ],
        ),
        grid(
            ["来源", "绝对路径", "SHA256"],
            [
                (k, f"`{v['path']}`", f"`{v['sha256']}`")
                for k, v in {"Stage-1": a["stage1"], **checks}.items()
            ],
        ),
        ("E5 已核验，独立凭据为 `" + a["e5"]["proof"] + "`。" if a["e5"]["included"] else a["e5"]["reason"]),
        "H0 为历史 E10，追加步数为 0。逐张量核验 D、R，缺失及多余键均为 0。各候选冻结参数和 Spatial Res 哈希与 Exp07 训练首尾一致。同一帧输入、GT、真值掩码、Spatial Res、原始和填充后预测掩码均逐字节比对。",
        "规划表列示的 Depth ≥6 合计为 892,420。正式分区逐帧统计结果为 "
        + "，".join(
            f"{name} {results['H0']['regions'][scope][DEEP]['pixels']:,}" for scope, name in SCOPES.items()
        )
        + "。以下按逐帧实测计数汇总，未改动分区定义。",
        "## 全帧 PSNR 对照",
        grid(
            ["候选", *NAMES.values()],
            [(k, *[n(v["regions"]["all"][r]["net_psnr"]) for r in REGIONS]) for k, v in results.items()],
        ),
        "每个候选用完全相同的五帧窗口。batch 1，原分辨率 512×640，original_fp32，无分块、无量化。一次前向同时取 Spatial Res 和 MTRC-Net。以 float64 将预测乘 255 后同 uint8 GT 比较，先累积 SSE 和像素数再计算 PSNR。空区域或无定义比值用 —。表内展示舍入，决策使用原始精度。",
        "## 中心损失与原始记录",
        grid(
            [
                "来源",
                "原 val_L_TRC",
                "复评 val_L_TRC",
                "复评减原值",
                "原 Full dB",
                "原 Depth ≥6 dB",
                "复评 Full dB",
                "复评 Depth ≥6 dB",
            ],
            history_rows(a, results),
        ),
        "中心损失调用 Trainer_BlockV1._paper_trc_loss，128×128 窗，paper_l1，λ₀=0.2，逐帧平均。旧日志来自 epochs.csv 和可用的 bv1_val_e*.json。历史训练验证在归一化浮点上作差，本轮遵循全帧 float64 口径。保留差异，旧日志不进入排名。",
        "此次中心损失从低到高为 "
        + "、".join(sorted(results, key=lambda k: results[k]["val_trc"]["all"]))
        + "。Full 从高到低为 "
        + "、".join(
            sorted(results, key=lambda k: results[k]["regions"]["all"]["full"]["net_psnr"], reverse=True)
        )
        + "。",
        "## 相对 E1 的预设判定",
        "总体阈值依优先级为 Full ≥ +0.020、Depth ≥6 ≥ +0.050、Interior ≥ +0.030、Blind ≥ 0、Boundary ≥ −0.050 dB。两条序列的前三项均须 ≥ −0.10 dB。精确平手取追加步数较少者。单项领先不触发晋级。",
        grid(
            ["候选", "ΔFull", "ΔDepth ≥6", "ΔInterior", "ΔBlind", "ΔBoundary", "未过项"],
            [
                (k, *[n(v["changes"]["all"][x], 6) for x in protocol["priority"]], join(v["failed"]))
                for k, v in decision["delta_vs_E1"].items()
            ],
        ),
        "通过全部条件的候选为 "
        + join(decision["qualified"])
        + "。本轮验证晋级者为 "
        + (decision["selected"] or "无")
        + "。未晋级时保留 E1 作为参照。仅记录决策，未复制或替换任何权重。",
        "下表以 E1 为基准，假设所有开启像素误差都能消除，最大增益为 10 log₁₀(SSE / SSE关闭)。该上界只说明必要条件。",
        grid(
            ["区域", "SSE 关闭", "理想增益上界 dB", "晋级线 dB"],
            [
                (
                    NAMES[k],
                    n(x["net_off_sse"]),
                    (
                        "0"
                        if not x["net_sse"]
                        else "无有限上界"
                        if not x["net_off_sse"]
                        else n(x["ideal_gain_ceiling_db"], 6)
                    ),
                    protocol["promotion_db"][k],
                )
                for k in PRIMARY
                for x in [results["E1"]["regions"]["all"][k]]
            ],
        ),
        "两序列按各自像素汇总。下表依次给出 001 与 002 的增益。重叠窗口不能视作独立样本。",
        grid(
            ["候选", "区域", "Δ001", "Δ002", "均提升"],
            [
                (
                    k,
                    NAMES[key],
                    n(c["001"][key], 6),
                    n(c["002"][key], 6),
                    "是" if min(c["001"][key], c["002"][key]) > 0 else "否",
                )
                for k, v in decision["delta_vs_E1"].items()
                for c in [v["changes"]]
                for key in PRIMARY
            ],
        ),
    ]
    for s, title in SCOPES.items():
        lines.extend(
            [
                f"## {title}的区域结果",
                "每个增益均为 MTRC-Net 减 Spatial Res，SSE 降幅为 Spatial Res 减 MTRC-Net。负收益保留。",
                grid(
                    [
                        "候选",
                        "区域",
                        "像素数",
                        "Spatial Res SSE",
                        "MTRC-Net SSE",
                        "SSE 降幅",
                        "Spatial Res dB",
                        "MTRC-Net dB",
                        "增益 dB",
                    ],
                    [
                        (
                            k,
                            r,
                            v["pixels"],
                            *[
                                n(v[t])
                                for t in (
                                    "res_sse",
                                    "net_sse",
                                    "sse_reduction",
                                    "res_psnr",
                                    "net_psnr",
                                    "gain_db",
                                )
                            ],
                        )
                        for k, r, v in rows(s)
                    ],
                ),
                f"### {title}的掩码与 SSE 分解",
                "原始覆盖为 B_pred，开启以 paper_fill 后的 M_b 为准。Non-blind 开启率即误触发率。截断率分母是区域总像素。关闭处两路输出完全相同。",
                grid(
                    [
                        "候选",
                        "区域",
                        "原始覆盖",
                        "开启率",
                        "开 / 关像素",
                        "Spatial Res 开 SSE",
                        "MTRC-Net 开 SSE",
                        "关 SSE",
                        "关闭占比",
                        "截断率",
                    ],
                    [
                        (
                            k,
                            r,
                            pct(v["raw_coverage"]),
                            pct(v["coverage"]),
                            f"{v['on_pixels']} / {v['off_pixels']}",
                            n(v["res_on_sse"]),
                            n(v["net_on_sse"]),
                            n(v["net_off_sse"]),
                            pct(v["net_off_share"]),
                            pct(v["clip_rate"]),
                        )
                        for k, r, v in rows(s)
                    ],
                ),
                f"### {title}的深层误差",
                "对范围内全部 Depth ≥6 像素按最终平方误差降序排序，取向上取整的 1%，平手按帧、行、列顺序。各分母分别为本范围深层和全图 SSE。余下 RMSE 与中位绝对误差单位为灰度级。",
                grid(
                    [
                        "候选",
                        "最差数 / 总数",
                        "最差 1% SSE",
                        "占深层",
                        "占全图",
                        "其中开启 SSE",
                        "最差 10% 占深层",
                        "一半 SSE 所需像素占比",
                        "余下 RMSE",
                        "绝对误差中位数",
                    ],
                    [
                        (
                            k,
                            f"{d['top1_pixels']} / {d['pixels']}",
                            n(d["top1_sse"]),
                            pct(d["top1_deep_share"]),
                            pct(d["top1_full_share"]),
                            n(d["top1_on_sse"]),
                            pct(d["top10_deep_share"]),
                            pct(d["fraction_for_half_sse"]),
                            n(d["remaining_rmse"]),
                            n(d["median_abs_error"]),
                        )
                        for k, d in tails(s)
                    ],
                ),
                "按截断前 ΔT 与 GT − Spatial Res 的方向和幅度分类，前五个 SSE 列互斥，加总等于最终深层 SSE。补偿后恶化与截断可重叠。相关系数、标准差比和残差 MSE 仅统计开启部分。",
                grid(
                    [
                        "候选",
                        "关闭",
                        "反向",
                        "不足",
                        "过量",
                        "正好",
                        "截断 SSE",
                        "恶化 SSE",
                        "相关系数",
                        "标准差比",
                        "残差 MSE",
                    ],
                    [
                        (
                            k,
                            *[
                                n(d[t])
                                for t in (
                                    "missed_sse",
                                    "opposite_sse",
                                    "short_sse",
                                    "excess_sse",
                                    "exact_sse",
                                    "clipped_sse",
                                    "worse_than_res_sse",
                                    "on_pearson",
                                    "on_delta_target_std_ratio",
                                    "on_residual_mse",
                                )
                            ],
                        )
                        for k, d in tails(s)
                    ],
                ),
                grid(
                    ["候选", "深层中心窗 SSE", "深层窗外 SSE", "全帧中心窗 SSE", "全帧窗外 SSE"],
                    [
                        (
                            k,
                            *[
                                n(v["regions"][s][r][t])
                                for r in (DEEP, "full")
                                for t in ("net_center_sse", "net_outer_sse")
                            ],
                        )
                        for k, v in results.items()
                    ],
                ),
            ]
        )
    lines.extend(
        [
            "## 原始记录",
            "每个权重目录保留 loaded.json、frames.csv、per_image_regions.csv、per_image_deep.csv、regions.csv、deep.csv、score.json、deep_pixels.npz 和 worst_1pct.csv。帧号与坐标从 0 开始。核验清单为 SHA256SUMS，选优依据为 decision.json。实验 A 到此停止。",
        ]
    )
    return "\n\n".join(lines) + "\n"


def history_rows(a, results):
    for k in ("H0", "E1", "E5", "E10"):
        old = a["history_trc"].get(k)
        archived = a["historical_validation"].get(k, {}).get("regions", {})
        new = results[k]["val_trc"]["all"] if k in results else None
        yield (
            k,
            n(old, 10),
            n(new, 10),
            n(new - old, 10) if new is not None and old is not None else "—",
            *[n(archived.get(r, {}).get("psnr_blk"), 6) for r in ("full", DEEP)],
            *[
                n(results[k]["regions"]["all"][r]["net_psnr"], 6) if k in results else "—"
                for r in ("full", DEEP)
            ],
        )
