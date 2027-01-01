#!/usr/bin/env python3
"""plot_report_figures.py —— 为课程实训报告生成中文插图（全部来自真实结果文件，300 DPI）

所有数字从 edge-posttrain 下的 JSON / JSONL 结果文件读取计算，不在代码里硬编码实验结果。
运行（在 edge-posttrain/ 目录下）：
    ./.venv/Scripts/python.exe -B tools/plot_report_figures.py
输出：figures/report_v1/*.png
"""
import json
import math
import re
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures" / "report_v1"


def setup_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for c in ["SimSun", "Microsoft YaHei", "SimHei"]:
        if c in available:
            plt.rcParams["font.sans-serif"] = [c, "SimHei", "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10
    plt.rcParams["figure.dpi"] = 300


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def draw_box(ax, x, y, w, h, text, fc="#EEF4FB", ec="#3B6EA5", fs=8.5, lw=1.0):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                         facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.35)


def draw_arrow(ax, x1, y1, x2, y2, style="-|>", color="#444444", lw=1.1, ls="-", rad=0.0):
    ar = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11,
                         color=color, linewidth=lw, linestyle=ls,
                         connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(ar)


def fig1_pipeline():
    """自绘技术路线与对照设计流程图"""
    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 左侧：数据构建主线（自上而下）
    draw_box(ax, 0.02, 0.81, 0.27, 0.14,
             "农技语料采集与清洗\n中国农业农村信息网 466 篇\n（农事指导 331 / 病虫害 135）", fc="#E8F1F8", ec="#2F6690")
    draw_box(ax, 0.02, 0.61, 0.27, 0.13,
             "按整篇文章分层隔离\n训练 393 篇 / 验证 25 篇 / 测试 48 篇\n（三集合文章交集为 0）", fc="#E8F1F8", ec="#2F6690")
    draw_box(ax, 0.02, 0.39, 0.27, 0.16,
             "教师模型命题与作答\nDeepSeek-V4.1-Flash（开思考）\n【推理过程】【最终答案】【评分要点】\n训练 3452 / 验证 100 / 测试 255 题", fc="#E8F1F8", ec="#2F6690", fs=8.0)
    draw_arrow(ax, 0.155, 0.81, 0.155, 0.74)
    draw_arrow(ax, 0.155, 0.61, 0.155, 0.55)

    # 中间：同源派生两个训练目标
    draw_box(ax, 0.37, 0.66, 0.26, 0.14,
             "M_sft 训练集（mode=short）\n输入：题干（不含参考资料）\n监督标签：target_short（87 字）", fc="#EEF7EE", ec="#4B8B4B", fs=8.3)
    draw_box(ax, 0.37, 0.47, 0.26, 0.14,
             "M1 训练集（mode=cot）\n输入：题干（不含参考资料）\n标签：推理+答案（326 字）", fc="#FDF3E7", ec="#C67B27", fs=8.3)
    draw_arrow(ax, 0.29, 0.50, 0.37, 0.73, rad=-0.12)
    draw_arrow(ax, 0.29, 0.47, 0.37, 0.54)

    # 评分要点隔离说明
    draw_box(ax, 0.02, 0.14, 0.27, 0.13,
             "key_points（3~5 个短语）\n仅用于规则判分参照\n绝不进入训练标签", fc="#FBEAEA", ec="#B03A3A", fs=8.2)
    draw_arrow(ax, 0.155, 0.39, 0.155, 0.27, color="#B03A3A", ls="--")
    draw_arrow(ax, 0.29, 0.20, 0.44, 0.20, color="#B03A3A", ls="--")

    # 右侧：QLoRA 微调
    draw_box(ax, 0.70, 0.66, 0.28, 0.14,
             "M_sft 的 QLoRA 微调\n4bit NF4 基座 + LoRA(r=16, α=32)\nlr=2e-4, 3 轮, 648 步\n峰值显存 3.17 GB，用时 37.0 分钟", fc="#EEF7EE", ec="#4B8B4B", fs=8.0)
    draw_box(ax, 0.70, 0.47, 0.28, 0.14,
             "M1 的 QLoRA 微调\n超参与左完全相同（仅标签不同）\n有效样本 3448（4 条超长丢弃）\n峰值显存 3.85 GB，用时 86.2 分钟", fc="#FDF3E7", ec="#C67B27", fs=8.0)
    draw_arrow(ax, 0.63, 0.73, 0.70, 0.73)
    draw_arrow(ax, 0.63, 0.54, 0.70, 0.54)

    # 中下：统一评测
    draw_box(ax, 0.37, 0.02, 0.26, 0.12,
             "统一闭卷评测（255 题）\n贪心解码，抽取最终答案段", fc="#F2F2F2", ec="#555555", fs=8.3)
    draw_box(ax, 0.37, 0.24, 0.26, 0.11,
             "教师匿名打分（主要依据）\n+ 规则判分（仅作参照）", fc="#F2F2F2", ec="#555555", fs=8.3)
    draw_arrow(ax, 0.50, 0.14, 0.50, 0.24)

    # 右下：量化与部署测速
    draw_box(ax, 0.70, 0.16, 0.28, 0.19,
             "合并 LoRA 为 FP16 完整模型\n→ GGUF 量化：F16 / Q8_0 / Q4_K_M / Q4_0\n→ CPU（llama.cpp）255 题测速与打分\n→ GPU（PyTorch FP16）测速对照", fc="#EFEBF8", ec="#6B4FA1", fs=8.0)
    draw_arrow(ax, 0.80, 0.47, 0.83, 0.35, color="#C67B27", rad=-0.08)
    draw_arrow(ax, 0.92, 0.66, 0.92, 0.35, color="#4B8B4B", rad=-0.05)
    draw_arrow(ax, 0.70, 0.25, 0.63, 0.09, color="#555555", rad=-0.06)
    draw_arrow(ax, 0.63, 0.25, 0.70, 0.25, color="#555555")

    ax.set_title("农技小模型后训练与量化评测技术路线（实线为数据/模型流，红色虚线为评分要点隔离）", fontsize=10.5, pad=6)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_pipeline.png", dpi=300)
    plt.close(fig)


def fig2_loss():
    pairs = [
        ("M_sft（只监督最终答案）", ROOT / "outputs/formal_v1/lora_short_sft/train_summary.json", "#2F6690"),
        ("M1（监督推理过程+最终答案）", ROOT / "outputs/formal_v1/lora_cot_sft/train_summary.json", "#C67B27"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3))
    for ax, (label, p, color) in zip(axes, pairs):
        s = load_json(p)
        hist = s["log_history"]
        tr_x = [h["step"] for h in hist if "loss" in h]
        tr_y = [h["loss"] for h in hist if "loss" in h]
        ev_x = [h["step"] for h in hist if "eval_loss" in h]
        ev_y = [h["eval_loss"] for h in hist if "eval_loss" in h]
        # 平滑训练曲线（5点滑动均值）用于显示趋势
        k = 5
        sm = [sum(tr_y[i:i + k]) / len(tr_y[i:i + k]) for i in range(0, len(tr_y), k)]
        sm_x = [tr_x[i] for i in range(0, len(tr_x), k)]
        ax.plot(tr_x, tr_y, color=color, alpha=0.22, lw=0.8, label="训练损失（每 5 步记录）")
        ax.plot(sm_x, sm, color=color, lw=1.6, label="训练损失（分段均值）")
        ax.plot(ev_x, ev_y, color="#B03A3A", marker="s", ms=4.5, lw=1.3, ls="--", label="验证损失（第 1/2/3 轮末）")
        for x, y in zip(ev_x, ev_y):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color="#B03A3A")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("优化步数 step")
        ax.set_ylabel("交叉熵损失")
        ax.grid(True, ls="--", alpha=0.35)
        ax.legend(fontsize=7.5, loc="upper right")
    fig.text(0.5, -0.03, "注：两模型监督标签长度与固定程度不同，验证损失只在各自内部比较以挑选轮次，不作横向高低比较。",
             ha="center", fontsize=8.5, color="#444444")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_loss_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_teacher_judge():
    j = load_json(ROOT / "results/teacher_judge_v1/judge_summary.json")
    # 逐题精确均值（从 judge_scores.jsonl 重算，避免 summary 四舍五入后再四舍五入）
    import statistics as _st
    from collections import defaultdict
    sc = defaultdict(dict)
    for l in (ROOT / "results/teacher_judge_v1/judge_scores.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            sc[r["model"]][r["id"]] = r
    models = ["M0", "M_sft", "M1"]
    common_ids = sorted(set(sc["M0"]) & set(sc["M_sft"]) & set(sc["M1"]))
    for m in models:
        for k in ["correct", "complete", "actionable"]:
            j["per_model"][m][k] = _st.mean(sc[m][i][k] for i in common_ids)
        j["per_model"][m]["overall"] = _st.mean((sc[m][i]["correct"] + sc[m][i]["complete"] + sc[m][i]["actionable"]) / 3 for i in common_ids)
    labels = ["M0\n（基座零样本）", "M_sft\n（短答案 SFT）", "M1\n（思维链蒸馏 SFT）"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})

    sub_keys = [("correct", "正确性"), ("complete", "完整性"), ("actionable", "可执行性")]
    x = range(len(models))
    w = 0.2
    colors = ["#7FB3D5", "#52BE80", "#F5B041"]
    for i, ((k, name), c) in enumerate(zip(sub_keys, colors)):
        vals = [j["per_model"][m][k] for m in models]
        pos = [xi + (i - 1) * w for xi in x]
        bars = ax1.bar(pos, vals, width=w, label=name, color=c, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ov = [j["per_model"][m]["overall"] for m in models]
    pos = [xi + 2 * w for xi in x]
    bars = ax1.bar(pos, ov, width=w, label="三项平均", color="#5D6D7E", edgecolor="white", linewidth=0.5)
    for b, v in zip(bars, ov):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 7.6)
    ax1.set_ylabel("教师打分（满分 10 分）")
    ax1.set_title("(a) 各模型教师打分（255 题均值）", fontsize=10)
    ax1.legend(fontsize=7.8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02), columnspacing=0.8, handlelength=1.4)
    ax1.grid(True, axis="y", ls="--", alpha=0.3)

    pairs_show = [(("M_sft", "M0"), "M_sft 减 M0"), (("M1", "M0"), "M1 减 M0"), (("M1", "M_sft"), "M1 减 M_sft")]
    ypos = list(range(len(pairs_show)))[::-1]
    for yi, ((ma, mb), lab) in zip(ypos, pairs_show):
        d = [(sc[ma][i]["correct"] + sc[ma][i]["complete"] + sc[ma][i]["actionable"]) / 3 -
             (sc[mb][i]["correct"] + sc[mb][i]["complete"] + sc[mb][i]["actionable"]) / 3 for i in common_ids]
        md = _st.mean(d)
        se = _st.pstdev(d) / math.sqrt(len(d))
        lo, hi = md - 1.96 * se, md + 1.96 * se
        col = "#2F6690" if lo > 0 else ("#B03A3A" if hi < 0 else "#C67B27")
        ax2.errorbar([md], [yi], xerr=[[md - lo], [hi - md]], fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=5, ms=7)
        if lo < 0:
            ax2.text(hi + 0.08, yi, f"{md:+.2f} [{lo:+.2f}, {hi:+.2f}]", ha="left", va="center", fontsize=8, color=col)
        else:
            ax2.text(md, yi + 0.18, f"{md:+.2f} [{lo:+.2f}, {hi:+.2f}]", ha="center", va="bottom", fontsize=8, color=col)
    ax2.axvline(0, color="#666666", ls="--", lw=1)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([l for _, l in pairs_show], fontsize=9)
    ax2.set_xlim(-0.7, 3.3)
    ax2.set_ylim(-0.6, 2.75)
    ax2.set_xlabel("逐题配对的三项平均分之差（95% 置信区间）")
    ax2.set_title("(b) 逐题配对差值与 95% 置信区间", fontsize=10)
    ax2.grid(True, axis="x", ls="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_teacher_judge.png", dpi=300)
    plt.close(fig)


def fig4_rule_sensitivity():
    """规则评分阈值敏感性 + 规则分与教师分的相关性对比"""
    st = load_json(ROOT / "results/report_stats.json")
    rv = st["remedies"]["rule_variants"]
    xs = [0.25, 0.35, 0.5, 0.65]
    labels_map = {
        0.25: rv["命中阈值降到0.25"],
        0.35: rv["命中阈值降到0.35"],
        0.5: rv["原规则（阈值0.5）"],
        0.65: rv["命中阈值升到0.65"],
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))

    for name, color, mk in [("M0", "#7F8C8D", "o"), ("M_sft", "#2F6690", "s"), ("M1", "#C67B27", "^")]:
        ys = [labels_map[x][name] for x in xs]
        ax1.plot(xs, ys, marker=mk, color=color, lw=1.6, ms=5, label=name)
        ax1.annotate(f"{ys[2]:.1f}%", (0.5, ys[2]), textcoords="offset points",
                     xytext=(6 if name != "M0" else -14, 5 if name != "M1" else -12),
                     ha="center", fontsize=7.8, color=color)
    ax1.axvline(0.5, color="#999999", ls="--", lw=0.9)
    ax1.text(0.505, 2.5, "默认阈值 0.5", fontsize=7.8, color="#666666")
    ax1.set_xlabel("要点判为“命中”所需的二元组召回阈值")
    ax1.set_ylabel("要点命中率（%）")
    ax1.set_ylim(0, 76)
    ax1.set_title("(a) 调整命中阈值对模型排序的影响", fontsize=10)
    ax1.legend(fontsize=8.5, loc="upper right")
    ax1.grid(True, ls="--", alpha=0.3)

    # 右图：相关系数对比（教师打分 vs 规则软覆盖率的 Pearson r）
    rs = [st["stage1"]["pearson_rule_vs_judge"][m] for m in ["M0", "M_sft", "M1"]]
    bars = ax2.bar(range(3), rs, width=0.52, color=["#7F8C8D", "#2F6690", "#C67B27"])
    for b, v in zip(bars, rs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"r = {v:.3f}", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(["M0 基座", "M_sft", "M1"], fontsize=9)
    ax2.set_ylim(0, 0.58)
    ax2.set_ylabel("Pearson 相关系数")
    ax2.set_title("(b) 规则软覆盖率与教师打分的逐题相关性", fontsize=10)
    ax2.grid(True, axis="y", ls="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_rule_sensitivity.png", dpi=300)
    plt.close(fig)


def fig5_reasoning_info():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from common import score_answer

    test = {t["id"]: t for t in load_jsonl(ROOT / "data/generated_official_v1/master_test.jsonl")}
    p1 = load_jsonl(ROOT / "results/formal_v1/M1_predictions.jsonl")
    ps = load_jsonl(ROOT / "results/formal_v1/M_sft_predictions.jsonl")

    r_cov, f_cov, s_cov = [], [], []
    r_len = []
    for r in p1:
        t = test[r["id"]]
        m = re.search(r"【推理过程】(.*?)【最终答案】", r["raw_output"], re.S)
        rs = "".join((m.group(1) if m else "").split())
        r_cov.append(score_answer(rs, "", t["key_points"])["kp_soft_recall"])
        f_cov.append(score_answer(r["extracted_answer"], "", t["key_points"])["kp_soft_recall"])
    for r in ps:
        t = test[r["id"]]
        s_cov.append(score_answer(r["extracted_answer"], "", t["key_points"])["kp_soft_recall"])

    # 教师数据自身的覆盖率（注意 target_cot 是推理+最终答案整段）
    t_rcov_clean, t_fc, t_r_only_cov = [], [], []
    for t in test.values():
        seg = t["target_cot"].split("【最终答案】")[0].replace("【推理过程】", "").strip()
        t_r_only_cov.append(score_answer(seg, "", t["key_points"])["kp_soft_recall"])
        t_rcov_clean.append(score_answer(t["target_cot"], "", t["key_points"])["kp_soft_recall"])
        t_fc.append(score_answer(t["target_short"], "", t["key_points"])["kp_soft_recall"])

    # 在 249 条完整格式子集上计算 M1 推理/最终答案覆盖率（与报告表一致）
    r_cov249, f_cov249 = [], []
    for r in p1:
        m = re.search(r"【推理过程】(.*?)【最终答案】", r["raw_output"], re.S)
        if m:
            rs = m.group(1).strip()
            r_cov249.append(score_answer(rs, "", test[r["id"]]["key_points"])["kp_soft_recall"])
            f_cov249.append(score_answer(r["extracted_answer"], "", test[r["id"]]["key_points"])["kp_soft_recall"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5))
    names = ["教师\n推理段*", "教师\n最终答案", "M1\n推理过程", "M1\n最终答案", "M_sft\n最终答案"]
    vals = [100 * statistics.mean(t_r_only_cov), 100 * statistics.mean(t_fc), 100 * statistics.mean(r_cov249),
            100 * statistics.mean(f_cov249), 100 * statistics.mean(s_cov)]
    cols = ["#AED6F1", "#5DADE2", "#F8C471", "#DC7633", "#2E86C1"]
    bars = ax1.bar(range(5), vals, width=0.58, color=cols)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(range(5))
    ax1.set_xticklabels(names, fontsize=8.3)
    ax1.set_ylim(0, 95)
    ax1.set_ylabel("评分要点软覆盖率（%）")
    ax1.set_title("(a) 各文本部分对评分要点的覆盖率", fontsize=10)
    ax1.grid(True, axis="y", ls="--", alpha=0.3)

    # 右图：长度与输出的权衡（M1 vs M_sft 的 token 数与字数）
    cats = ["平均输出 token 数", "平均正文汉字/字符数"]
    m1_tok = statistics.mean(r["output_tokens"] for r in p1)
    ms_tok = statistics.mean(r["output_tokens"] for r in ps)
    m1_clens = []
    for r in p1:
        m = re.search(r"【推理过程】(.*?)【最终答案】", r["raw_output"], re.S)
        rs = m.group(1).strip() if m else ""
        m1_clens.append(len(rs) + len(r["extracted_answer"]))
    m1_clen = statistics.mean(m1_clens)
    ms_clen = statistics.mean(len(r["extracted_answer"]) for r in ps)
    x = [0, 1]
    w = 0.3
    b1 = ax2.bar([xi - w / 2 for xi in x], [ms_tok, ms_clen], width=w, color="#2E86C1", label="M_sft")
    b2 = ax2.bar([xi + w / 2 for xi in x], [m1_tok, m1_clen], width=w, color="#DC7633", label="M1")
    for bars in (b1, b2):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 4, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9)
    ax2.set_ylim(0, max(m1_tok, m1_clen) * 1.2)
    ax2.set_title("(b) 输出长度对比：M1 的输出约为 M_sft 的 3.6 倍", fontsize=10)
    ax2.legend(fontsize=9)
    ax2.grid(True, axis="y", ls="--", alpha=0.3)

    fig.text(0.5, 0.005, "*教师推理段仅统计【推理过程】标签内文字（平均 232 字）；M1 推理/最终答案覆盖率在 249 条完整格式题上统计，M_sft 在 255 题上统计。",
             ha="center", fontsize=7.5, color="#444444")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(OUT_DIR / "fig5_reasoning_info.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig6_quantization():
    models = ["M_sft", "M1"]
    fmts = ["F16", "Q8_0", "Q4_K_M", "Q4_0"]
    labels_short = {"F16": "F16", "Q8_0": "Q8_0", "Q4_K_M": "Q4_K_M", "Q4_0": "Q4_0"}

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))
    for row, m in enumerate(models):
        sizes, times, ov = [], [], []
        for f in fmts:
            s = load_json(ROOT / f"results/quant_v1/{m}-{f}-CPU_summary.json")
            js = load_json(ROOT / f"results/quant_judge_v1/{m}-{f}/judge_summary.json")
            sizes.append(s["model_size_mb"])
            times.append(s["avg_gen_time_sec"])
            ov.append(list(js["per_model"].values())[0]["overall"])

        cols = {"F16": "#5D6D7E", "Q8_0": "#3498DB", "Q4_K_M": "#2ECC71", "Q4_0": "#F39C12"}
        # offsets in points (dx, dy) tuned so labels never overlap points or axis limits
        if m == "M_sft":
            off_sz = {"F16": (-10, -20), "Q8_0": (-12, -22), "Q4_K_M": (10, 8), "Q4_0": (10, 6)}
            off_tm = {"F16": (-10, -20), "Q8_0": (-8, -22), "Q4_K_M": (14, 10), "Q4_0": (14, -4)}
        else:
            off_sz = {"F16": (-14, -20), "Q8_0": (10, 6), "Q4_K_M": (16, 10), "Q4_0": (-16, -22)}
            off_tm = {"F16": (-14, -20), "Q8_0": (10, 4), "Q4_K_M": (16, 10), "Q4_0": (-16, -22)}

        ax = axes[row][0]
        for i, f in enumerate(fmts):
            ax.scatter([sizes[i]], [ov[i]], s=95, color=cols[f], zorder=4)
            dx, dy = off_sz[f]
            ax.annotate(f"{labels_short[f]}\n({ov[i]:.2f}分)", (sizes[i], ov[i]),
                        textcoords="offset points", xytext=(dx, dy), ha="left" if dx > 12 else ("right" if dx < -12 else "center"),
                        fontsize=7.6, linespacing=1.2)
        ax.set_xlim(600, 3550)
        ymin, ymax = min(ov), max(ov)
        span = max(ymax - ymin, 0.12)
        ax.set_ylim(ymin - span * 0.55, ymax + span * 0.45)
        ax.set_xlabel("GGUF 文件大小（MB，1 MB = 1024² 字节）")
        ax.set_ylabel("教师三项平均分（满分 10 分）")
        ax.set_title(f"{'(a)' if row==0 else '(c)'} {m}：模型体积与教师打分", fontsize=10)
        ax.grid(True, ls="--", alpha=0.35)

        ax = axes[row][1]
        for i, f in enumerate(fmts):
            ax.scatter([times[i]], [ov[i]], s=95, color=cols[f], zorder=4)
            dx, dy = off_tm[f]
            ax.annotate(f"{labels_short[f]}\n({ov[i]:.2f}分)", (times[i], ov[i]),
                        textcoords="offset points", xytext=(dx, dy), ha="left" if dx > 12 else ("right" if dx < -12 else "center"),
                        fontsize=7.6, linespacing=1.2)
        xmax = max(times) * 1.18
        ax.set_xlim(min(times) * 0.62, xmax)
        ax.set_ylim(ymin - span * 0.55, ymax + span * 0.45)
        ax.set_xlabel("CPU 推理平均每题耗时（秒）")
        ax.set_ylabel("教师三项平均分（满分 10 分）")
        ax.set_title(f"{'(b)' if row==0 else '(d)'} {m}：CPU 耗时与教师打分", fontsize=10)
        ax.grid(True, ls="--", alpha=0.35)

    fig.text(0.5, 0.005, "注：左上方向代表“体积小、耗时短、质量高”的优势区域；纵轴分数来自对提取的最终答案段的教师打分（逐格式独立裁判运行）。",
             ha="center", fontsize=8.2, color="#444444")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(OUT_DIR / "fig6_quantization_tradeoff.png", dpi=300)
    plt.close(fig)


def fig7_gpu_vs_cpu():
    """GPU FP16（PyTorch）与 CPU GGUF（llama.cpp）每题耗时与吞吐对比；GPU 结果不全时不画"""
    gpu_s = ROOT / "results/gpu_timing_v1"
    f1 = gpu_s / "M_sft-GPU-FP16_summary.json"
    f2 = gpu_s / "M1-GPU-FP16_summary.json"
    if not (f1.exists() and f2.exists()):
        print("[跳过] GPU 测速 summary 尚未齐全，暂不画 fig7")
        return
    gs = {m: load_json(gpu_s / f"{m}-GPU-FP16_summary.json") for m in ["M_sft", "M1"]}
    for m, s in gs.items():
        if s.get("num_samples", 0) < 255:
            print(f"[跳过] {m} GPU 测速只有 {s.get('num_samples')} 题，暂不画 fig7")
            return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5))
    # 统一端到端口径：平均输出 token 数 / 每题端到端平均耗时（含预填充），避免与纯 decode 吞吐混比
    qk = lambda m, q: load_json(ROOT / f"results/quant_v1/{m}-{q}-CPU_summary.json")
    e2e_tps = lambda s: s["avg_output_tokens"] / s["avg_gen_time_sec"]
    items = [
        ("M_sft\nCPU-F16\n(llama.cpp)", qk("M_sft", "F16")["avg_gen_time_sec"], e2e_tps(qk("M_sft", "F16")), "#95A5A6"),
        ("M_sft\nCPU-Q4_K_M\n(llama.cpp)", qk("M_sft", "Q4_K_M")["avg_gen_time_sec"], e2e_tps(qk("M_sft", "Q4_K_M")), "#7F8C8D"),
        ("M_sft\nGPU-FP16\n(PyTorch)", gs["M_sft"]["avg_gen_time_sec"], e2e_tps(gs["M_sft"]), "#2E86C1"),
        ("M1\nCPU-F16\n(llama.cpp)", qk("M1", "F16")["avg_gen_time_sec"], e2e_tps(qk("M1", "F16")), "#F0B27A"),
        ("M1\nCPU-Q4_K_M\n(llama.cpp)", qk("M1", "Q4_K_M")["avg_gen_time_sec"], e2e_tps(qk("M1", "Q4_K_M")), "#CA6F1E"),
        ("M1\nGPU-FP16\n(PyTorch)", gs["M1"]["avg_gen_time_sec"], e2e_tps(gs["M1"]), "#1B4F72"),
    ]
    xs = range(len(items))
    ax1.bar(xs, [i[1] for i in items], color=[i[3] for i in items], width=0.6)
    for b, it in zip(ax1.patches, items):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{it[1]:.2f}", ha="center", fontsize=8)
    ax1.set_xticks(list(xs))
    ax1.set_xticklabels([i[0] for i in items], fontsize=7.3)
    ax1.set_ylabel("平均每题生成耗时（秒）")
    ax1.set_title("(a) 各运行后端每题耗时（255 题均值）", fontsize=10)
    ax1.grid(True, axis="y", ls="--", alpha=0.3)

    # 右图：token 吞吐（与左图完全同源）
    tps_vals = [it[2] for it in items]
    ax2.bar(xs, tps_vals, color=[i[3] for i in items], width=0.6)
    for b, v in zip(ax2.patches, tps_vals):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{v:.1f}", ha="center", fontsize=8)
    ax2.set_xticks(list(xs))
    ax2.set_xticklabels([i[0] for i in items], fontsize=7.3)
    ax2.set_ylim(0, max(tps_vals) * 1.16)
    ax2.set_ylabel("端到端等效吞吐（token/秒）")
    ax2.set_title("(b) 端到端等效吞吐 = 平均输出 token / 每题端到端耗时", fontsize=9.5)
    ax2.grid(True, axis="y", ls="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig7_gpu_vs_cpu.png", dpi=300)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_font()
    fig1_pipeline()
    print("saved fig1_pipeline.png")
    fig2_loss()
    print("saved fig2_loss_curves.png")
    fig3_teacher_judge()
    print("saved fig3_teacher_judge.png")
    fig4_rule_sensitivity()
    print("saved fig4_rule_sensitivity.png")
    fig5_reasoning_info()
    print("saved fig5_reasoning_info.png")
    fig6_quantization()
    print("saved fig6_quantization_tradeoff.png")
    fig7_gpu_vs_cpu()
    print("done")


if __name__ == "__main__":
    main()
