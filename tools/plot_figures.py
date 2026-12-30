#!/usr/bin/env python3
"""plot_figures.py —— 从真实训练/评测产物绘制报告插图（300 DPI PNG，不生成任何虚构数据）

输入（全部由 scripts/02、03 真实运行产出）：
  - outputs/<run>/train_summary.json （包含 log_history 中 train loss 与 eval_loss）
  - results/<name>_summary.json     （各模型的评测指标汇总）

运行示例（在 edge-posttrain 目录下）：
    python tools/plot_figures.py \
        --train_runs short_sft=outputs/lora_short_sft cot_sft=outputs/lora_cot_sft \
        --results_dir results/formal_v1 \
        --order M0_zero M0_fewshot M_sft M1 \
        --out_dir figures
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def setup_cjk_font():
    """优先使用 Windows 中文字体（宋体/SimSun、微软雅黑/Microsoft YaHei），避免中文标签显示方框。"""
    candidates = ["SimSun", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = None
    for c in candidates:
        if c in available:
            chosen = c
            break
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "Times New Roman", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10


def parse_kv_list(items: list[str]) -> list[tuple[str, str]]:
    out = []
    for it in items:
        if "=" not in it:
            raise ValueError(f"参数需形如 标签=路径：{it}")
        k, v = it.split("=", 1)
        out.append((k.strip(), v.strip()))
    return out


def short_group_tag(text: str) -> str:
    """把组名规范成清晰短标签。"""
    mp = {
        "M0_zero": "M0 (Zero-shot)",
        "M0_fewshot": "M0 (Few-shot)",
        "M_sft": "Short-Answer SFT ($M_{sft}$)",
        "M1": "CoT Distill SFT ($M_1$)",
        "M2": "Self-RL ($M_2$)",
        "M2_rft": "RFT ($M_{2}$)",
        "M2_dpo": "DPO ($M_{2}$)",
    }
    return mp.get(text, text)


def plot_loss_curves(pairs: list[tuple[str, str]], out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), dpi=300)
    drew = False
    for label, d in pairs:
        p = Path(d) / "train_summary.json"
        if not p.exists():
            print(f"[跳过] 未找到 {p}")
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        hist = s.get("log_history", [])
        train_steps = [h["epoch"] for h in hist if "loss" in h and "epoch" in h]
        train_loss = [h["loss"] for h in hist if "loss" in h and "epoch" in h]
        eval_epochs = [h["epoch"] for h in hist if "eval_loss" in h and "epoch" in h]
        eval_loss = [h["eval_loss"] for h in hist if "eval_loss" in h and "epoch" in h]
        axes[0].plot(train_steps, train_loss, linewidth=1.6, marker="o", markersize=2.5, label=label)
        if eval_epochs:
            axes[1].plot(eval_epochs, eval_loss, linewidth=1.6, marker="s", markersize=3.5, label=label)
        drew = True

    if not drew:
        plt.close(fig)
        return
    axes[0].set_title("(a) Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)
    axes[1].set_title("(b) Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Loss")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    if axes[1].lines:
        axes[1].legend(fontsize=8)
    fig.tight_layout()
    out = out_dir / "fig_train_loss_curves.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"已生成: {out}")


def plot_progression_bars(names: list[str], rdir: Path, out_dir: Path):
    metrics = [
        ("kp_hit_rate_pct", "Key-point Hit Rate (%)"),
        ("kp_soft_recall_pct", "Key-point Soft Coverage (%)"),
        ("num_recall_pct", "Numeric Recall (%)"),
    ]
    summaries = []
    labels = []
    for n in names:
        p = rdir / f"{n}_summary.json"
        if not p.exists():
            continue
        summaries.append(json.loads(p.read_text(encoding="utf-8")))
        labels.append(short_group_tag(n))
    if not summaries:
        print("[跳过] 没有可用 summary 画主对比柱状图")
        return

    x = range(len(summaries))
    fig, axes = plt.subplots(1, len(metrics), figsize=(10.5, 3.4), dpi=300, sharey=False)
    for ax, (key, title) in zip(axes, metrics):
        vals = [s.get(key) for s in summaries]
        # 对 None（如数值召回率可能无数值题）用 0 占位并注记
        plot_vals = [v if v is not None else 0.0 for v in vals]
        bars = ax.bar(list(x), plot_vals, width=0.6, color=["#8da0cb", "#66c2a5", "#fc8d62", "#e78ac3", "#a6d854"][: len(summaries)])
        for i, (b, v) in enumerate(zip(bars, vals)):
            txt = f"{v:.1f}" if v is not None else "N/A"
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, txt, ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=7.5, rotation=15, ha="right")
        ax.set_title(title, fontsize=9.5)
        ax.set_ylim(0, max(plot_vals + [10]) * 1.22)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    out = out_dir / "fig_posttrain_comparison_bars.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"已生成: {out}")


def plot_latency_tradeoff(names: list[str], rdir: Path, out_dir: Path):
    pts = []
    for n in names:
        p = rdir / f"{n}_summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        pts.append((short_group_tag(n), s["avg_gen_time_sec"], s.get("kp_soft_recall_pct", s.get("kp_hit_rate_pct", 0)), s["avg_output_tokens"]))
    if len(pts) < 2:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=300)
    for label, t, acc, tok in pts:
        ax.scatter(t, acc, s=55, zorder=3)
        ax.annotate(f"{label}\n({tok:.0f} tok)", (t, acc), textcoords="offset points", xytext=(6, 5), fontsize=7.5)
    ax.set_xlabel("End-to-End Generation Time per Question (s)")
    ax.set_ylabel("Key-point Coverage (%)")
    ax.set_title("Accuracy vs. Latency Trade-off")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    out = out_dir / "fig_latency_accuracy_tradeoff.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"已生成: {out}")


def write_markdown_tables(names: list[str], rdir: Path, out_dir: Path):
    lines = [
        "| 模型 | 要点命中率(%) | 软覆盖率(%) | 数值召回率(%) | Bigram-F1 | 输出Token均值 | 单题耗时(s) | 标签出现率(%) | 截断率(%) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for n in names:
        p = rdir / f"{n}_summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        nr = f"{s['num_recall_pct']:.2f}" if s.get("num_recall_pct") is not None else "-"
        ks = f"{s.get('kp_soft_recall_pct', 0):.2f}"
        lines.append(
            f"| {n} | {s['kp_hit_rate_pct']:.2f} | {ks} | {nr} | {s['bigram_f1']:.4f} | "
            f"{s['avg_output_tokens']:.1f} | {s['avg_gen_time_sec']:.2f} | {s['has_final_tag_rate_pct']:.1f} | {s['truncated_rate_pct']:.1f} |"
        )
    out = out_dir / "paper_main_table_draft.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已生成可填入 Word 三线表的 Markdown 草稿: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_runs", nargs="*", default=[], help="形如 label=outputs/lora_cot_sft 列表")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--order", nargs="*", default=["M0_zero", "M0_fewshot", "M_sft", "M1"])
    ap.add_argument("--out_dir", default="figures")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_cjk_font()
    pairs = parse_kv_list(args.train_runs)
    plot_loss_curves(pairs, out_dir)
    plot_progression_bars(args.order, Path(args.results_dir), out_dir)
    plot_latency_tradeoff(args.order, Path(args.results_dir), out_dir)
    write_markdown_tables(args.order, Path(args.results_dir), out_dir)


if __name__ == "__main__":
    main()
