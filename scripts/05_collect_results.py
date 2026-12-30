"""05_collect_results.py —— 把多个模型的评测 summary 自动汇总成 CSV 和 Markdown 表格

运行示例：
  python scripts/05_collect_results.py --order M0_zero M_sft M1
"""
import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--order", nargs="*", default=[], help="指定表格中模型出现的顺序（不传则按文件名排序）")
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    summaries = {}
    for p in rdir.glob("*_summary.json"):
        s = json.loads(p.read_text(encoding="utf-8"))
        summaries[s["name"]] = s

    if not summaries:
        raise SystemExit(f"在 {rdir} 没有找到 *_summary.json，请先运行 03_eval_sft.py")

    if args.order:
        names = [n for n in args.order if n in summaries] + [n for n in sorted(summaries) if n not in args.order]
    else:
        names = sorted(summaries.keys())

    headers = ["模型名称", "样本数", "要点命中率(%)", "要点软覆盖率(%)", "数值召回率(%)", "Bigram-F1", "平均输出Token", "平均耗时(s/题)", "标签出现率(%)"]
    rows = []
    for n in names:
        s = summaries[n]
        rows.append([
            s["name"],
            s["num_samples"],
            s["kp_hit_rate_pct"],
            s.get("kp_soft_recall_pct", "-"),
            s["num_recall_pct"] if s["num_recall_pct"] is not None else "-",
            s["bigram_f1"],
            s["avg_output_tokens"],
            s["avg_gen_time_sec"],
            s["has_final_tag_rate_pct"],
        ])

    csv_path = rdir / "summary_table.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)

    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        md_lines.append("| " + " | ".join(str(x) for x in row) + " |")
    md_path = rdir / "summary_table.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n".join(md_lines))
    print(f"\n已保存: {csv_path.resolve()} 与 {md_path.resolve()}")


if __name__ == "__main__":
    main()
