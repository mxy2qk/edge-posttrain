#!/usr/bin/env python3
"""evaluate_agreement.py —— 规则判分器 vs 人工盲评的一致性检验与抽样生成

用途（论文“4.x 评价指标与判分可靠性验证”小节的直接数据来源）：
  纯字符串重合类规则判分器可能低估措辞不同但意思正确的答案。为证明自动评测指标可靠，需进行人工盲评复核。

两步使用法（在 edge-posttrain 目录下）：
  第 1 步：从各模型的真实评测预测文件中分层随机抽取样本，生成空白盲评表（隐藏模型名与自动得分）：
      python tools/evaluate_agreement.py --prepare --pred_files \
          M0=results/formal_v1/M0_zero_predictions.jsonl \
          M_sft=results/formal_v1/M_sft_predictions.jsonl \
          M1=results/formal_v1/M1_predictions.jsonl \
          --n_per_model 40 --out data/human_review/annotations.csv

  第 2 步：你本人（或请一位同学交叉标注）打开 annotations.csv，只根据“题目、参考答案、评分要点、模型最终答案”
          在 `human_score_0_2` 列填整数分：2=要点基本齐全且核心结论正确；1=核心方向对但有明显遗漏或无伤大雅的小错；
          0=核心结论错误/关键要点缺失/答非所问。保存 CSV 后运行：
      python tools/evaluate_agreement.py --score --file data/human_review/annotations.csv \
          --out data/human_review/agreement_report.json

  脚本会自动把规则软覆盖率 kp_soft_recall 按阈值映射到 0/1/2（或计算 Pearson/Spearman 相关系数），
  并输出 Cohen's Kappa、相关系数、规则均分与人工均分差值，供直接写入论文表格。
"""
import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path


def load_predictions(path: str) -> list[dict]:
    rows = []
    for l in Path(path).read_text(encoding="utf-8").splitlines():
        if l.strip():
            rows.append(json.loads(l))
    return rows


def cmd_prepare(args):
    rng = random.Random(args.seed)
    records = []
    for label, fp in parse_pairs(args.pred_files):
        rows = load_predictions(fp)
        rng.shuffle(rows)
        pick = rows[: args.n_per_model]
        for r in pick:
            records.append({
                "blind_id": "",
                "model_group": label,  # 先暂存，打乱后另存 key 文件，盲评时不给标注人看
                "question": r.get("question", ""),
                "gold_answer": r.get("gold_answer", ""),
                "key_points": "；".join(r.get("key_points") or []),
                "model_answer": r.get("extracted_answer") or r.get("raw_output", ""),
                "rule_kp_hit": r.get("kp_hit_rate", ""),
                "rule_soft_recall": r.get("kp_soft_recall", ""),
                "human_score_0_2": "",
                "human_note": "",
            })
    rng.shuffle(records)

    # --out 给的是 CSV 文件路径：只创建它的父目录，不要把文件路径本身当成目录去创建
    out_csv = Path(args.out)
    if out_csv.suffix.lower() != ".csv":
        out_csv = out_csv / "annotations.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    key_json = out_csv.with_name(out_csv.stem + "_blind_key.json")

    key_map = []
    cols = ["blind_id", "question", "gold_answer", "key_points", "model_answer", "human_score_0_2", "human_note"]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for idx, rec in enumerate(records, 1):
            bid = f"B{idx:03d}"
            key_map.append({
                "blind_id": bid,
                "model_group": rec["model_group"],
                "rule_kp_hit": rec["rule_kp_hit"],
                "rule_soft_recall": rec["rule_soft_recall"],
            })
            row = {k: rec.get(k, "") for k in cols}
            row["blind_id"] = bid
            w.writerow(row)
    key_json.write_text(json.dumps(key_map, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已生成盲评表: {out_csv}（共 {len(records)} 条）")
    print(f"盲评对应答案（打分前请勿偷看，打完后程序自动读取）: {key_json}")
    print("请在 human_score_0_2 列填入 0 / 1 / 2 后保存为原文件名（或另存为 UTF-8 CSV 用 --score 指定）。")


def parse_pairs(items: list[str]) -> list[tuple[str, str]]:
    out = []
    for it in items:
        k, v = it.split("=", 1)
        out.append((k.strip(), v.strip()))
    return out


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def cohens_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1.0 else 1.0


def rule_to_012(soft_recall: float) -> int:
    # 经验分箱（仅作对照参考；真正用于报告的是连续相关系数与阈值敏感性）
    if soft_recall >= 0.55:
        return 2
    if soft_recall >= 0.25:
        return 1
    return 0


def cmd_score(args):
    path = Path(args.file)
    key_path = path.with_name(path.stem + "_blind_key.json")
    if not key_path.exists():
        # 尝试在 annotations 同名位置找
        alt = Path(args.file).parent / (Path(args.file).stem + "_blind_key.json")
        key_path = alt
    if not key_path.exists():
        raise SystemExit(f"未找到盲评对应键文件: {key_path}")
    key_list = json.loads(key_path.read_text(encoding="utf-8"))
    key_map = {k["blind_id"]: k for k in key_list}

    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            s = str(r.get("human_score_0_2", "")).strip()
            if s == "":
                continue
            try:
                hs = int(float(s))
            except ValueError:
                continue
            if hs not in (0, 1, 2):
                continue
            km = key_map.get(r["blind_id"])
            if not km:
                continue
            rows.append({
                "blind_id": r["blind_id"],
                "model_group": km["model_group"],
                "human_score": hs,
                "rule_soft_recall": float(km["rule_soft_recall"]) if km["rule_soft_recall"] != "" else 0.0,
                "rule_hit": float(km["rule_kp_hit"]) if km["rule_kp_hit"] != "" else 0.0,
            })

    if not rows:
        raise SystemExit("CSV 中未读到已填写的有效 human_score_0_2（应为 0/1/2）。")

    hs = [r["human_score"] for r in rows]
    sr = [r["rule_soft_recall"] for r in rows]
    hk = [r["rule_hit"] for r in rows]
    pred_012 = [rule_to_012(s) for s in sr]

    per_model = {}
    groups = sorted(set(r["model_group"] for r in rows))
    for g in groups:
        sub = [r for r in rows if r["model_group"] == g]
        per_model[g] = {
            "n": len(sub),
            "human_mean_0_2": round(sum(r["human_score"] for r in sub) / len(sub), 3),
            "rule_soft_mean_0_100": round(100 * sum(r["rule_soft_recall"] for r in sub) / len(sub), 2),
            "pearson_r_soft_vs_human": round(pearson([r["rule_soft_recall"] for r in sub], [r["human_score"] for r in sub]), 3),
        }

    report = {
        "total_annotated": len(rows),
        "human_mean": round(sum(hs) / len(hs), 3),
        "rule_pred_012_mean": round(sum(pred_012) / len(pred_012), 3),
        "pearson_r_kp_soft_vs_human": round(pearson(sr, hs), 4),
        "pearson_r_kp_hit_vs_human": round(pearson(hk, hs), 4),
        "cohens_kappa_binned": round(cohens_kappa(hs, pred_012), 4),
        "exact_agreement_rate": round(sum(1 for a, b in zip(hs, pred_012) if a == b) / len(hs), 4),
        "per_model": per_model,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"已保存一致性报告: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--pred_files", nargs="*", default=[])
    ap.add_argument("--n_per_model", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/human_review/annotations.csv")
    ap.add_argument("--file", default="")
    args = ap.parse_args()

    if args.prepare:
        cmd_prepare(args)
    elif args.score:
        cmd_score(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
