#!/usr/bin/env python3
"""judge_with_teacher.py —— 用教师模型作为“考官”，依据参考资料给各模型的回答打分

为什么要做这项评测：
  规则判分（要点命中率、二元组重合度）衡量的是“回答与教师原答案有多像”，而评分要点是教师根据自己那份答案总结的，
  两者天然配套。任何措辞不同的回答，即使内容正确，得分也会偏低。本脚本改用教师模型直接评判：
  考官只看题目、参考资料和学生回答，按正确性 / 完整性 / 可执行性三项打分，不看标准答案和评分要点。

为了减少考官偏差，做了三项处理：
  1. 打乱顺序：同一道题的多个模型回答以随机顺序送入，避免固定顺序带来的位置偏差；
  2. 匿名：提示词中不出现模型名称；
  3. 贪心解码（temperature=0），同一输入重复打分结果稳定。

用法（在 edge-posttrain 目录下）：
    python tools/judge_with_teacher.py \
        --pred_files M0=results/formal_v1/M0_zero_predictions.jsonl \
                     M_sft=results/formal_v1/M_sft_predictions.jsonl \
                     M1=results/formal_v1/M1_predictions.jsonl \
        --test_data data/generated_official_v1/master_test.jsonl \
        --api_csv ../API.csv --out_dir results/teacher_judge_v1 --workers 24

输出（--out_dir 下）：
  judge_scores.jsonl   逐题逐模型的分数与考官评语
  judge_summary.json   各模型平均分、逐题配对比较、与规则分数的相关性
"""
import argparse
import importlib
import json
import random
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

JUDGE_SYS = "你是一位严格的农业技术培训考官。请只依据给定的参考资料评判学生的回答，不要受其他信息影响。"


def judge_prompt(rec: dict, answer: str) -> str:
    return f"""【参考资料】（评判的唯一事实依据）
{rec["context"]}

【问题】
{rec["question"]}

【学生回答】
{answer}

请从三个方面给这个回答打分，每项 0～10 分（可以是一位小数）：
1. 正确性：回答中的事实、数值、条件是否与参考资料一致，有没有编造或错误。
2. 完整性：参考资料中与该问题相关的关键要点，回答覆盖了多少。
3. 可执行性：给出的措施是否具体到可以照着操作（用量、时期、方法、条件）。

【推理过程】用 2～4 句话说明扣分的原因，指出回答缺了什么或错了什么。
【评分】严格按这个格式输出一行：正确性=X；完整性=Y；可执行性=Z"""


def parse_scores(raw: str):
    m = re.search(
        r"【评分】[^\n]*?正确性\s*[=:：]\s*([0-9]+(?:\.[0-9]+)?)[^\n]*?"
        r"完整性\s*[=:：]\s*([0-9]+(?:\.[0-9]+)?)[^\n]*?可执行性\s*[=:：]\s*([0-9]+(?:\.[0-9]+)?)",
        raw,
    )
    if not m:
        m = re.search(
            r"正确性\s*[=:：]\s*([0-9]+(?:\.[0-9]+)?).*?完整性\s*[=:：]\s*([0-9]+(?:\.[0-9]+)?)"
            r".*?可执行性\s*[=:：]\s*([0-9]+(?:\.[0-9]+)?)",
            raw,
            re.S,
        )
    if not m:
        return None
    vals = [min(10.0, max(0.0, float(x))) for x in m.groups()]
    reason_m = re.search(r"【推理过程】\s*([\s\S]*?)(?=【评分】|$)", raw)
    return {"correct": vals[0], "complete": vals[1], "actionable": vals[2], "reason": (reason_m.group(1).strip() if reason_m else "")[:500]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_files", nargs="+", required=True, help="形如 名称=预测文件路径，可多个")
    ap.add_argument("--test_data", required=True)
    ap.add_argument("--api_csv", default="../API.csv")
    ap.add_argument("--model", default="")
    ap.add_argument("--out_dir", default="results/teacher_judge")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max_questions", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--answer_field", default="extracted_answer", help="用于评判的回答字段：extracted_answer（只评最终答案）或 raw_output（评整段输出）")
    args = ap.parse_args()

    gen = importlib.import_module("01_gen_teacher_data")
    cfg = gen.load_api_csv(str(ROOT / args.api_csv))
    model = args.model or cfg["model"]

    test = [json.loads(l) for l in open(ROOT / args.test_data, encoding="utf-8") if l.strip()]
    preds = {}
    for item in args.pred_files:
        name, path = item.split("=", 1)
        preds[name] = [json.loads(l) for l in open(ROOT / path, encoding="utf-8") if l.strip()]
    for name, rows in preds.items():
        if [r["id"] for r in rows] != [r["id"] for r in test]:
            raise SystemExit(f"{name} 的预测文件与测试集题目顺序或数量不一致")

    if args.max_questions > 0:
        test = test[: args.max_questions]

    api = gen.APICaller(cfg["base_url"], model, "SOPHNET_API_KEY", api_keys=cfg["keys"], max_tokens=8192, no_thinking=False)
    print(f"[考官] model={model} | 题目 {len(test)} 道 | 待评判模型 {list(preds)} | 评判字段 {args.answer_field} | 并发 {args.workers}", flush=True)

    # 任务粒度：一道题的全部模型回答放在一个任务里，并以随机顺序评判（减少位置偏差）
    rng = random.Random(args.seed)
    jobs = []
    for i, rec in enumerate(test):
        order = list(preds.keys())
        rng.shuffle(order)
        jobs.append((i, rec, order))

    results = {}

    def run_job(job):
        i, rec, order = job
        out = {}
        for name in order:
            ans = preds[name][i].get(args.answer_field, "") or ""
            if not ans.strip():
                out[name] = None
                continue
            got = None
            for _ in range(3):
                try:
                    raw = api.chat(JUDGE_SYS, judge_prompt(rec, ans), temperature=0.0)
                except Exception as e:  # noqa: BLE001
                    last = e
                    time.sleep(2)
                    continue
                got = parse_scores(raw)
                if got:
                    break
            out[name] = got
        return i, out

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, out in ex.map(run_job, jobs):
            results[i] = out
            if (len(results) % 25 == 0) or len(results) == len(jobs):
                print(f"  评判进度: {len(results)}/{len(jobs)}", flush=True)

    # 落盘逐题分数
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "judge_scores.jsonl", "w", encoding="utf-8") as f:
        for i, rec in enumerate(test):
            for name in preds:
                s = results.get(i, {}).get(name)
                f.write(json.dumps({
                    "id": rec.get("id", rec.get("qid")), "model": name,
                    "correct": s["correct"] if s else None, "complete": s["complete"] if s else None,
                    "actionable": s["actionable"] if s else None, "overall": (round((s["correct"] + s["complete"] + s["actionable"]) / 3, 3) if s else None),
                    "reason": s["reason"] if s else "",
                }, ensure_ascii=False) + "\n")

    # 汇总
    def mean(xs):
        return statistics.mean(xs) if xs else float("nan")

    summary = {"judge_model": model, "num_questions": len(test), "answer_field": args.answer_field,
               "worker_keys_alive": sum(api._alive), "api_calls": api.calls, "api_total_tokens": api.total_tokens,
               "elapsed_sec": round(time.time() - t0, 1), "per_model": {}, "paired": {}, "rule_agreement": {}}
    scores = {n: [results[i][n] for i in range(len(test)) if results.get(i, {}).get(n)] for n in preds}
    for n, ss in scores.items():
        summary["per_model"][n] = {
            "n_scored": len(ss),
            "correct": round(mean([s["correct"] for s in ss]), 3),
            "complete": round(mean([s["complete"] for s in ss]), 3),
            "actionable": round(mean([s["actionable"] for s in ss]), 3),
            "overall": round(mean([(s["correct"] + s["complete"] + s["actionable"]) / 3 for s in ss]), 3),
            "overall_stdev": round(statistics.pstdev([(s["correct"] + s["complete"] + s["actionable"]) / 3 for s in ss]), 3) if len(ss) > 1 else 0.0,
        }
    names = list(preds.keys())
    for a in names:
        for b in names:
            if a >= b:
                continue
            pairs = [(results[i][a], results[i][b]) for i in range(len(test)) if results.get(i, {}).get(a) and results.get(i, {}).get(b)]
            if not pairs:
                continue
            d = [(x["correct"] + x["complete"] + x["actionable"]) / 3 - (y["correct"] + y["complete"] + y["actionable"]) / 3 for x, y in pairs]
            mean_d = mean(d)
            # 配对差的 95% 置信区间（正态近似）
            se = statistics.pstdev(d) / (len(d) ** 0.5) if len(d) > 1 else float("nan")
            summary["paired"][f"{a}_vs_{b}"] = {
                "n_pairs": len(pairs),
                "mean_diff": round(mean_d, 3),
                "ci95": [round(mean_d - 1.96 * se, 3), round(mean_d + 1.96 * se, 3)],
                f"{a}_higher": sum(1 for v in d if v > 0.05),
                f"{b}_higher": sum(1 for v in d if v < -0.05),
                "about_equal": sum(1 for v in d if abs(v) <= 0.05),
            }
    # 与规则分数的相关性（同一模型内，逐题）
    def pearson(xs, ys):
        if len(xs) < 2:
            return float("nan")
        mx, my = mean(xs), mean(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        dx = sum((x - mx) ** 2 for x in xs) ** 0.5
        dy = sum((y - my) ** 2 for y in ys) ** 0.5
        return num / (dx * dy) if dx and dy else float("nan")

    for n in names:
        xs, ys = [], []
        for i, rec in enumerate(test):
            s = results.get(i, {}).get(n)
            if s:
                xs.append((s["correct"] + s["complete"] + s["actionable"]) / 3)
                ys.append(preds[n][i].get("kp_soft_recall", 0.0))
        summary["rule_agreement"][n] = {"pearson_teacher_overall_vs_rule_soft": round(pearson(xs, ys), 3), "n": len(xs)}

    with open(out_dir / "judge_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== 教师评判汇总 ===")
    print(f"{'模型':<10s}{'正确性':>8s}{'完整性':>8s}{'可执行性':>9s}{'三项平均':>9s}{'标准差':>8s}")
    for n in names:
        s = summary["per_model"][n]
        print(f"{n:<10s}{s['correct']:>8.2f}{s['complete']:>8.2f}{s['actionable']:>9.2f}{s['overall']:>9.2f}{s['overall_stdev']:>8.2f}")
    print("\n逐题配对比较（三项平均分之差，95% 置信区间）：")
    for k, v in summary["paired"].items():
        a, b = k.split("_vs_")
        print(f"  {a} 减 {b}: {v['mean_diff']:+.2f}  CI95 [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]  | {a} 更高 {v[a + '_higher']} 题, {b} 更高 {v[b + '_higher']} 题, 基本相同 {v['about_equal']} 题")
    print("\n教师总分与规则“要点软覆盖率”的逐题相关系数：")
    for n in names:
        r = summary["rule_agreement"][n]
        print(f"  {n}: r = {r['pearson_teacher_overall_vs_rule_soft']}")
    print(f"\nAPI 调用 {api.calls} 次，消耗 {api.total_tokens} tokens，用时 {summary['elapsed_sec']} 秒；key 可用状态 {api._alive}")


if __name__ == "__main__":
    main()
