#!/usr/bin/env python3
"""compute_report_stats.py —— 从原始实验产物计算报告所需的全部派生统计量

原则：报告正文、表格、插图全部从这里输出的 results/report_stats.json 取数，避免手抄与口径不一致。
所有统计规则都在代码中显式写出，任何人可用同一脚本复算。

运行（在 edge-posttrain/ 下）：
    ./.venv/Scripts/python.exe -B tools/compute_report_stats.py
"""
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import _bigrams, clean_chars, extract_numbers, score_answer  # noqa: E402


def load_json(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def load_jsonl(p):
    with open(ROOT / p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def paired_ci(xs, ys):
    d = [x - y for x, y in zip(xs, ys)]
    n = len(d)
    md = statistics.mean(d)
    sd = statistics.stdev(d)
    se = sd / math.sqrt(n)
    # t 分布 0.975 临界值（df=n-1，n>=100 时接近 1.984~1.97），报告采用 t 分布更严格一些
    t_crit = 1.96 + 2.4 / n if n > 30 else 2.0  # 仅作后备；下面优先使用精确近似表插值
    # 精确查表常用 df=120~250 对应值 1.98 左右
    if n >= 120:
        t_crit = 1.980 if n < 200 else 1.972
    return {
        "n": n,
        "mean_diff": round(md, 4),
        "ci95_t": [round(md - t_crit * se, 4), round(md + t_crit * se, 4)],
        "ci95_normal": [round(md - 1.96 * se, 4), round(md + 1.96 * se, 4)],
        "sd_diff": round(sd, 4),
    }


CROP_RULES = [
    ("小麦", ["小麦"]),
    ("玉米", ["玉米"]),
    ("水稻", ["稻"]),
    ("大豆、油菜、花生、棉花", ["大豆", "油菜", "花生", "棉花", "向日葵"]),
    ("薯类、杂粮", ["薯", "杂粮", "谷子", "高粱", "荞麦", "燕麦", "大麦", "青稞"]),
    ("蔬菜", ["蔬菜", "菜", "番茄", "黄瓜", "辣椒", "茄子", "萝卜", "甘蓝", "葱", "蒜", "韭", "笋", "藕", "茭白"]),
    ("果树、茶叶、食用菌", ["果", "茶", "菌", "梨", "桃", "李", "杏", "枣", "葡萄", "柑橘", "苹果", "草莓", "核桃", "桑"]),
]
CROP_ORDER = [c for c, _ in CROP_RULES] + ["综合类（防灾、土肥、植保通用）"]


def classify_crop(title):
    for cat, kws in CROP_RULES:
        if any(k in title for k in kws):
            return cat
    return "综合类（防灾、土肥、植保通用）"


def classify_qtype(t):
    # 固定优先级：情境处理 > 原因机理 > 方案比较 > 标准判断 > 数值辨析 > 误区纠正 > 其他
    if "情境" in t:
        return "情境处理"
    if "原因" in t or "机理" in t:
        return "原因机理"
    if "方案" in t or "比较" in t:
        return "方案比较"
    if "标准" in t or "概念" in t or "判断" in t:
        return "标准判断"
    if "数值" in t:
        return "数值辨析"
    if "误区" in t:
        return "误区纠正"
    return "其他"


def kp_recall_one(text, kp):
    tb = _bigrams(text)
    kb = _bigrams(kp)
    tot = sum(kb.values())
    if tot == 0:
        return 1.0
    return sum(min(c, tb.get(b, 0)) for b, c in kb.items()) / tot


def calc_phrase_ref():
    import re
    test = load_jsonl("data/generated_official_v1/master_test.jsonl")
    p1 = load_jsonl("results/formal_v1/M1_predictions.jsonl")
    ps = load_jsonl("results/formal_v1/M_sft_predictions.jsonl")
    p0 = load_jsonl("results/formal_v1/M0_zero_predictions.jsonl")
    pat = re.compile(r"资料|材料|原文|文中")

    def pct(flags):
        return {"n": sum(flags), "total": len(flags), "pct": round(100.0 * sum(flags) / len(flags), 1)}

    t_r = [bool(pat.search(t["target_cot"].split("【最终答案】")[0])) for t in test]
    t_f = [bool(pat.search(t["target_short"])) for t in test]
    r_r, r_f = [], []
    for r in p1:
        m = re.search(r"【推理过程】(.*?)【最终答案】", r["raw_output"], re.S)
        r_r.append(bool(pat.search(m.group(1))) if m else False)
        r_f.append(bool(pat.search(r["extracted_answer"])))
    return {
        "teacher_reasoning": pct(t_r),
        "teacher_final": pct(t_f),
        "m1_reasoning": pct(r_r),
        "m1_final": pct(r_f),
        "msft_final": pct([bool(pat.search(r["extracted_answer"])) for r in ps]),
        "m0_final": pct([bool(pat.search(r["extracted_answer"])) for r in p0]),
    }


def pearson(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return num / (dx * dy) if dx and dy else 0.0


def main():
    out = {}

    # ---------- 1. 数据集 ----------
    meta = {m["file"]: m for m in load_json("data/raw_docs_official_meta.json")}
    col_cnt = Counter(m["column"] for m in meta.values())
    chunks = load_jsonl("data/processed_official/chunks.jsonl")
    cs_map = {c["chunk_id"]: c for c in chunks}
    split_files = {sp: {c["source_file"] for c in chunks if c["split"] == sp} for sp in ["train", "val", "test"]}
    used_files = {sp: set() for sp in split_files}
    crop_dist, qtype_dist, q_len, ctx_len = {}, {}, {}, {}
    for sp in ["train", "val", "test"]:
        rows = load_jsonl(f"data/generated_official_v1/master_{sp}.jsonl")
        for r in rows:
            f = cs_map[r["chunk_id"]]["source_file"]
            used_files[sp].add(f)
        cc = Counter(classify_crop(meta[cs_map[r["chunk_id"]]["source_file"]]["title"]) for r in rows)
        qc = Counter(classify_qtype(r["qtype"]) for r in rows)
        crop_dist[sp] = {k: cc.get(k, 0) for k in CROP_ORDER}
        qtype_dist[sp] = qc
        q_len[sp] = round(statistics.mean(len(r["question"]) for r in rows), 1)
        ctx_len[sp] = round(statistics.mean(len(r["context"]) for r in rows), 1)
    out["dataset"] = {
        "n_articles": len(meta),
        "by_column": dict(col_cnt),
        "total_chars": sum(int(m["num_chars"]) for m in meta.values()),
        "split_files": {sp: len(v) for sp, v in split_files.items()},
        "file_overlap": {
            "train_val": len(split_files["train"] & split_files["val"]),
            "train_test": len(split_files["train"] & split_files["test"]),
            "val_test": len(split_files["val"] & split_files["test"]),
        },
        "chunks_per_split": {sp: sum(1 for c in chunks if c["split"] == sp) for sp in ["train", "val", "test"]},
        "used_files": {sp: len(v) for sp, v in used_files.items()},
        "n_questions": {sp: len(load_jsonl(f"data/generated_official_v1/master_{sp}.jsonl")) for sp in ["train", "val", "test"]},
        "crop_dist": crop_dist,
        "qtype_dist": qtype_dist,
        "avg_question_chars": q_len,
        "avg_context_chars": ctx_len,
        "gen_report": {k: load_json("data/generated_official_v1/generation_report.json")[k]
                       for k in ["teacher_model", "api_calls", "api_total_tokens", "api_reasoning_tokens",
                                 "api_truncated_calls", "avg_chars_train", "avg_chars_test"]},
        "target_short_in_cot_all": all(
            r["target_short"] in r["target_cot"]
            for sp in ["train", "val", "test"]
            for r in load_jsonl(f"data/generated_official_v1/master_{sp}.jsonl")
        ),
    }

    # ---------- 2. 训练 ----------
    train_info = {}
    for name, d in [("M_sft", "outputs/formal_v1/lora_short_sft"), ("M1", "outputs/formal_v1/lora_cot_sft")]:
        s = load_json(f"{d}/train_summary.json")
        hist = s["log_history"]
        ev = {int(round(h["epoch"])): round(h["eval_loss"], 3) for h in hist if "eval_loss" in h}
        train_info[name] = {
            "field": s["field"],
            "train_samples_used": s["train_samples_used"],
            "train_samples_dropped_too_long": s["train_samples_dropped_too_long"],
            "avg_target_tokens": s["avg_target_tokens"],
            "train_runtime_min": round(s["train_runtime_sec"] / 60, 1),
            "peak_gpu_mem_gb": s["peak_gpu_mem_gb"],
            "global_train_steps": s["global_train_steps"],
            "eval_loss_by_epoch": ev,
            "best_eval_loss": round(s["best_eval_loss"], 3),
        }
    out["training"] = train_info

    # ---------- 3. 阶段一：教师打分 + 规则评分 + 输出特征 ----------
    test = load_jsonl("data/generated_official_v1/master_test.jsonl")
    tmap = {t["id"]: t for t in test}
    preds = {
        "M0": load_jsonl("results/formal_v1/M0_zero_predictions.jsonl"),
        "M_sft": load_jsonl("results/formal_v1/M_sft_predictions.jsonl"),
        "M1": load_jsonl("results/formal_v1/M1_predictions.jsonl"),
    }
    judge_rows = load_jsonl("results/teacher_judge_v1/judge_scores.jsonl")
    jmap = {(j["id"], j["model"]): j for j in judge_rows}
    jsum = load_json("results/teacher_judge_v1/judge_summary.json")

    stage1_judge = {}
    for m in ["M0", "M_sft", "M1"]:
        pm = jsum["per_model"][m]
        scores = [jmap[(t["id"], m)]["overall"] for t in test]
        stage1_judge[m] = {
            "correct": pm["correct"], "complete": pm["complete"], "actionable": pm["actionable"],
            "overall": pm["overall"], "stdev": round(pm["overall_stdev"], 3),
            "ge6": sum(1 for x in scores if x >= 6.0),
            "le2": sum(1 for x in scores if x <= 2.0),
            "median": round(statistics.median(scores), 3),
        }
    stage1_paired = {}
    for a, b in [("M_sft", "M0"), ("M1", "M0"), ("M1", "M_sft")]:
        r = paired_ci([jmap[(t["id"], a)]["overall"] for t in test], [jmap[(t["id"], b)]["overall"] for t in test])
        a_win = sum(1 for t in test if jmap[(t["id"], a)]["overall"] - jmap[(t["id"], b)]["overall"] > 0.05)
        b_win = sum(1 for t in test if jmap[(t["id"], b)]["overall"] - jmap[(t["id"], a)]["overall"] > 0.05)
        tie = len(test) - a_win - b_win
        r.update({"a_higher": a_win, "b_higher": b_win, "tie": tie, "label": f"{a}-{b}"})
        stage1_paired[f"{a}_vs_{b}"] = r

    stage1_rule = {}
    out_feat = {}
    for m, key in [("M0", "M0_zero"), ("M_sft", "M_sft"), ("M1", "M1")]:
        s = load_json(f"results/formal_v1/{key}_summary.json")
        stage1_rule[m] = {k: s[k] for k in ["kp_hit_rate_pct", "kp_soft_recall_pct", "num_recall_pct", "bigram_f1"]}
        out_feat[m] = {
            "avg_output_tokens": s["avg_output_tokens"],
            "avg_gen_time_sec": s["avg_gen_time_sec"],
            "truncated_rate_pct": s["truncated_rate_pct"],
            "has_final_tag_rate_pct": s["has_final_tag_rate_pct"],
        }
    out_feat["M1_over_M_sft_tok_ratio"] = round(out_feat["M1"]["avg_output_tokens"] / out_feat["M_sft"]["avg_output_tokens"], 3)
    out_feat["M1_over_M_sft_time_ratio"] = round(out_feat["M1"]["avg_gen_time_sec"] / out_feat["M_sft"]["avg_gen_time_sec"], 3)

    out["stage1"] = {
        "judge": stage1_judge,
        "paired": stage1_paired,
        "rule": stage1_rule,
        "pearson_rule_vs_judge": {m: jsum["rule_agreement"][m]["pearson_teacher_overall_vs_rule_soft"] for m in ["M0", "M_sft", "M1"]},
        "output": out_feat,
        "judge_meta": {"model": jsum["judge_model"], "answer_field": jsum["answer_field"], "api_calls": jsum["api_calls"], "elapsed_sec": jsum["elapsed_sec"]},
    }

    # ---------- 4. 为什么 M1 没有更好：推理与最终答案信息分析、闭卷信息差 ----------
    r_lens, r_cov249, f_cov249, r_num249, f_num249 = [], [], [], [], []
    only_r_249, only_r_kps_249 = 0, 0
    paired249 = 0
    for r in preds["M1"]:
        t = tmap[r["id"]]
        raw = r["raw_output"]
        import re
        m = re.search(r"【推理过程】(.*?)【最终答案】", raw, re.S)
        if not m:
            continue
        paired249 += 1
        rs = m.group(1).strip()
        fs = r["extracted_answer"]
        r_lens.append(len(rs))
        r_cov249.append(score_answer(rs, "", t["key_points"])["kp_soft_recall"])
        f_cov249.append(score_answer(fs, "", t["key_points"])["kp_soft_recall"])
        nr = score_answer(rs, t["target_short"], t["key_points"])["num_recall"]
        nf = score_answer(fs, t["target_short"], t["key_points"])["num_recall"]
        if nr is not None:
            r_num249.append(nr)
        if nf is not None:
            f_num249.append(nf)
        for kp in t["key_points"]:
            only_r_kps_249 += 1
            if score_answer(rs, "", [kp])["kp_hit_rate"] >= 1.0 and score_answer(fs, "", [kp])["kp_hit_rate"] < 1.0:
                only_r_249 += 1
    s_cov = [score_answer(r["extracted_answer"], "", tmap[r["id"]]["key_points"])["kp_soft_recall"] for r in preds["M_sft"]]
    s_num = [score_answer(r["extracted_answer"], tmap[r["id"]]["target_short"], tmap[r["id"]]["key_points"])["num_recall"] for r in preds["M_sft"]]
    s_num = [x for x in s_num if x is not None]

    # 教师数据自身（注意：target_cot 字段存的是“推理过程+最终答案”拼接全文）
    t_r_only_cov, t_full_cov, t_f_cov, t_r_only_num = [], [], [], []
    for t in test:
        seg = t["target_cot"].split("【最终答案】")[0].replace("【推理过程】", "").strip()
        t_r_only_cov.append(score_answer(seg, "", t["key_points"])["kp_soft_recall"])
        t_full_cov.append(score_answer(t["target_cot"], "", t["key_points"])["kp_soft_recall"])
        t_f_cov.append(score_answer(t["target_short"], "", t["key_points"])["kp_soft_recall"])
        nr = score_answer(seg, t["target_short"], t["key_points"])["num_recall"]
        if nr is not None:
            t_r_only_num.append(nr)

    # 闭卷信息差与题干泄露排除检验：3 组显式、可复算的判据
    q_kp_cov = [score_answer(t["question"], "", t["key_points"])["kp_soft_recall"] for t in test]

    def rule_on_subset(m, rows, key="kp_soft_recall"):
        vals = [score_answer(r["extracted_answer"], "", tmap[r["id"]]["key_points"])[key]
                for r in preds[m] if r["id"] in {t["id"] for t in rows}]
        return round(100 * statistics.mean(vals), 2) if vals else None

    leak_defs = {
        "A_至少1个要点二元组召回达0.5": lambda t: sum(1 for kp in t["key_points"] if score_answer(t["question"], "", [kp])["kp_hit_rate"] >= 1.0) >= 1,
        "B_至少一半要点二元组召回达0.5": lambda t: sum(1 for kp in t["key_points"] if score_answer(t["question"], "", [kp])["kp_hit_rate"] >= 1.0) / len(t["key_points"]) >= 0.5,
        "C_题干对要点平均软覆盖率大于等于0.4": lambda t: score_answer(t["question"], "", t["key_points"])["kp_soft_recall"] >= 0.4,
    }
    leak_checks = {}
    for label, fn in leak_defs.items():
        ex = [t for t in test if fn(t)]
        rem = [t for t in test if not fn(t)]
        leak_checks[label] = {
            "excluded_n": len(ex),
            "remaining_n": len(rem),
            "excluded_m_sft_soft_pct": rule_on_subset("M_sft", ex),
            "remaining": {
                m: {
                    "soft_pct": rule_on_subset(m, rem, "kp_soft_recall"),
                    "hit_pct": rule_on_subset(m, rem, "kp_hit_rate"),
                } for m in ["M0", "M_sft", "M1"]
            },
        }

    # 数值来源分析
    num_source = {}
    for m in ["M0", "M_sft", "M1"]:
        p_num, in_q, in_ctx_only, neither = 0, 0, 0, 0
        gq_tot = gq_hit = gc_tot = gc_hit = 0
        for r in preds[m]:
            t = tmap[r["id"]]
            pnums = extract_numbers(r["extracted_answer"])
            qnums = extract_numbers(t["question"])
            cnums = extract_numbers(t["context"])
            gnums = extract_numbers(t["target_short"])
            close = lambda a, b: abs(a - b) <= max(1e-6, abs(a) * 0.03)
            for pn in pnums:
                p_num += 1
                if any(close(pn, q) for q in qnums):
                    in_q += 1
                elif any(close(pn, c) for c in cnums):
                    in_ctx_only += 1
                else:
                    neither += 1
            for gn in gnums:
                hit = any(close(gn, pn) for pn in pnums)
                if any(close(gn, q) for q in qnums):
                    gq_tot += 1
                    if hit: gq_hit += 1
                else:
                    gc_tot += 1
                    if hit: gc_hit += 1
        num_source[m] = {
            "pred_numbers_total": p_num,
            "from_question_pct": round(100 * in_q / p_num, 1),
            "from_context_only_pct": round(100 * in_ctx_only / p_num, 1),
            "neither_pct": round(100 * neither / p_num, 1),
            "recall_of_gold_nums_in_question_pct": round(100 * gq_hit / gq_tot, 1),
            "recall_of_gold_nums_only_in_context_pct": round(100 * gc_hit / gc_tot, 1),
        }

    gold_num_tot = sum(len(extract_numbers(t["target_short"])) for t in test)
    gold_num_in_ctx_only = 0
    for t in test:
        qnums, cnums = extract_numbers(t["question"]), extract_numbers(t["context"])
        for gn in extract_numbers(t["target_short"]):
            if not any(abs(gn - q) <= max(1e-6, abs(gn) * 0.03) for q in qnums):
                if any(abs(gn - c) <= max(1e-6, abs(gn) * 0.03) for c in cnums):
                    gold_num_in_ctx_only += 1

    out["mechanism"] = {
        "m1_with_both_tags": paired249,
        "m1_reasoning_mean_chars": round(statistics.mean(r_lens), 1),
        "subset249": {
            "r_cov": round(statistics.mean(r_cov249), 4),
            "f_cov": round(statistics.mean(f_cov249), 4),
            "r_num_pct": round(100 * statistics.mean(r_num249), 2),
            "f_num_pct": round(100 * statistics.mean(f_num249), 2),
            "only_r_kps": only_r_249,
            "total_kps": only_r_kps_249,
            "only_r_pct": round(100 * only_r_249 / only_r_kps_249, 2),
        },
        "msft_final_cov_all255": round(statistics.mean(s_cov), 4),
        "msft_final_num_all255": round(100 * statistics.mean(s_num), 2),
        "teacher_reasoning_only_mean_chars": round(statistics.mean(len(t["target_cot"].split("【最终答案】")[0].replace("【推理过程】", "").strip()) for t in test), 1),
        "teacher_full_cot_mean_chars": round(statistics.mean(len(t["target_cot"]) for t in test), 1),
        "teacher_final_mean_chars": round(statistics.mean(len(t["target_short"]) for t in test), 1),
        "teacher_reasoning_only_cov": round(statistics.mean(t_r_only_cov), 3),
        "teacher_reasoning_only_num_pct": round(100 * statistics.mean(t_r_only_num), 1),
        "teacher_full_cot_cov": round(statistics.mean(t_full_cov), 3),
        "teacher_f_cov": round(statistics.mean(t_f_cov), 3),
        "question_kp_soft_cov": round(statistics.mean(q_kp_cov), 3),
        "leak_checks": leak_checks,
        "gold_num_total": gold_num_tot,
        "gold_num_in_context_only_pct": round(100 * gold_num_in_ctx_only / gold_num_tot, 1),
        "num_source": num_source,
    }

    # ---------- 5. 三条改进路线 ----------
    # (1) 规则评分变体（6 种规则全部在代码中显式定义，可复算）
    import re as _re
    def calc_kp_hit_threshold(m, th):
        per = []
        for r in preds[m]:
            t = tmap[r["id"]]
            pred = r["extracted_answer"]
            hit = sum(1 for kp in t["key_points"] if score_answer(pred, "", [kp])["kp_hit_rate"] >= 1.0)
            # kp_hit_rate>=1 对应二元组召回>=0.5 或子串命中；下面按精确召回阈值重算
            hit = 0
            for kp in t["key_points"]:
                rr = kp_recall_one(pred, kp)
                if rr >= th or clean_chars(kp) in clean_chars(pred):
                    hit += 1
            per.append(hit / len(t["key_points"]))
        return round(100 * statistics.mean(per), 2)

    def calc_split(m):
        # 按标点与连词拆成短分句，取每个原要点下各分句召回率的最大值，与原 0.5 阈值比较
        per = []
        for r in preds[m]:
            t = tmap[r["id"]]
            pred = r["extracted_answer"]
            hit = 0
            for kp in t["key_points"]:
                subs = [s for s in _re.split(r"[，,；;、：:]|以及|同时|并", kp) if len(clean_chars(s)) >= 2] or [kp]
                if max(kp_recall_one(pred, s) for s in subs) >= 0.5:
                    hit += 1
            per.append(hit / len(t["key_points"]))
        return round(100 * statistics.mean(per), 2)

    def calc_gold_recall(m):
        vals = []
        for r in preds[m]:
            gb = _bigrams(tmap[r["id"]]["target_short"])
            pb = _bigrams(r["extracted_answer"])
            tot = sum(gb.values())
            vals.append(sum(min(c, pb.get(b, 0)) for b, c in gb.items()) / tot if tot else 0.0)
        return round(100 * statistics.mean(vals), 2)

    def calc_num_recall(m):
        vals = []
        for r in preds[m]:
            t = tmap[r["id"]]
            v = score_answer(r["extracted_answer"], t["target_short"], t["key_points"])["num_recall"]
            if v is not None:
                vals.append(v)
        return round(100 * statistics.mean(vals), 2)

    rule_variants = {}
    for label, mfn in [
        ("原规则（阈值0.5）", lambda m: calc_kp_hit_threshold(m, 0.5)),
        ("命中阈值降到0.35", lambda m: calc_kp_hit_threshold(m, 0.35)),
        ("命中阈值降到0.25", lambda m: calc_kp_hit_threshold(m, 0.25)),
        ("命中阈值升到0.65", lambda m: calc_kp_hit_threshold(m, 0.65)),
        ("复合要点拆分后取最高分句", calc_split),
        ("直接算与标准答案的二元组召回", calc_gold_recall),
        ("数值召回率", calc_num_recall),
    ]:
        rule_variants[label] = {m: mfn(m) for m in ["M0", "M_sft", "M1"]}

    # (2) RFT
    rft = load_json("data/rft_pilot/rft_summary.json")
    # 从 raw_samples 计算 RFT 质量上限（如文件存在）
    rft_extra = {}
    raw_p = ROOT / "data/rft_pilot/sampled_all.jsonl"
    if raw_p.exists():
        raw_rows = [json.loads(l) for l in raw_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        tr_map = {}
        for r in load_jsonl("data/generated_official_v1/master_train.jsonl"):
            tr_map[r["id"]] = r
            if "qid" in r:
                tr_map[r["qid"]] = r
        by_q = {}
        for row in raw_rows:
            by_q.setdefault(row["qid"], []).append(row)
        best_covs, t_covs, t_lens, best_lens = [], [], [], []
        better_cnt = 0
        pass_by_type = {"passed_rows": sum(1 for r in raw_rows if r["passed"])}
        for qid, rs in by_q.items():
            t = tr_map.get(qid)
            if not t:
                continue
            gold_c = score_answer(t["target_short"], t["target_short"], t["key_points"])["kp_soft_recall"]
            # 从 raw_output 抽取 final 后算覆盖率（使用 score_answer 与 summary 同口径）
            best_c = max(r["kp_soft_recall"] for r in rs)
            best_covs.append(best_c)
            t_covs.append(gold_c)
            if best_c > gold_c + 1e-9:
                better_cnt += 1
            for r in rs:
                from common import extract_final_from_model_output
                fp, _ = extract_final_from_model_output(r["raw_output"])
                best_lens.append(len(fp))
            t_lens.append(len(t["target_short"]))
        rft_extra = {
            "n_questions_from_raw": len(best_covs),
            "n_trajectories_from_raw": len(raw_rows),
            "best_sample_kp_soft_cov": round(statistics.mean(best_covs), 3),
            "gold_kp_soft_cov": round(statistics.mean(t_covs), 3),
            "questions_where_best_exceeds_gold": better_cnt,
            "sampled_final_mean_chars": round(statistics.mean(best_lens), 1),
            "gold_final_mean_chars": round(statistics.mean(t_lens), 1),
            "sft_pairs_dpo_pairs": [rft.get("sft_items_kept"), rft.get("dpo_pairs_generated")],
        }

    out["remedies"] = {
        "rule_variants": rule_variants,
        "rft": {k: rft.get(k) for k in ["num_questions_sampled", "k_samples", "temperature", "total_trajectories",
                                         "passed_trajectories", "pass_rate_pct", "covered_questions", "coverage_pct",
                                         "num_threshold", "soft_threshold", "elapsed_sec"]},
        "rft_extra": rft_extra,
        "phrase_ref": calc_phrase_ref(),
    }

    # ---------- 6. 量化实验 ----------
    fmts = ["F16", "Q8_0", "Q4_K_M", "Q4_0"]
    quant = {}
    for m in ["M_sft", "M1"]:
        qm = {}
        f16_rows = load_jsonl(f"results/quant_judge_v1/{m}-F16/judge_scores.jsonl")
        f16_map = {r["id"]: r["overall"] for r in f16_rows}
        for f in fmts:
            s = load_json(f"results/quant_v1/{m}-{f}-CPU_summary.json")
            js = load_json(f"results/quant_judge_v1/{m}-{f}/judge_summary.json")
            pm = list(js["per_model"].values())[0]
            rows = load_jsonl(f"results/quant_judge_v1/{m}-{f}/judge_scores.jsonl")
            # 对齐 id 顺序
            q_map = {r["id"]: r["overall"] for r in rows}
            ids = [r["id"] for r in load_jsonl(f"results/quant_judge_v1/{m}-F16/judge_scores.jsonl")]
            pc = paired_ci([q_map[i] for i in ids], [f16_map[i] for i in ids])
            qm[f] = {
                "model_size_mb": s["model_size_mb"],
                "size_ratio_vs_f16": round(s["model_size_mb"] / 2950.35, 4),
                "avg_output_tokens": s["avg_output_tokens"],
                "avg_gen_time_sec": s["avg_gen_time_sec"],
                "avg_ttft_ms": s["avg_ttft_ms"],
                "avg_decode_tokens_per_sec": s["avg_decode_tokens_per_sec"],
                "avg_prefill_tokens_per_sec": s["avg_prefill_tokens_per_sec"],
                "time_ratio_vs_f16": round(s["avg_gen_time_sec"] / 4.837, 3) if m == "M_sft" else round(s["avg_gen_time_sec"] / 14.609, 3),
                "kp_soft_recall_pct": s["kp_soft_recall_pct"],
                "kp_hit_rate_pct": s["kp_hit_rate_pct"],
                "num_recall_pct": s["num_recall_pct"],
                "judge_correct": pm["correct"],
                "judge_complete": pm["complete"],
                "judge_actionable": pm["actionable"],
                "judge_overall": pm["overall"],
                "judge_overall_exact": round(statistics.mean([r["overall"] for r in rows]), 4),
                "diff_vs_f16": pc["mean_diff"],
                "ci95_vs_f16": pc["ci95_normal"],
            }
        # 同一格式下 M1 - M_sft
        quant[m] = qm
    cross_fmt = {}
    for f in fmts:
        a = load_jsonl(f"results/quant_judge_v1/M1-{f}/judge_scores.jsonl")
        b = load_jsonl(f"results/quant_judge_v1/M_sft-{f}/judge_scores.jsonl")
        am = {r["id"]: r["overall"] for r in a}
        bm = {r["id"]: r["overall"] for r in b}
        ids = [r["id"] for r in b]
        pc = paired_ci([am[i] for i in ids], [bm[i] for i in ids])
        cross_fmt[f] = {"mean_diff": round(pc["mean_diff"], 3), "ci95": [round(x, 3) for x in pc["ci95_normal"]]}
    out["quant"] = {"per_model": quant, "m1_vs_msft_by_fmt": cross_fmt}

    # GGUF 文件实际张量字节数与理论有效位宽对账
    try:
        import os as _os
        import gguf as _gguf
        sz_map = {"F16": 2, "F32": 4, "Q8_0": 34, "Q4_0": 18, "Q4_K": 144, "Q6_K": 210}
        blk_map = {"F16": 1, "F32": 1, "Q8_0": 32, "Q4_0": 32, "Q4_K": 256, "Q6_K": 256}
        theory = {}
        for f in fmts:
            gp = ROOT / f"models_gguf/M_sft-{f}.gguf"
            if gp.exists():
                r = _gguf.GGUFReader(str(gp))
                tb, tp = 0, 0
                for t in r.tensors:
                    nm = t.tensor_type.name
                    nel = 1
                    for d in t.shape:
                        nel *= int(d)
                    tp += nel
                    tb += ((nel + blk_map[nm] - 1) // blk_map[nm]) * sz_map[nm]
                fb = _os.path.getsize(gp)
                theory[f] = {
                    "total_params": tp,
                    "tensor_data_bytes": tb,
                    "tensor_data_mb": round(tb / (1024 ** 2), 2),
                    "file_bytes": fb,
                    "file_mb": round(fb / (1024 ** 2), 2),
                    "meta_overhead_bytes": fb - tb,
                    "effective_bits_per_weight": round(8 * tb / tp, 3),
                }
        out["quant"]["gguf_file_accounting"] = theory
    except Exception as e:
        out["quant"]["gguf_file_accounting_error"] = str(e)

    # 量化输出与 F16 输出的文本重合统计（逐字一致率 & 逐题覆盖率平均绝对变化）
    q_agree = {}
    for m in ["M_sft", "M1"]:
        f16_rows = {r["id"]: r for r in load_jsonl(f"results/quant_v1/{m}-F16-CPU_predictions.jsonl")}
        ids = list(f16_rows.keys())
        q_agree[m] = {}
        for f in ["Q8_0", "Q4_K_M", "Q4_0"]:
            q_rows = {r["id"]: r for r in load_jsonl(f"results/quant_v1/{m}-{f}-CPU_predictions.jsonl")}
            exact = sum(1 for i in ids if f16_rows[i]["extracted_answer"].strip() == q_rows[i]["extracted_answer"].strip())
            d_cov = [abs(f16_rows[i]["kp_soft_recall"] - q_rows[i]["kp_soft_recall"]) for i in ids]
            q_agree[m][f] = {
                "identical_n": exact,
                "identical_pct": round(100 * exact / len(ids), 1),
                "mean_abs_kp_soft_diff": round(statistics.mean(d_cov), 4),
            }
    out["quant"]["text_agreement_vs_f16"] = q_agree

    # ---------- 7. 显卡测速（如已完成） ----------
    gpu = {}
    for m in ["M_sft", "M1"]:
        p = ROOT / f"results/gpu_timing_v1/{m}-GPU-FP16_summary.json"
        if p.exists():
            s = json.loads(p.read_text(encoding="utf-8"))
            if s.get("num_samples") == 255:
                rows = load_jsonl(f"results/gpu_timing_v1/{m}-GPU-FP16_predictions.jsonl")
                mounted = {r["id"]: r for r in load_jsonl(f"results/formal_v1/{'M0_zero' if m == 'M0' else m}_predictions.jsonl")}
                from common import extract_final_from_model_output as _ex
                hit, soft, same_mount, same_cpu = [], [], 0, 0
                cpu_rows = {r["id"]: r for r in load_jsonl(f"results/quant_v1/{m}-F16-CPU_predictions.jsonl")}
                for r in rows:
                    f_, _ = _ex(r["raw_output"])
                    t = tmap[r["id"]]
                    sc_ = score_answer(f_, t["target_short"], t["key_points"])
                    hit.append(sc_["kp_hit_rate"])
                    soft.append(sc_["kp_soft_recall"])
                    if f_.strip() == mounted[r["id"]]["extracted_answer"].strip():
                        same_mount += 1
                    if f_.strip() == cpu_rows[r["id"]]["extracted_answer"].strip():
                        same_cpu += 1
                s["rule_kp_hit_pct"] = round(100 * statistics.mean(hit), 2)
                s["rule_kp_soft_pct"] = round(100 * statistics.mean(soft), 2)
                s["same_extracted_vs_stage1_mounted_pct"] = round(100 * same_mount / len(rows), 1)
                s["same_extracted_vs_cpu_llamacpp_f16_pct"] = round(100 * same_cpu / len(rows), 1)
                s["avg_total_token_throughput_incl_prefill"] = round(
                    (s["avg_input_tokens"] + s["avg_output_tokens"]) / s["avg_gen_time_sec"], 2
                )
                # 纯解码等效速度: (生成token) / (总耗时 - 预填充耗时近似), 因未单独记录 prefill_ms, 以端到端吞吐为准并注明
                gpu[m] = s
    out["gpu_fp16"] = gpu

    # ---------- 8. 典型案例（逐字引用真实输出与教师评语） ----------
    import re as _re2
    case_ids = [
        "test_32e12e33d4ab",  # 黄瓜白粉病硫磺熏蒸：两个模型均高分的正面案例
        "test_0a21b43892c3",  # 东北稻田整地：闭卷缺阈值 + 编造范围导致误判
        "test_836bbd05fde3",  # 大白菜霜霉病播期误区：M1 最终答案漏掉误区且写反早播方向
        "test_e692927e756c",  # 油菜田菜青虫用药辨析：M_sft/M1 均接近满分
    ]
    case_objs = []
    for cid in case_ids:
        t = tmap[cid]
        m = _re2.search(r"【推理过程】(.*?)【最终答案】", next(r["raw_output"] for r in preds["M1"] if r["id"] == cid), re.S)
        r_s = m.group(1).strip() if m else ""
        case_objs.append({
            "id": cid,
            "qtype": t["qtype"],
            "question": t["question"],
            "target_short": t["target_short"],
            "key_points": t["key_points"],
            "m0": next(r["extracted_answer"] for r in preds["M0"] if r["id"] == cid),
            "msft": next(r["extracted_answer"] for r in preds["M_sft"] if r["id"] == cid),
            "m1_raw": next(r["raw_output"] for r in preds["M1"] if r["id"] == cid),
            "m1_reasoning": r_s,
            "m1_final": next(r["extracted_answer"] for r in preds["M1"] if r["id"] == cid),
            "judge": {
                mm: {
                    "correct": jmap[(cid, mm)]["correct"],
                    "complete": jmap[(cid, mm)]["complete"],
                    "actionable": jmap[(cid, mm)]["actionable"],
                    "overall": jmap[(cid, mm)]["overall"],
                    "reason": jmap[(cid, mm)]["reason"],
                } for mm in ["M0", "M_sft", "M1"]
            },
        })
    out["cases"] = case_objs

    # ---------- 7b. 教师裁判重测一致性 & M0 完整输出敏感性检验 ----------
    rt_p = ROOT / "results/judge_retest_v1/judge_scores.jsonl"
    retest = {}
    if rt_p.exists():
        rt_rows = [json.loads(l) for l in rt_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        rt_map = {(r["id"], r["model"]): r for r in rt_rows}
        ids = [t["id"] for t in test]
        for m in ["M_sft", "M1"]:
            a = [jmap[(i, m)]["overall"] for i in ids]
            b = [rt_map[(i, m)]["overall"] for i in ids]
            pear = pearson(a, b)
            mad = statistics.mean(abs(x - y) for x, y in zip(a, b))
            exact_same = sum(1 for x, y in zip(a, b) if abs(x - y) < 1e-6)
            sub_c = statistics.mean((rt_map[(i, m)]["correct"] + rt_map[(i, m)]["complete"] + rt_map[(i, m)]["actionable"]) / 3 for i in ids)
            retest[m] = {
                "run1_mean": round(statistics.mean(a), 4),
                "run2_mean": round(sub_c, 4),
                "pearson": round(pear, 4),
                "mean_abs_diff": round(mad, 4),
                "identical_items": exact_same,
            }
        # M0 完整输出 vs 截断第一段
        m0_first = [jmap[(i, "M0")]["overall"] for i in ids]
        m0_full = [rt_map[(i, "M0_full")]["overall"] for i in ids]
        pc_m0 = paired_ci(m0_full, m0_first)
        retest["M0_full_vs_first"] = {
            "first_para_mean": round(statistics.mean(m0_first), 4),
            "full_output_mean": round(statistics.mean(m0_full), 4),
            "diff_full_minus_first": round(pc_m0["mean_diff"], 4),
            "ci95": [round(x, 4) for x in pc_m0["ci95_normal"]],
            "full_correct": round(statistics.mean(rt_map[(i, "M0_full")]["correct"] for i in ids), 3),
            "full_complete": round(statistics.mean(rt_map[(i, "M0_full")]["complete"] for i in ids), 3),
            "full_actionable": round(statistics.mean(rt_map[(i, "M0_full")]["actionable"] for i in ids), 3),
        }
        # M1 - M_sft 差值在重测中是否稳定
        d_run2 = [rt_map[(i, "M1")]["overall"] for i in ids]
        s_run2 = [rt_map[(i, "M_sft")]["overall"] for i in ids]
        pc2 = paired_ci(d_run2, s_run2)
        retest["M1_vs_M_sft_run2"] = {
            "mean_diff": round(pc2["mean_diff"], 4),
            "ci95": [round(x, 4) for x in pc2["ci95_normal"]],
        }
        # M_sft / M1 相对 M0_full 在同一轮裁判下的配对差
        for m, name in [("M_sft", "M_sft_vs_M0_full_run2"), ("M1", "M1_vs_M0_full_run2")]:
            a = [rt_map[(i, m)]["overall"] for i in ids]
            b = [rt_map[(i, "M0_full")]["overall"] for i in ids]
            pc = paired_ci(a, b)
            retest[name] = {
                "mean_diff": round(pc["mean_diff"], 4),
                "ci95": [round(x, 4) for x in pc["ci95_normal"]],
            }
        # 对 M0 完整输出（未截首段）计算规则指标，检验“长输出堆词刷规则分”
        p0_raw = {r["id"]: r for r in load_jsonl("results/formal_v1/M0_zero_predictions.jsonl")}
        rules_m0_full = []
        for t in test:
            rules_m0_full.append(score_answer(p0_raw[t["id"]]["raw_output"], t["target_short"], t["key_points"]))
        n_num = [x["num_recall"] for x in rules_m0_full if x["num_recall"] is not None]
        retest["M0_full_rule"] = {
            "kp_hit_rate_pct": round(100 * statistics.mean(x["kp_hit_rate"] for x in rules_m0_full), 2),
            "kp_soft_recall_pct": round(100 * statistics.mean(x["kp_soft_recall"] for x in rules_m0_full), 2),
            "num_recall_pct": round(100 * statistics.mean(n_num), 2),
            "bigram_f1": round(statistics.mean(x["bigram_f1"] for x in rules_m0_full), 4),
        }
    out["judge_retest"] = retest

    (ROOT / "results/report_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已写出 results/report_stats.json")
    print("数据集:", out["dataset"]["n_questions"], "used_files:", out["dataset"]["used_files"])
    print("机制-推理/最终答案覆盖(249子集):", out["mechanism"]["subset249"]["r_cov"], out["mechanism"]["subset249"]["f_cov"], "仅推理有要点:", out["mechanism"]["subset249"]["only_r_kps"])
    print("泄露排除检验:", {k: (v["remaining_n"], v["remaining"]["M_sft"]["soft_pct"], v["remaining"]["M1"]["soft_pct"]) for k, v in out["mechanism"]["leak_checks"].items()})
    print("RFT extra:", out["remedies"]["rft_extra"])
    print("量化 M_sft:", {f: (out["quant"]["per_model"]["M_sft"][f]["diff_vs_f16"], out["quant"]["per_model"]["M_sft"][f]["ci95_vs_f16"]) for f in fmts})
    print("GPU:", {m: (v["avg_gen_time_sec"], v["overall_tok_per_sec"]) for m, v in gpu.items()})


if __name__ == "__main__":
    main()
