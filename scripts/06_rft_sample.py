#!/usr/bin/env python3
"""06_rft_sample.py —— 阶段二自我强化·步骤 1：用 M1 在【训练集问题】上采样思维链并用规则判分器筛选（Rejection Sampling Fine-Tuning）

红线说明：
  1. 本脚本【只读取训练集文件】（--train_data 指向 master_train.jsonl），严禁传入测试集或验证集；
  2. 采样温度 temperature（默认 0.9）与评测贪心解码（temperature=0）严格区分——高温度是为了让 K 条候选有多样性；
  3. 筛选条件：关键数字召回率 num_recall >= num_threshold（默认 0.6）+ 软要点覆盖 kp_soft_recall >= soft_threshold（默认 0.45）
     + 格式合规（带【最终答案】标签，且推理过程长度 >= 40 字）；
  4. 每道题最多保留 --max_per_question 条正确轨迹（默认 1 条，避免个别简单题重复过多导致模型塌缩），
     也可以输出对错配对文件供后续 DPO 使用。

输出（--out_dir 下）：
  - sampled_all.jsonl        所有采样原始记录（含分数、对错标签，供做采样统计与论文“正确轨迹比例随采样数变化”曲线）
  - rft_sft_data.jsonl       筛出的高质量思维链样本（字段 target_cot / target_short / question 与 02_train_sft.py 完全兼容）
  - dpo_pairs.jsonl          每题由最高分红轨迹与最低分红轨迹组成的偏好对（chosen/rejected），供 DPO 直接使用
  - rft_summary.json         采样统计：总采样数、通过率、覆盖题目数、平均得分等

运行示例（在 edge-posttrain 目录下）：
    python scripts/06_rft_sample.py \
        --train_data data/generated_official_v1/master_train.jsonl \
        --base ../models/Qwen2.5-1.5B-Instruct \
        --adapter outputs/lora_cot_sft \
        --out_dir data/rft_round1 \
        --max_samples 1500 --k_samples 6 --temperature 0.9
"""
import argparse
import importlib
import json
import random
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DEFAULT_BASE_MODEL, DEFAULT_SYSTEM_PROMPT, extract_final_from_model_output, score_answer

train_mod = importlib.import_module("02_train_sft")


def extract_reasoning_only(raw_output: str) -> str:
    """从模型完整输出里提取思维链正文（不含【推理过程】标签本身）。"""
    import re

    m = re.search(r"(?:【推理过程】|推理过程[:：])\s*([\s\S]*?)(?=(?:【最终答案】|最终答案[:：])|$)", raw_output)
    if m:
        return m.group(1).strip()
    # 没写【推理过程】标签但有【最终答案】时，取标签前全部文本作为推理过程
    idx = raw_output.find("【最终答案】")
    if idx > 0:
        return raw_output[:idx].strip()
    return ""


def build_clean_cot_target(reasoning: str, final_ans: str) -> str:
    r_clean = reasoning.strip().strip("。 ")
    return f"【推理过程】{r_clean}\n【最终答案】{final_ans.strip()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_data", required=True, help="必须是训练集文件 master_train.jsonl！严禁传 test/val")
    ap.add_argument("--base", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--adapter", default="", help="阶段一训出的 M1 LoRA 适配器目录")
    ap.add_argument("--out_dir", default="data/rft_round1")
    ap.add_argument("--max_samples", type=int, default=1500, help="最多抽取多少道【训练集】问题做采样（0=全部训练题）")
    ap.add_argument("--k_samples", type=int, default=6, help="每道题采样 K 条候选思维链")
    ap.add_argument("--temperature", type=float, default=0.9, help="采样温度（0.8~1.0），保证多样性")
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--batch_size", type=int, default=8, help="批量推理条数（6GB 显存 FP16 1.5B 建议 4~8）")
    ap.add_argument("--load_in_4bit", action="store_true", help="开启 4bit 加载采样以节省显存")
    ap.add_argument("--num_threshold", type=float, default=0.6, help="入选数值召回率阈值（若该题无数值则跳过此项）")
    ap.add_argument("--soft_threshold", type=float, default=0.45, help="入选软要点覆盖率阈值")
    ap.add_argument("--max_per_question", type=int, default=1, help="每题最多保留几条入选轨迹")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input_with_context", action="store_true")
    args = ap.parse_args()

    # 防呆：文件名包含 test 时拒绝运行
    if "test" in Path(args.train_data).name.lower():
        raise SystemExit("安全红线：--train_data 看起来是测试集文件！RFT 采样严禁使用测试集题目。")

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recs = [json.loads(l) for l in open(args.train_data, encoding="utf-8") if l.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(recs)
    if args.max_samples > 0:
        recs = recs[: args.max_samples]
    print(f"[RFT 采样] 从训练集抽取 {len(recs)} 道题，每题采样 K={args.k_samples} 条，temperature={args.temperature}")

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    tokenizer.padding_side = "left"  # decoder-only 批量生成必须左补齐

    kw = dict(device_map="auto" if torch.cuda.is_available() else "cpu", attn_implementation="sdpa")
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
        kw["dtype"] = torch.bfloat16
    else:
        kw["dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    print(f"正在加载模型 {args.base} (adapter={args.adapter or '无'}) ...")
    model = AutoModelForCausalLM.from_pretrained(args.base, **kw)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    # 预先为所有题目拼出 prompt（保持与训练一致的 system prompt）
    prompts_per_q = []
    for item in recs:
        user_content = train_mod.format_user_content(item, args.input_with_context)
        messages = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        pt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts_per_q.append(pt)

    # 把 (题下标, 第几次采样) 展开成一维任务列表，按 batch_size 批量推理
    jobs = [(qi, k) for qi in range(len(recs)) for k in range(args.k_samples)]
    all_rows = []

    t_start = time.perf_counter()
    for bs in range(0, len(jobs), args.batch_size):
        batch_jobs = jobs[bs : bs + args.batch_size]
        batch_texts = [prompts_per_q[qi] for qi, _ in batch_jobs]
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=1.0,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for bi, (qi, k) in enumerate(batch_jobs):
            seq_len = inputs["input_ids"].shape[1]  # 左补齐时整批输入宽度一致
            tok_list = gen[bi][seq_len:].tolist()
            # 截断到首个结束 token（eos 或 pad），保证批内不同长度样本互不污染
            stop_ids = {t for t in (tokenizer.eos_token_id, pad_id) if t is not None}
            for pos, tid in enumerate(tok_list):
                if tid in stop_ids:
                    tok_list = tok_list[:pos]
                    break
            raw = tokenizer.decode(tok_list, skip_special_tokens=True).strip()

            item = recs[qi]
            final_part, has_tag = extract_final_from_model_output(raw)
            reasoning = extract_reasoning_only(raw)
            sc = score_answer(final_part, item["target_short"], item.get("key_points", []))
            num_ok = (sc["num_recall"] is None) or (sc["num_recall"] >= args.num_threshold)
            format_ok = has_tag and len(reasoning) >= 40 and len(final_part) >= 6 and not raw.find("```") >= 0
            passed = bool(num_ok and sc["kp_soft_recall"] >= args.soft_threshold and format_ok)

            all_rows.append({
                "qid": item.get("qid", item.get("id", str(qi))),
                "sample_idx": k,
                "question": item["question"],
                "context": item.get("context", ""),
                "raw_output": raw,
                "clean_target_cot": build_clean_cot_target(reasoning, final_part) if passed else "",
                "target_short_gold": item["target_short"],
                "has_tag": has_tag,
                "reasoning_chars": len(reasoning),
                "passed": passed,
                **sc,
            })

        done_q = min(len(recs), ((bs + len(batch_jobs)) // max(1, args.k_samples)))
        if (bs // args.batch_size) % 10 == 0 or bs + args.batch_size >= len(jobs):
            passed_so_far = sum(1 for r in all_rows if r["passed"])
            print(
                f"  采样进度: {bs + len(batch_jobs)}/{len(jobs)}（约完成 {done_q}/{len(recs)} 题），"
                f"当前轨迹通过率 {passed_so_far}/{len(all_rows)} = {100.0 * passed_so_far / max(1, len(all_rows)):.1f}%",
                flush=True,
            )

    elapsed = time.perf_counter() - t_start

    # 按题目整理通过/未通过轨迹
    by_q = {}
    for r in all_rows:
        by_q.setdefault(r["qid"], []).append(r)

    sft_items = []
    dpo_pairs = []
    covered_qids = set()
    for qi, item in enumerate(recs):
        qid = item.get("qid", item.get("id", str(qi)))
        group = by_q.get(qid, [])
        passed_g = sorted([r for r in group if r["passed"]], key=lambda r: r["kp_soft_recall"], reverse=True)
        failed_g = [r for r in group if not r["passed"]]
        for r in passed_g[: args.max_per_question]:
            sft_items.append({
                "id": f"{qid}_rft_{r['sample_idx']}",
                "qid": qid,
                "split": "train",  # 强制标记 train，只能再混回训练集
                "group_id": item.get("group_id", ""),
                "chunk_id": item.get("chunk_id", ""),
                "qtype": item.get("qtype", "RFT"),
                "question": item["question"],
                "context": item.get("context", ""),
                "target_cot": r["clean_target_cot"],
                "target_short": item["target_short"],
                "key_points": item.get("key_points", []),
                "source": "rft_sampled",
                "rft_score_soft": r["kp_soft_recall"],
            })
            covered_qids.add(qid)
        # 若一题既有对又有错，构造成 DPO 偏好对
        if passed_g and failed_g:
            best = passed_g[0]
            worst = min(failed_g, key=lambda r: (r["kp_soft_recall"], r["kp_hit_rate"]))
            user_content = train_mod.format_user_content(item, args.input_with_context)
            dpo_pairs.append({
                "prompt": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "chosen": [{"role": "assistant", "content": best["clean_target_cot"]}],
                "rejected": [{"role": "assistant", "content": worst["raw_output"]}],
            })

    # 落盘
    (out_dir / "sampled_all.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "rft_sft_data.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_items) + ("\n" if sft_items else ""), encoding="utf-8"
    )
    (out_dir / "dpo_pairs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_pairs) + ("\n" if dpo_pairs else ""), encoding="utf-8"
    )
    summary = {
        "base_model": args.base,
        "adapter": args.adapter,
        "source_train_file": str(Path(args.train_data).resolve()),
        "num_questions_sampled": len(recs),
        "k_samples": args.k_samples,
        "temperature": args.temperature,
        "total_trajectories": len(all_rows),
        "passed_trajectories": sum(1 for r in all_rows if r["passed"]),
        "pass_rate_pct": round(100.0 * sum(1 for r in all_rows if r["passed"]) / max(1, len(all_rows)), 2),
        "covered_questions": len(covered_qids),
        "coverage_pct": round(100.0 * len(covered_qids) / max(1, len(recs)), 2),
        "sft_items_kept": len(sft_items),
        "dpo_pairs_generated": len(dpo_pairs),
        "num_threshold": args.num_threshold,
        "soft_threshold": args.soft_threshold,
        "elapsed_sec": round(elapsed, 1),
        "seed": args.seed,
    }
    (out_dir / "rft_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== RFT 采样筛选完成 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
