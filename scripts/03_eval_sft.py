"""03_eval_sft.py —— 在固定测试集上评测基座 / M_sft / M1 等模型（无需先合并到硬盘）

支持三种用法：
  1) 原始基座零样本 (M0_zero)：不加 --adapter
  2) 加载 LoRA 直接测 (M_sft / M1)：--adapter outputs/lora_short_sft
  3) 加载合并后的 FP16 完整模型：--base outputs/merged_xxx（不加 --adapter）

公平性说明：
  - 所有模型用相同的测试集、temperature 等价贪心解码(do_sample=False)、相同的 max_new_tokens；
  - 所有模型统一抽取“最终答案文本”后交给【同一个】score_answer 规则判分器评分；
  - has_final_tag_rate 只作为描述列（M_sft 本来没训练【最终答案】标签，因此不因为缺标签而扣分）。

运行示例：
  python scripts/03_eval_sft.py --name M_sft --adapter outputs/lora_short_sft
  python scripts/03_eval_sft.py --name M1    --adapter outputs/lora_cot_sft
"""
import argparse
import inspect
import json
import time
from pathlib import Path

from common import DEFAULT_BASE_MODEL, DEFAULT_SYSTEM_PROMPT, extract_final_from_model_output, score_answer
from importlib import import_module

# 复用 02_train_sft.py 里的 format_user_content（通过 importlib 加载以数字开头的模块）
train_mod = import_module("02_train_sft")


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="模型代号，如 M0_zero / M0_fewshot / M_sft / M1")
    ap.add_argument("--base", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--adapter", default="", help="可选：LoRA 适配器目录（不传则直接测基座或已合并模型）")
    ap.add_argument("--merge_adapter", action="store_true",
                    help="加载 LoRA 后先合并进基座权重再推理。速度约为挂载方式的两倍（实测约 25 对 13 token/s），"
                         "但因浮点舍入位置不同，输出与挂载方式并非逐字一致（实测 12 题中 3 题不同）。"
                         "同一组对照实验中的所有 LoRA 模型必须使用同一种方式，否则推理方式会成为混杂因素。")
    ap.add_argument("--test_data", default="data/generated/master_test.jsonl")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--max_test_samples", type=int, default=0, help="0=全部测试题；调试时可设 10")
    ap.add_argument("--load_in_4bit", action="store_true", help="显存不够时开启 4bit 加载推理（正式 FP16 对比时不勾）")
    ap.add_argument("--system_prompt", default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--input_with_context", action="store_true")
    ap.add_argument("--prompt_prefix", default="", help="Few-shot 对照时可把示例前缀放进 user 消息开头")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recs = [json.loads(l) for l in open(args.test_data, encoding="utf-8") if l.strip()]
    if args.max_test_samples > 0:
        recs = recs[: args.max_test_samples]
    if not recs:
        raise SystemExit(f"测试集为空: {args.test_data}")

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    kwargs = dict(device_map="auto" if torch.cuda.is_available() else "cpu", attn_implementation="sdpa")
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
        kwargs["dtype"] = torch.bfloat16
    else:
        kwargs["dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
    if "dtype" not in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters:
        kwargs["torch_dtype"] = kwargs.pop("dtype")

    print(f"正在加载模型 {args.base} (adapter={args.adapter or '无'}) ...")
    model = AutoModelForCausalLM.from_pretrained(args.base, **kwargs)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        if args.merge_adapter:
            # 速度更快，但输出与挂载方式不逐字一致（浮点舍入差异），同一组对照实验必须统一评测方式
            model = model.merge_and_unload()
            print("已将 LoRA 合并进基座权重（注意：与挂载方式的输出存在浮点舍入差异）")
    model.eval()

    predictions = []
    for idx, item in enumerate(recs, 1):
        user_content = train_mod.format_user_content(item, args.input_with_context)
        if args.prompt_prefix:
            user_content = args.prompt_prefix + "\n\n" + user_content
        messages = [
            {"role": "system", "content": args.system_prompt},
            {"role": "user", "content": user_content},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,        # 贪心解码
                repetition_penalty=1.0, # 显式覆盖基座 generation_config 自带的 1.1，保证纯贪心且各模型一致
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        dt = time.perf_counter() - t0

        new_ids = gen_ids[0][inputs["input_ids"].shape[1]:]
        output_tokens = int(len(new_ids))
        # 判断是否因写满 max_new_tokens 被截断（未输出 eos）
        truncated = bool(output_tokens >= args.max_new_tokens and new_ids[-1].item() != tokenizer.eos_token_id)
        raw_output = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        final_part, has_tag = extract_final_from_model_output(raw_output)
        scores = score_answer(final_part, item["target_short"], item.get("key_points", []))

        predictions.append({
            "id": item.get("id", item.get("qid", f"test_{idx}")),
            "question": item["question"],
            "gold_answer": item["target_short"],
            "key_points": item.get("key_points", []),
            "raw_output": raw_output,
            "extracted_answer": final_part,
            "has_final_tag": has_tag,
            "truncated": truncated,
            "output_tokens": output_tokens,
            "gen_time_sec": round(dt, 3),
            **scores,
        })

        if idx % 10 == 0 or idx == len(recs):
            running = sum(p["kp_hit_rate"] for p in predictions) / len(predictions)
            print(f"  [{args.name}] {idx}/{len(recs)} 完成，当前平均要点命中率={running:.3f}")

    n = len(predictions)
    num_vals = [p["num_recall"] for p in predictions if p["num_recall"] is not None]
    summary = {
        "name": args.name,
        "base_model": args.base,
        "adapter": args.adapter,
        "load_in_4bit": args.load_in_4bit,
        "num_samples": n,
        "max_new_tokens": args.max_new_tokens,
        "kp_hit_rate_pct": round(100.0 * sum(p["kp_hit_rate"] for p in predictions) / n, 2),
        "kp_soft_recall_pct": round(100.0 * sum(p.get("kp_soft_recall", 0.0) for p in predictions) / n, 2),
        "num_recall_pct": round(100.0 * sum(num_vals) / len(num_vals), 2) if num_vals else None,
        "bigram_f1": round(sum(p["bigram_f1"] for p in predictions) / n, 4),
        "has_final_tag_rate_pct": round(100.0 * sum(1 for p in predictions if p["has_final_tag"]) / n, 2),
        "truncated_rate_pct": round(100.0 * sum(1 for p in predictions if p["truncated"]) / n, 2),
        "avg_output_tokens": round(sum(p["output_tokens"] for p in predictions) / n, 1),
        "avg_gen_time_sec": round(sum(p["gen_time_sec"] for p in predictions) / n, 3),
    }
    (out_dir / f"{args.name}_predictions.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in predictions) + "\n", encoding="utf-8"
    )
    (out_dir / f"{args.name}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[{args.name}] 评测汇总：")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
