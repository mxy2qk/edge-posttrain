"""bench_gpu_hf.py —— 在显卡上用 PyTorch FP16 测量合并后完整模型的推理速度

与 llama.cpp GGUF 测速的区别：
  - 本脚本测的是 HF 合并后的 FP16 模型（未量化），走 PyTorch + SDPA；
  - 提示词模板、system prompt、贪心解码参数与 03_eval_sft.py 完全一致；
  - 计时包含 prefill + decode 全过程（从 generate 前 synchronize 到结束后 synchronize）。

容错：
  - 每完成一题立即追加写入 {name}_predictions.jsonl 并 flush；
  - 重跑时自动跳过已完成的 id，可中断续跑；
  - 每完成一题同步刷新 {name}_summary.json，中途也能看到当前统计。

运行（在 edge-posttrain/ 目录下）：
  ./.venv/Scripts/python.exe -B tools/bench_gpu_hf.py --name M_sft-GPU-FP16 --model outputs/formal_v1/merged_short_fp16
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import DEFAULT_SYSTEM_PROMPT  # noqa: E402
from importlib import import_module  # noqa: E402

train_mod = import_module("02_train_sft")


def summarize(name, model_path, rows, max_new_tokens, note=""):
    n = len(rows)
    if n == 0:
        return {}
    total_tok = sum(r["output_tokens"] for r in rows)
    total_time = sum(r["gen_time_sec"] for r in rows)
    return {
        "name": name,
        "model_path": model_path,
        "device": "cuda (PyTorch FP16, sdpa)",
        "num_samples": n,
        "max_new_tokens": max_new_tokens,
        "avg_output_tokens": round(total_tok / n, 1),
        "avg_input_tokens": round(sum(r["input_tokens"] for r in rows) / n, 1),
        "avg_gen_time_sec": round(total_time / n, 3),
        "overall_tok_per_sec": round(total_tok / total_time, 2) if total_time > 0 else None,
        "mean_per_q_tok_per_sec": round(sum(r["tok_per_sec"] for r in rows) / n, 2),
        "truncated_rate_pct": round(100.0 * sum(1 for r in rows if r["truncated"]) / n, 2),
        "peak_gpu_mem_gb": round(max(r.get("peak_gpu_mem_gb", 0.0) for r in rows), 3),
        "note": note,
    }


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True, help="合并后的 HF FP16 模型目录")
    ap.add_argument("--test_data", default="data/generated_official_v1/master_test.jsonl")
    ap.add_argument("--out_dir", default="results/gpu_timing_v1")
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--warmup", type=int, default=2, help="正式计时前先跑几道预热（不计入统计）")
    ap.add_argument("--max_samples", type=int, default=0, help="0=全部；调试时可设小值")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"{args.name}_predictions.jsonl"
    sum_path = out_dir / f"{args.name}_summary.json"

    recs = [json.loads(l) for l in open(args.test_data, encoding="utf-8") if l.strip()]
    if args.max_samples > 0:
        recs = recs[: args.max_samples]

    done = {}
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
        print(f"[{args.name}] 断点续跑：已完成 {len(done)} 题，跳过这些题", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    print(f"[{args.name}] 加载模型 {args.model} -> cuda FP16 ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, device_map="cuda", attn_implementation="sdpa"
    )
    model.eval()

    def run_one(item):
        user_content = train_mod.format_user_content(item, False)
        messages = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
        in_tokens = int(inputs["input_ids"].shape[1])
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                pad_token_id=pad_id,
                eos_token_id=tok.eos_token_id,
            )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        new_ids = gen_ids[0][in_tokens:]
        n_new = int(len(new_ids))
        truncated = bool(n_new >= args.max_new_tokens and new_ids[-1].item() != tok.eos_token_id)
        raw_output = tok.decode(new_ids, skip_special_tokens=True).strip()
        return {
            "id": item.get("id", item.get("qid")),
            "input_tokens": in_tokens,
            "output_tokens": n_new,
            "gen_time_sec": round(dt, 4),
            "tok_per_sec": round(n_new / dt, 2) if dt > 0 else None,
            "truncated": truncated,
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            "raw_output": raw_output,
        }

    for i in range(min(args.warmup, len(recs))):
        t0 = time.perf_counter()
        run_one(recs[i])
        print(f"[{args.name}] 预热 {i + 1}/{args.warmup} 完成（{time.perf_counter() - t0:.2f}s，不计入统计）", flush=True)

    todo = [r for r in recs if r.get("id", r.get("qid")) not in done]
    t_start = time.perf_counter()
    with open(pred_path, "a", encoding="utf-8") as fout:
        for k, item in enumerate(todo, 1):
            row = run_one(item)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            done[row["id"]] = row
            ordered = [done[r.get("id", r.get("qid"))] for r in recs if r.get("id", r.get("qid")) in done]
            summary = summarize(args.name, args.model, ordered, args.max_new_tokens)
            sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            if k % 5 == 0 or k == len(todo) or k == 1:
                el = time.perf_counter() - t_start
                eta = el / k * (len(todo) - k)
                print(
                    f"[{args.name}] 本轮 {k}/{len(todo)}（累计 {len(ordered)}/{len(recs)}）"
                    f" 最近一题 {row['output_tokens']} tok / {row['gen_time_sec']:.2f}s ({row['tok_per_sec']} tok/s)"
                    f" | 累计平均 {summary['avg_gen_time_sec']:.2f}s/题, {summary['overall_tok_per_sec']} tok/s"
                    f" | 已用 {el / 60:.1f}min, 预计剩余 {eta / 60:.1f}min",
                    flush=True,
                )

    print(f"[{args.name}] 全部完成：" + json.dumps(
        json.loads(sum_path.read_text(encoding="utf-8")), ensure_ascii=False
    ), flush=True)


if __name__ == "__main__":
    main()
