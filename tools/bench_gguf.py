#!/usr/bin/env python3
"""bench_gguf.py —— 对量化后的 GGUF 模型统一做“精度 + 边缘推理效率”评测

为什么用 llama-server 而不是每题启动一次 llama-cli？
  1. 进程启动与模型加载时间不会混进单题耗时；
  2. llama-server 返回精确的 timings 字段：prompt_ms（预填充耗时 ≈ 首字延迟 TTFT）、
     predicted_per_second（纯解码速度 tokens/s）、predicted_ms（生成耗时），
     再配合本脚本记录的端到端墙钟耗时，完整区分“首字快”与“答完快”（避免 CoT 长输出被 tokens/s 掩盖）。

运行前先启动一个 GGUF 模型服务（PowerShell，在 edge-posttrain 目录下）：
    # 纯 CPU 模式（边缘无显卡模拟）：
    .\\tools\\llama.cpp_bin\\extracted\\llama-server.exe -m ..\\models_gguf\\M1-Q4_K_M.gguf -ngl 0 -c 2048 --port 18080
    # GPU 模式（若下载的是 cuda 版 llama-server，加 -ngl 99；CPU 版二进制加 -ngl 99 不会用 GPU）：
    # .\\tools\\llama.cpp_bin\\extracted\\llama-server.exe -m ..\\models_gguf\\M1-Q4_K_M.gguf -ngl 99 -c 2048 --port 18080

另开一个终端执行评测：
    python tools/bench_gguf.py --name M1_Q4_K_M_CPU --model_file ..\\models_gguf\\M1-Q4_K_M.gguf \
        --test_data data/generated_official_v1/master_test.jsonl --port 18080 --device_label CPU_ngl0 \
        --out_dir results/quant_v1

脚本结束后如需自动关闭本次评测自己启动的 llama-server（可选 --launch_gguf 一键模式）见 --help。
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import DEFAULT_SYSTEM_PROMPT, extract_final_from_model_output, score_answer  # noqa: E402
import importlib  # noqa: E402

train_mod = importlib.import_module("02_train_sft")


def wait_server_ready(base_url: str, timeout_sec: float = 120.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        try:
            r = requests.get(base_url + "/health", timeout=2)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="结果标签，如 M1_Q4_K_M_CPU / M1_FP16_GPU")
    ap.add_argument("--model_file", required=True, help="被测 GGUF 文件路径（用于记录文件体积）")
    ap.add_argument("--test_data", default="data/generated_official_v1/master_test.jsonl")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--device_label", default="CPU_ngl0", help="写入结果的设备标签，如 CPU_ngl0 / RTX3060_ngl99")
    ap.add_argument("--launch_bin", default="", help="可选：llama-server.exe 路径，传入后由脚本自动启动并在评测完关闭服务")
    ap.add_argument("--ngl", type=int, default=0, help="配合 --launch_bin 使用：卸载到 GPU 的层数（0=纯 CPU，99=GPU）")
    ap.add_argument("--threads", type=int, default=8, help="配合 --launch_bin 使用：CPU 推理线程数")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--max_test_samples", type=int, default=0, help="0=全部测试题；调试可设 10")
    ap.add_argument("--input_with_context", action="store_true")
    ap.add_argument("--out_dir", default="results/quant")
    args = ap.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    proc = None
    if args.launch_bin:
        log_p = Path(args.out_dir) / f"{args.name}_server.log"
        log_p.parent.mkdir(parents=True, exist_ok=True)
        lf = log_p.open("w", encoding="utf-8")
        # Windows 启动子进程时不会按当前目录查找可执行文件，这里统一转成绝对路径
        bin_abs = str(Path(args.launch_bin).resolve())
        model_abs = str(Path(args.model_file).resolve())
        cmd = [
            bin_abs, "-m", model_abs,
            "-ngl", str(args.ngl), "-t", str(args.threads),
            "-c", str(args.ctx), "--port", str(args.port),
            "--host", "127.0.0.1",
        ]
        print(f"[启动 llama-server] {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        if not wait_server_ready(base_url, timeout_sec=180):
            proc.terminate()
            raise SystemExit(f"llama-server 启动超时，查看日志: {log_p}")
        print("[llama-server] 已就绪", flush=True)
    else:
        if not wait_server_ready(base_url, timeout_sec=5):
            raise SystemExit(f"未检测到 127.0.0.1:{args.port} 的 llama-server，请先手动启动或传入 --launch_bin")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # 分批保存：每评完一题就把结果追加写入文件。这样即使任务中途被打断（例如内存不足），已完成的题目也不会丢失；
    # 重跑时读取已完成的部分，从断点继续。
    part_path = out_dir / f"{args.name}_predictions.partial.jsonl"
    done_ids = set()
    predictions = []
    if part_path.exists():
        for line in part_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                p = json.loads(line)
            except ValueError:
                continue
            predictions.append(p)
            done_ids.add(p["id"])
        if predictions:
            print(f"[断点续跑] 已完成 {len(predictions)} 题，继续评测剩余题目", flush=True)

    recs = [json.loads(l) for l in open(args.test_data, encoding="utf-8") if l.strip()]
    if args.max_test_samples > 0:
        recs = recs[: args.max_test_samples]
    recs = [r for r in recs if r.get("id", r.get("qid")) not in done_ids]

    sess = requests.Session()
    sess.trust_env = False  # 本机 127.0.0.1 直连，不走代理

    pred_tps_list = [p["decode_tps"] for p in predictions if p.get("decode_tps")]
    ttft_ms_list = [p["ttft_ms"] for p in predictions if p.get("ttft_ms")]
    e2e_ms_list = [p["gen_time_sec"] * 1000.0 for p in predictions]
    # 预填充速度（prompt tokens/s）在逐题记录里没有保存，续跑时无法恢复，只统计本次运行的部分
    prompt_tps_list = []

    partial_f = open(part_path, "a", encoding="utf-8")

    t_all0 = time.perf_counter()
    for idx, item in enumerate(recs, 1):
        user_content = train_mod.format_user_content(item, args.input_with_context)
        payload = {
            "messages": [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,          # 贪心解码
            "top_p": 1.0,
            "top_k": 0 if args.device_label else -1,
            "max_tokens": args.max_new_tokens,
            "cache_prompt": False,       # 关闭前缀缓存，保证每题 prefill 独立测量公平
            "stream": False,
        }
        t0 = time.perf_counter()
        r = sess.post(base_url + "/v1/chat/completions", json=payload, timeout=300)
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        r.raise_for_status()
        data = r.json()

        content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
        timings = data.get("timings") or {}
        usage = data.get("usage") or {}
        out_tokens = int(timings.get("predicted_n", usage.get("completion_tokens", 0)) or 0)
        prompt_ms = float(timings.get("prompt_ms", 0.0) or 0.0)
        pred_ms = float(timings.get("predicted_ms", 0.0) or 0.0)
        pred_tps = float(timings.get("predicted_per_second", 0.0) or 0.0)
        prompt_tps = float(timings.get("prompt_per_second", 0.0) or 0.0)

        truncated = (out_tokens >= args.max_new_tokens)
        final_part, has_tag = extract_final_from_model_output(content)
        sc = score_answer(final_part, item["target_short"], item.get("key_points", []))

        if pred_tps > 0:
            pred_tps_list.append(pred_tps)
        if prompt_tps > 0:
            prompt_tps_list.append(prompt_tps)
        if prompt_ms > 0:
            ttft_ms_list.append(prompt_ms)
        e2e_ms_list.append(e2e_ms)

        pred = {
            "id": item.get("id", item.get("qid", f"test_{idx}")),
            "question": item["question"],
            "gold_answer": item["target_short"],
            "raw_output": content,
            "extracted_answer": final_part,
            "has_final_tag": has_tag,
            "truncated": truncated,
            "output_tokens": out_tokens,
            "gen_time_sec": round(e2e_ms / 1000.0, 3),
            "ttft_ms": round(prompt_ms, 1),
            "decode_tps": round(pred_tps, 2),
            **sc,
        }
        predictions.append(pred)
        partial_f.write(json.dumps(pred, ensure_ascii=False) + "\n")
        partial_f.flush()

        if idx % 10 == 0 or idx == len(recs):
            mean_acc = 100.0 * sum(p["kp_soft_recall"] for p in predictions) / len(predictions)
            mean_t = sum(p["gen_time_sec"] for p in predictions) / len(predictions)
            print(f"  [{args.name}] 本次 {idx}/{len(recs)}，累计 {len(predictions)} 题，平均软覆盖率={mean_acc:.1f}%，平均端到端耗时={mean_t:.2f}s", flush=True)

    partial_f.close()
    # 全部评完后，结果按测试集的原始顺序整理（断点续跑时追加的顺序可能不同）
    order = {r.get("id", r.get("qid")): i for i, r in enumerate(json.loads(l) for l in open(args.test_data, encoding="utf-8") if l.strip())}
    predictions.sort(key=lambda p: order.get(p["id"], len(order)))
    part_path.unlink(missing_ok=True)

    proc_total_sec = time.perf_counter() - t_all0
    model_bytes = Path(args.model_file).stat().st_size if Path(args.model_file).exists() else 0
    n = len(predictions)
    num_vals = [p["num_recall"] for p in predictions if p["num_recall"] is not None]

    summary = {
        "name": args.name,
        "model_file": args.model_file,
        "device_label": args.device_label,
        "ngl": args.ngl if args.launch_bin else None,
        "model_size_mb": round(model_bytes / (1024 ** 2), 2),
        "num_samples": n,
        "max_new_tokens": args.max_new_tokens,
        "kp_hit_rate_pct": round(100.0 * sum(p["kp_hit_rate"] for p in predictions) / n, 2),
        "kp_soft_recall_pct": round(100.0 * sum(p["kp_soft_recall"] for p in predictions) / n, 2),
        "num_recall_pct": round(100.0 * sum(num_vals) / len(num_vals), 2) if num_vals else None,
        "bigram_f1": round(sum(p["bigram_f1"] for p in predictions) / n, 4),
        "has_final_tag_rate_pct": round(100.0 * sum(1 for p in predictions if p["has_final_tag"]) / n, 2),
        "truncated_rate_pct": round(100.0 * sum(1 for p in predictions if p["truncated"]) / n, 2),
        "avg_output_tokens": round(sum(p["output_tokens"] for p in predictions) / n, 1),
        "avg_gen_time_sec": round(sum(p["gen_time_sec"] for p in predictions) / n, 3),
        "avg_ttft_ms": round(sum(ttft_ms_list) / len(ttft_ms_list), 1) if ttft_ms_list else None,
        "avg_decode_tokens_per_sec": round(sum(pred_tps_list) / len(pred_tps_list), 2) if pred_tps_list else None,
        "avg_prefill_tokens_per_sec": round(sum(prompt_tps_list) / len(prompt_tps_list), 2) if prompt_tps_list else None,
        "total_eval_wall_sec": round(proc_total_sec, 1),
    }

    (out_dir / f"{args.name}_predictions.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in predictions) + "\n", encoding="utf-8"
    )
    (out_dir / f"{args.name}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[{args.name}] 量化评测汇总：")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if proc is not None:
        print("[llama-server] 评测完毕，关闭服务 ...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
