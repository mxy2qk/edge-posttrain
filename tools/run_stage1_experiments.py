#!/usr/bin/env python3
"""run_stage1_experiments.py —— 一键跑完阶段一正式实验矩阵并自动出对比表与插图

自动执行（所有超参对两组模型严格一致，仅 --mode 与 --out 不同）：
  1. 训练 M_sft（mode=short，只学最终答案）
  2. 训练 M1   （mode=cot，学思维链+最终答案）
  3. 评测 M0_zero（基座零样本）、M_sft、M1；可选 --with_fewshot 测 M0_fewshot
  4. 汇总 results/formal_v1/summary_table.csv + 生成 figures/ 下的训练曲线、主对比柱状图、时延-精度散点图与论文表格草稿

用法（在 edge-posttrain 目录下，激活 .venv 后用 python 运行）：
    python tools/run_stage1_experiments.py \
        --data_dir data/generated_official_v1 \
        --epochs 3 --max_length 768 \
        --results_dir results/formal_v1 --out_root outputs/formal_v1 --figures_dir figures/formal_v1

支持 --only_train 或 --only_eval 分步执行；某个模型若已有完整输出，加 --resume 会自动跳过已完成项。
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
if not Path(PY).exists():
    PY = sys.executable


def run_step(cmd: list[str], log_path: Path, title: str) -> bool:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*70}\n[开始] {title}\n命令: {' '.join(cmd)}\n日志: {log_path}\n{'='*70}", flush=True)
    t0 = time.time()
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n\n=== {title} 开始于 {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            lf.flush()
        proc.wait()
    dt = time.time() - t0
    print(f"[结束] {title} 退出码={proc.returncode} 耗时={dt/60:.1f} 分钟", flush=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== {title} 结束退出码={proc.returncode} 耗时={dt:.1f}s ===\n")
    return proc.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/generated_official_v1")
    ap.add_argument("--base", default="../models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out_root", default="outputs/formal_v1")
    ap.add_argument("--results_dir", default="results/formal_v1")
    ap.add_argument("--figures_dir", default="figures/formal_v1")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_length", type=int, default=768, help="默认 768（实测 CoT 平均 ~340 token，超长直接丢弃不截尾）")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--only_train", action="store_true")
    ap.add_argument("--only_eval", action="store_true")
    ap.add_argument("--resume", action="store_true", help="跳过已有完整 train_summary.json / summary.json 的项")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    train_f = data_dir / "master_train.jsonl"
    val_f = data_dir / "master_val.jsonl"
    test_f = data_dir / "master_test.jsonl"
    for f in (train_f, test_f):
        if not f.exists():
            raise SystemExit(f"缺少数据文件: {f}（请先用 01 脚本生成正式数据）")

    out_root = Path(args.out_root)
    res_dir = Path(args.results_dir)
    fig_dir = Path(args.figures_dir)
    logs_dir = out_root / "logs"

    runs = [("short", "lora_short_sft", "M_sft"), ("cot", "lora_cot_sft", "M1")]

    if not args.only_eval:
        for mode, folder, label in runs:
            out_dir = out_root / folder
            if args.resume and (out_dir / "train_summary.json").exists():
                print(f"[跳过训练] {label} 已有 train_summary.json")
                continue
            cmd = [
                PY, "-B", "-u", "scripts/02_train_sft.py",
                "--mode", mode,
                "--model", args.base,
                "--train_data", str(train_f),
                "--val_data", str(val_f) if val_f.exists() else "",
                "--out", str(out_dir),
                "--epochs", str(args.epochs),
                "--lr", str(args.lr),
                "--max_length", str(args.max_length),
                "--lora_r", str(args.lora_r),
                "--batch_size", str(args.batch_size),
                "--grad_accum", str(args.grad_accum),
                "--seed", "42",
            ]
            ok = run_step(cmd, logs_dir / f"train_{label}.log", f"训练 {label} (mode={mode})")
            if not ok:
                raise SystemExit(f"{label} 训练失败，停止后续步骤。请查看日志: {logs_dir / f'train_{label}.log'}")

    if not args.only_train:
        eval_jobs = [
            ("M0_zero", ["--base", args.base]),
            ("M_sft", ["--base", args.base, "--adapter", str(out_root / "lora_short_sft")]),
            ("M1", ["--base", args.base, "--adapter", str(out_root / "lora_cot_sft")]),
        ]
        for name, extra in eval_jobs:
            sfile = res_dir / f"{name}_summary.json"
            if args.resume and sfile.exists():
                print(f"[跳过评测] {name} 已有 summary")
                continue
            cmd = [
                PY, "-B", "-u", "scripts/03_eval_sft.py",
                "--name", name,
                "--test_data", str(test_f),
                "--out_dir", str(res_dir),
                "--max_new_tokens", str(args.max_new_tokens),
            ] + extra
            ok = run_step(cmd, logs_dir / f"eval_{name}.log", f"评测 {name}")
            if not ok:
                print(f"【警告】{name} 评测失败，请查看 {logs_dir / f'eval_{name}.log'}")

        # 汇总与绘图
        names = [n for n, _ in eval_jobs]
        run_step(
            [PY, "-B", "scripts/05_collect_results.py", "--results_dir", str(res_dir), "--order"] + names,
            logs_dir / "collect_results.log",
            "汇总对比表 (05)",
        )
        run_step(
            [
                PY, "-B", "tools/plot_figures.py",
                "--train_runs", f"M_sft={out_root / 'lora_short_sft'}", f"M1={out_root / 'lora_cot_sft'}",
                "--results_dir", str(res_dir),
                "--order"] + names + ["--out_dir", str(fig_dir),
            ],
            logs_dir / "plot_figures.log",
            "绘制论文插图与 Markdown 表格草稿",
        )

    print("\n>>> 阶段一实验编排全部执行完毕！请检查上方汇总表与 figures 目录中的结果。")


if __name__ == "__main__":
    main()
