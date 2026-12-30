"""04_merge_lora.py —— 把训练好的 LoRA 干净地合并进 FP16 基座，导出完整模型（供 GGUF 量化用）

为什么用纯 CPU + FP16 基座合并？
  1. 不把 LoRA 合并到 4bit 量化权重里（避免二次舍入误差）；
  2. 合并发生在 CPU 内存中，不占用 6GB 显卡显存；
  3. 1.5B/3B 模型 FP16 只占约 3～7GB 内存（不要在 16GB 内存机器上合并 7B FP16）。

运行示例：
  python scripts/04_merge_lora.py --base Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/lora_cot_sft --out outputs/merged_cot_fp16
"""
import argparse
import inspect
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from common import DEFAULT_BASE_MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype_kw = {"dtype": torch.float16}
    if "dtype" not in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters:
        dtype_kw = {"torch_dtype": torch.float16}

    print(f"在 CPU 上以 FP16 加载基座 {args.base} ...")
    base = AutoModelForCausalLM.from_pretrained(args.base, device_map="cpu", **dtype_kw)
    print(f"加载 LoRA 适配器 {args.adapter} 并合并 ...")
    model = PeftModel.from_pretrained(base, args.adapter)
    merged = model.merge_and_unload()

    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer.save_pretrained(str(out_dir))

    size_gb = sum(p.stat().st_size for p in out_dir.glob("*.safetensors")) / (1024 ** 3)
    print(f"合并完成！目录: {out_dir.resolve()}，权重文件总大小约 {size_gb:.2f} GB")


if __name__ == "__main__":
    main()
