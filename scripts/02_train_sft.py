"""02_train_sft.py —— 用同一份超参数分别训练 M_sft（短答案）与 M1（思维链蒸馏）

运行示例（两组超参完全一致，只改 --mode 与 --out）：
  python scripts/02_train_sft.py --mode short --train_data data/generated/master_train.jsonl --val_data data/generated/master_val.jsonl --out outputs/lora_short_sft
  python scripts/02_train_sft.py --mode cot   --train_data data/generated/master_train.jsonl --val_data data/generated/master_val.jsonl --out outputs/lora_cot_sft
"""
import argparse
import inspect
import json
from pathlib import Path

from common import DEFAULT_BASE_MODEL, DEFAULT_SYSTEM_PROMPT


def format_user_content(rec: dict, input_with_context: bool) -> str:
    """构造 user 输入文本。训练与评测必须调用同一个函数，保证格式一致。"""
    if input_with_context:
        return f"【参考资料】\n{rec['context']}\n\n【问题】\n{rec['question']}"
    return rec["question"]


def encode_sft_record(rec: dict, field: str, tokenizer, system_prompt: str, max_len: int, input_with_context: bool) -> dict | None:
    """纯函数：把一条数据转成 input_ids / labels / attention_mask（不依赖 torch，可独立单测）。

    核心原理：
        prompt_ids = [system/user 消息与生成引导标签 <|im_start|>assistant\\n]
        target_ids = [答案正文 token ..., eos]
        labels     = [-100] * len(prompt_ids) + target_ids
        PyTorch 交叉熵损失约定 ignore_index = -100，因此前半截 prompt 不产生梯度，只学答案部分。
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": format_user_content(rec, input_with_context)},
    ]
    prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    target_text = rec[field]
    target_ids = tokenizer.encode(target_text, add_special_tokens=False) + [tokenizer.eos_token_id]
    input_ids = list(prompt_ids) + list(target_ids)
    if len(input_ids) > max_len:
        return None  # 超长直接丢弃，不截断答案末尾
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + list(target_ids),
        "target_token_len": len(target_ids),
        "length": len(input_ids),  # 整条样本 token 总长，供 Trainer 的 group_by_length 分组使用
    }


def pad_batch_lists(batch: list, pad_id: int) -> dict:
    """纯 Python 列表右补齐逻辑（便于无 torch 环境做单测）。"""
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        pad = maxlen - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        attn.append(b["attention_mask"] + [0] * pad)
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


def filter_training_args(targs_cls, kwargs: dict) -> dict:
    """兼容不同 transformers 版本的参数名差异（如 evaluation_strategy -> eval_strategy）。"""
    sig = inspect.signature(targs_cls.__init__).parameters
    if "eval_strategy" in sig and "evaluation_strategy" in kwargs:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    elif "evaluation_strategy" in sig and "eval_strategy" in kwargs:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return {k: v for k, v in kwargs.items() if k in sig}


def main():
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["short", "cot"], required=True, help="short=普通短答案(M_sft)；cot=思维链蒸馏(M1)")
    ap.add_argument("--model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--train_data", required=True)
    ap.add_argument("--val_data", default="")
    ap.add_argument("--out", required=True, help="LoRA 适配器保存目录")
    ap.add_argument("--system_prompt", default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--input_with_context", action="store_true")
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=2, help="微批大小（默认 2，实测 6GB 显存下峰值显存 ~2.6GB 且比 1 快 20%+）")
    ap.add_argument("--grad_accum", type=int, default=8, help="梯度累积步数（默认 8，配合 batch_size=2 有效批量=16）")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    field = "target_short" if args.mode == "short" else "target_cot"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def load_encoded(path: str):
        if not path or not Path(path).exists():
            return [], 0, 0.0
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        encoded = []
        t_lens = []
        for r in recs:
            e = encode_sft_record(r, field, tokenizer, args.system_prompt, args.max_length, args.input_with_context)
            if e is not None:
                encoded.append(e)
                t_lens.append(e["target_token_len"])
        avg_t = sum(t_lens) / len(t_lens) if t_lens else 0.0
        return encoded, len(recs) - len(encoded), avg_t

    train_items, train_dropped, avg_train_target_tokens = load_encoded(args.train_data)
    val_items, val_dropped, _ = load_encoded(args.val_data)

    print(f"[数据加载] mode={args.mode} 字段={field} | 训练有效 {len(train_items)}（超长丢弃 {train_dropped}）, "
          f"验证有效 {len(val_items)}（丢弃 {val_dropped}）, 训练目标平均 {avg_train_target_tokens:.1f} token")
    if not train_items:
        raise SystemExit("有效训练样本为 0，请检查数据文件或 max_length 设置！")

    class SFTCollator:
        def __call__(self, features):
            padded = pad_batch_lists(features, pad_id)
            return {
                "input_ids": torch.tensor(padded["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(padded["attention_mask"], dtype=torch.long),
                "labels": torch.tensor(padded["labels"], dtype=torch.long),
            }

    # 抽查第一条样本：把参与 Loss 的 token 解码出来肉眼确认“只学了答案，没学问题”
    sample_labels = [t for t in train_items[0]["labels"] if t != -100]
    print("【自检】第一条样本参与 Loss 的内容预览：", tokenizer.decode(sample_labels[:40], skip_special_tokens=False), "...")

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    dtype_kw = {"dtype": torch.bfloat16}
    if "dtype" not in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters:
        dtype_kw = {"torch_dtype": torch.bfloat16}

    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb_cfg, device_map="auto", attn_implementation="sdpa", **dtype_kw
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    has_val = len(val_items) > 0
    targs_kw = dict(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        # 评估批量与训练批量一致：Trainer 默认 eval_batch=8，在 6GB 显卡上验证时峰值显存会超过 8GB
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        gradient_checkpointing=True,
        # 按长度把相近的样本分到同一批，减少右补齐带来的无效计算（不改变每条样本被看到的次数）
        group_by_length=True,
        length_column_name="length",
        optim="paged_adamw_8bit",
        max_grad_norm=1.0,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch" if has_val else "no",
        save_only_model=True,
        load_best_model_at_end=has_val,
        metric_for_best_model="eval_loss" if has_val else None,
        greater_is_better=False if has_val else None,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
    )
    targs = TrainingArguments(**filter_training_args(TrainingArguments, targs_kw))

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=Dataset.from_list(train_items),
        eval_dataset=Dataset.from_list(val_items) if has_val else None,
        data_collator=SFTCollator(),
    )
    model.train()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    peak_gpu_mem_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    # 若开启 load_best_model_at_end，此时内存中已是验证集最优模型
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    summary = {
        "mode": args.mode,
        "field": field,
        "base_model": args.model,
        "train_samples_used": len(train_items),
        "train_samples_dropped_too_long": train_dropped,
        "val_samples_used": len(val_items),
        "avg_target_tokens": round(avg_train_target_tokens, 1),
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "grad_accum": args.grad_accum,
        "train_batch_size": args.batch_size,
        "seed": args.seed,
        "train_runtime_sec": round(float(result.metrics.get("train_runtime", 0.0)), 2),
        "peak_gpu_mem_gb": peak_gpu_mem_gb,
        "global_train_steps": int(trainer.state.global_step),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "log_history": trainer.state.log_history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"训练完成！LoRA 适配器已保存到: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
