# 实跑状态：C｜2026-12-29 离线环境缺少依赖库或 OPENAI_API_KEY，脚本自我保护跳过核心演示（退出码 0，py_compile 通过；[缺少依赖] No module named 'torch' / 请先执行：pip install torch tran）
"""完整 QLoRA SFT 训练脚本（PEFT + transformers Trainer，completion-only loss）。

对应章节：第 20 章（20.2、20.3、20.4）
核对日期：2026-12-29
下次复核：2027-06-30

依赖安装（建议在独立虚拟环境中）：
    pip install "torch>=2.2" "transformers>=4.43" "peft>=0.11" "accelerate>=0.30" datasets bitsandbytes
说明：bitsandbytes 4bit 量化加载通常需要 NVIDIA GPU（Linux 支持最完整；Windows 需可用的 bitsandbytes 版本或 WSL2）。
若改用 TRL 现成 SFTTrainer（trl>=0.12）：可传 SFTConfig(assistant_only_loss=True) 配合带 {% generation %} 标记的
对话模板自动只计算 assistant 段 loss，或用 completion_only_loss=True 处理 prompt-completion 数据集。
本脚本显式写出 input_ids 与 labels 的拼接与 -100 掩码，便于看清“只对回答计算交叉熵”的底层机制。

输入 JSONL 支持两种格式（二选一，训练集内保持统一）：
  1) Alpaca: {"instruction": "...", "input": "可选材料原文", "output": "标准回答"}
  2) messages: {"messages": [{"role":"user","content":"..."},{"role":"assistant","content":"..."}, ...]}
先用 `python -X utf8 extra_sft_data_clean.py --input raw.jsonl --out clean.jsonl` 做脱敏、去重与去污染。

运行示例：
    python -X utf8 extra_qlora_sft.py --model 你的基座模型路径或名称 --data clean.jsonl --eval-data valid.jsonl --output ./qlora-adapter
复现提示：示例默认模型名 Qwen/Qwen2.5-7B-Instruct 为原书演示标签，请以官方模型仓库当期标签或本地路径替换。
缺依赖时打印安装说明并以退出码 0 结束，便于自动化环境安全跳过。
"""

import argparse
import json
import math
import sys
from pathlib import Path

try:
    import torch
    from torch.utils.data import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )
except ImportError as e:
    print(f"[缺少依赖] {e}")
    print("请先执行：pip install torch transformers peft accelerate datasets bitsandbytes")
    sys.exit(0)


def read_samples(path: str) -> list[dict]:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "messages" in obj:
                msgs = obj["messages"]
                if not msgs or msgs[-1]["role"] != "assistant":
                    raise ValueError(f"{path}:{lineno} messages 最后一条必须是 assistant")
                samples.append({"messages": msgs})
            else:
                user_text = obj["instruction"] if not obj.get("input") else f"{obj['instruction']}\n\n材料：\n{obj['input']}"
                samples.append({"messages": [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": obj["output"]},
                ]})
    return samples


class CompletionOnlyDataset(Dataset):
    """把对话编码为 input_ids，并把 prompt 段与补齐位的 labels 设为 -100。"""

    def __init__(self, samples: list[dict], tokenizer, max_len: int):
        self.items = []
        self.pad_id = tokenizer.pad_token_id
        for s in samples:
            msgs = s["messages"]
            # prompt 文本只含前缀（user 等），add_generation_prompt=True 让模板停在 assistant 起始处
            prompt_text = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            # 确保 full_text 以 prompt_text 开头；若 chat template 有尾部额外空白差异，做边界回退
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
            if full_ids[: len(prompt_ids)] == prompt_ids:
                cut = len(prompt_ids)
            else:
                cut = 0
            answer_ids = full_ids[cut:]
            if not answer_ids:
                continue
            ids = (prompt_ids + answer_ids)[:max_len]
            labels = ([-100] * len(prompt_ids) + answer_ids)[:max_len]
            # 若整段回答都被截断掉则跳过，避免 labels 全为 -100 导致 NaN loss
            if all(v == -100 for v in labels):
                continue
            self.items.append({"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]

    def collate_fn(self, batch: list[dict]) -> dict:
        maxlen = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            pad_n = maxlen - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [self.pad_id] * pad_n)
            labels.append(b["labels"] + [-100] * pad_n)
            attn.append(b["attention_mask"] + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QLoRA SFT（completion-only loss + paged AdamW 8bit）")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="基座模型路径或仓库标签")
    p.add_argument("--data", required=True, help="训练集 JSONL 路径")
    p.add_argument("--eval-data", default="", help="独立验证集 JSONL 路径（建议 10%~20% 留出）")
    p.add_argument("--output", default="./qlora-adapter", help="适配器保存目录")
    p.add_argument("--r", type=int, default=16, help="LoRA 秩 r")
    p.add_argument("--alpha", type=int, default=32, help="lora_alpha（缩放因子为 alpha/r）")
    p.add_argument("--dropout", type=float, default=0.05, help="lora_dropout")
    p.add_argument("--target-modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"],
                   help="目标线性层，可加 gate_proj up_proj down_proj")
    p.add_argument("--lr", type=float, default=1e-4, help="学习率（LoRA 常见 1e-4~2e-4，保守可从 2e-5 起）")
    p.add_argument("--epochs", type=float, default=2.0, help="训练轮数（小数据 2~5 轮并看验证 loss 早停）")
    p.add_argument("--batch-size", type=int, default=1, help="单卡微批 per_device_train_batch_size")
    p.add_argument("--grad-accum", type=int, default=4, help="梯度累积步数 gradient_accumulation_steps")
    p.add_argument("--max-len", type=int, default=1024, help="最大序列长度")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not Path(args.data).is_file():
        print(f"[文件不存在] 训练数据 {args.data} 不存在。请先准备 JSONL 数据（可参考 extra_sft_data_clean.py）。")
        sys.exit(0)
    if not torch.cuda.is_available():
        print("[提示] 未检测到可用 CUDA GPU。QLoRA 4-bit 训练需要 NVIDIA GPU；脚本已完成参数解析与数据检查。")
        sys.exit(0)

    bf16_ok = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float16
    print(f"计算精度: {'bf16' if bf16_ok else 'fp16'}（bf16 动态范围更大更稳）")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,   # 双重量化：对量化常数再量化省显存
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb_config, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=args.target_modules,
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_samples = read_samples(args.data)
    train_ds = CompletionOnlyDataset(train_samples, tokenizer, args.max_len)
    eval_ds = None
    if args.eval_data and Path(args.eval_data).is_file():
        eval_ds = CompletionOnlyDataset(read_samples(args.eval_data), tokenizer, args.max_len)
    print(f"有效训练样本: {len(train_ds)}" + (f"，验证样本: {len(eval_ds)}" if eval_ds else "（未提供验证集）"))
    if len(train_ds) == 0:
        print("[终止] 有效训练样本为 0，请检查 max_len 或数据内容。")
        sys.exit(0)

    targs = TrainingArguments(
        output_dir=args.output + "-ckpt",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=bf16_ok,
        fp16=not bf16_ok,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        eval_strategy="epoch" if eval_ds is not None else "no",
        save_strategy="epoch",
        load_best_model_at_end=eval_ds is not None,
        metric_for_best_model="loss" if eval_ds is not None else None,
        greater_is_better=False if eval_ds is not None else None,
        logging_steps=5,
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=train_ds.collate_fn,
    )
    trainer.train()
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"LoRA 适配器已保存到 {args.output}（合并部署或推理加载见 20.1 与 23.2 节）")


if __name__ == "__main__":
    main()
