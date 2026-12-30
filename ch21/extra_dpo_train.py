# 实跑状态：C｜2026-12-29 离线环境缺少依赖库或 OPENAI_API_KEY，脚本自我保护跳过核心演示（退出码 0，py_compile 通过；[缺少依赖] No module named 'torch' / 请先执行：pip install torch trl ）
"""完整 DPO 偏好优化训练脚本（TRL DPOTrainer，支持 LoRA 与 4-bit 加载）。

对应章节：第 21 章（21.2 DPO 与顺序关系、21.3 奖励模型局限）
核对日期：2026-12-29
下次复核：2027-06-30

依赖安装：
    pip install "torch>=2.2" "trl>=0.12" "transformers>=4.43" "peft>=0.11" "accelerate>=0.30" datasets
    # 如需 --load-in-4bit 再安装：bitsandbytes（NVIDIA GPU）
顺序与口径提醒：
1. 顺序必须是先领域 SFT 再 DPO。--model 应指向已经完成 SFT 的模型（若是合并后的 SFT 权重直接填入；
   若是 SFT LoRA 适配器目录，可加 --sft-adapter 路径先合并再加载，或用 peft.AutoPeftModelForCausalLM）。
2. 数据格式为 JSONL，每行包含 prompt、chosen、rejected 三个字段（字符串或 conversational 列表均可），
   脚本统一转成 messages 对话格式让 DPOTrainer 自动应用 chat template，避免裸文本拼接导致角色标记错位。
3. PEFT LoRA 模式下不显式复制 ref_model：TRL DPOTrainer 在 model 为 PeftModel 且未传 ref_model 时，
   会在计算参考模型概率时用 disable_adapter() 上下文复用同一基座权重，省去一整份参考模型显存。
   全参数训练时必须传 ref_model（脚本在非 LoRA 且未指定 --load-in-4bit 时自动加载一份冻结 ref_model）。

运行示例（在已完成 SFT 的模型基础上）：
    python -X utf8 extra_dpo_train.py --model 你的SFT模型路径 --data clean_prefs.jsonl --output ./dpo-out --use-lora
缺依赖时打印安装说明并以退出码 0 结束。
"""

import argparse
import json
import sys
from pathlib import Path

try:
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer
    try:
        from peft import LoraConfig
    except ImportError:
        LoraConfig = None
except ImportError as e:
    print(f"[缺少依赖] {e}")
    print("请先执行：pip install torch trl transformers peft accelerate datasets")
    sys.exit(0)


def load_preference_dataset(path: str) -> Dataset:
    records = {"prompt": [], "chosen": [], "rejected": []}
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            p, c, r = obj.get("prompt"), obj.get("chosen"), obj.get("rejected")
            if p is None or c is None or r is None:
                raise ValueError(f"{path}:{lineno} 缺少 prompt/chosen/rejected 字段")
            # 纯字符串转 messages 对话格式，确保 DPOTrainer 走 chat template
            p_msgs = p if isinstance(p, list) else [{"role": "user", "content": str(p)}]
            if isinstance(c, list) and isinstance(r, list):
                c_msgs, r_msgs = c, r
            else:
                c_msgs = [{"role": "assistant", "content": str(c)}]
                r_msgs = [{"role": "assistant", "content": str(r)}]
            # 校验偏好明确、非泄漏的简单防线（完整清洗见 extra_preference_audit.py）
            c_txt = c_msgs[-1].get("content", "").strip()
            r_txt = r_msgs[-1].get("content", "").strip()
            if not c_txt or not r_txt or c_txt == r_txt:
                continue
            records["prompt"].append(p_msgs)
            records["chosen"].append(c_msgs)
            records["rejected"].append(r_msgs)
    return Dataset.from_dict(records)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DPO 偏好优化训练")
    p.add_argument("--model", required=True, help="已完成 SFT 的模型路径或标签（先 SFT 后 DPO）")
    p.add_argument("--data", required=True, help="偏好对 JSONL（prompt/chosen/rejected）")
    p.add_argument("--output", default="./dpo-out", help="输出目录")
    p.add_argument("--use-lora", action="store_true", help="使用 LoRA（推荐，省显存且自动用禁用适配器当参考模型）")
    p.add_argument("--load-in-4bit", action="store_true", help="4-bit NF4 加载基座（QLoRA-DPO）")
    p.add_argument("--beta", type=float, default=0.1, help="DPO beta，越大越保守不偏离参考模型，常见 0.1~0.5")
    p.add_argument("--lr", type=float, default=5e-6, help="学习率：LoRA-DPO 常用 1e-6~5e-6；全参 DPO 常用 5e-7")
    p.add_argument("--epochs", type=float, default=1.0, help="训练轮数，偏好对齐容易过拟合不宜多轮")
    p.add_argument("--batch-size", type=int, default=1, help="单卡微批")
    p.add_argument("--grad-accum", type=int, default=2, help="梯度累积步数")
    p.add_argument("--max-length", type=int, default=1024, help="max_length")
    p.add_argument("--max-prompt-length", type=int, default=512, help="max_prompt_length")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not Path(args.data).is_file():
        print(f"[文件不存在] 偏好数据 {args.data} 不存在。可先运行 extra_preference_audit.py 清洗数据。")
        sys.exit(0)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs = {}
    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if args.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)

    peft_config = None
    ref_model = None
    if args.use_lora:
        if LoraConfig is None:
            print("[缺少依赖] 未安装 peft，无法使用 --use-lora。请执行 pip install peft")
            sys.exit(0)
        peft_config = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
    elif not args.load_in_4bit:
        # 非 PEFT 时必须显式提供冻结参考模型；4-bit 非 LoRA 模式 DPOTrainer 不支持直接 reference-free 时请配合 --use-lora
        ref_model = AutoModelForCausalLM.from_pretrained(args.model)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
    else:
        print("[参数提示] --load-in-4bit 未配合 --use-lora 时，部分 TRL 版本需要 ref_model 或不允许量化参考模型，建议加上 --use-lora。")
        sys.exit(0)

    ds = load_preference_dataset(args.data)
    if len(ds) == 0:
        print("[终止] 清洗后偏好对数量为 0，请检查数据（chosen 与 rejected 不能相同）。")
        sys.exit(0)
    print(f"有效偏好对: {len(ds)} 对")

    dpo_args = DPOConfig(
        output_dir=args.output,
        beta=args.beta,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        bf16=compute_dtype == torch.bfloat16,
        fp16=compute_dtype == torch.float16 and torch.cuda.is_available(),
        gradient_checkpointing=True,
        remove_unused_columns=False,
        logging_steps=5,
        report_to="none",
    )
    # 新版 TRL 参数名为 processing_class，兼容旧版 tokenizer 参数名
    import inspect
    sig = inspect.signature(DPOTrainer.__init__)
    tok_kw = {"processing_class": tokenizer} if "processing_class" in sig.parameters else {"tokenizer": tokenizer}

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=dpo_args,
        train_dataset=ds,
        peft_config=peft_config,
        **tok_kw,
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"DPO 权重已保存到 {args.output}。上线前请按 20.4 / 21.4 节跑回归集与安全护栏测试。")


if __name__ == "__main__":
    main()
