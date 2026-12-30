# 实跑状态：C｜2026-12-29 离线环境缺少依赖库或 OPENAI_API_KEY，脚本自我保护跳过核心演示（退出码 0，py_compile 通过；[缺少依赖] No module named 'torch' / 请先安装：pip install torch tran）
"""DeepSpeed ZeRO-1/2/3 多卡训练完整启动模板（配套第 21.6 节多卡微调）。

对应章节：第 21 章（21.6 训练实操与多卡扩展）
核对日期：2026-12-29
下次复核：2027-06-30

依赖安装（需 Linux + NVIDIA GPU + CUDA 环境）：
    pip install torch transformers peft accelerate deepspeed
缺依赖或无 CUDA 时打印清晰提示并以退出码 0 结束（不会抛裸栈报错）。

启动示例（4 卡 ZeRO-2）：
    torchrun --nproc_per_node=4 ch21/extra_deepspeed_zero.py --zero-stage 2 --data train.jsonl --model Qwen/Qwen2.5-7B-Instruct

ZeRO 阶段与显存切分口径（回顾理论）：
- Stage 1：切分优化器状态（Adam m/v 及 master weight），梯度仍各卡全量复制；
- Stage 2：切分优化器状态 + 梯度，前反向需临时 all-gather 参数，通信量高于 Stage 1；
- Stage 3：优化器状态 + 梯度 + 模型参数全部切分，每张卡只常驻 1/N 的参数分片，前反向按需 all-gather。
- 只切优化器状态省的是 fp32 m/v（及 fp32 master）显存；14GB 模型光权重的占用不会被 ZeRO-1 消除。
"""

import argparse
import json
import os
import sys

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as e:
    print(f"[缺少依赖] {e}")
    print("请先安装：pip install torch transformers peft accelerate deepspeed（多卡需 Linux + NVIDIA GPU）")
    sys.exit(0)


def build_deepspeed_config(stage: int, micro_batch: int, grad_accum: int) -> dict:
    zero_opts = {"stage": stage}
    if stage in (2, 3):
        zero_opts["contiguous_gradients"] = True
        zero_opts["overlap_comm"] = True
        zero_opts["reduce_bucket_size"] = 5e8
        zero_opts["allgather_bucket_size"] = 5e8
    if stage == 3:
        zero_opts["stage3_param_persistence_threshold"] = "auto"
        zero_opts["stage3_max_live_parameters"] = 1e9
        zero_opts["stage3_max_reuse_distance"] = 1e9
    return {
        "train_micro_batch_size_per_gpu": micro_batch,
        "gradient_accumulation_steps": grad_accum,
        "zero_optimization": zero_opts,
        "bf16": {"enabled": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())},
        "fp16": {
            "enabled": not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
            "initial_scale_power": 16,
            "loss_scale_window": 1000,
        },
        "optimizer": {
            "type": "Adam",
            "params": {"lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0},
        },
    }


class JsonlSFTDataset(Dataset):
    """读 {"prompt": ..., "response": ...} 的 JSONL，completion-only loss：prompt 段 labels 置 -100。"""

    def __init__(self, path: str, tokenizer, max_len: int = 1024):
        self.items = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                prompt_ids = tokenizer(obj["prompt"], add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
                full_ids = tokenizer(obj["prompt"] + obj["response"], add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
                if len(prompt_ids) >= len(full_ids):
                    continue
                labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
                self.items.append((full_ids, labels))
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        ids, labels = self.items[idx]
        return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}

    def collate(self, batch: list[dict]) -> dict:
        width = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            pad = width - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            attn.append(b["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="模型标签或本地目录")
    ap.add_argument("--data", default="train.jsonl", help="含 prompt/response 字段的 JSONL")
    ap.add_argument("--zero-stage", type=int, default=2, choices=[1, 2, 3])
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("[无可用 CUDA GPU] DeepSpeed 多卡训练需要 NVIDIA GPU 与 Linux 环境；本机检查通过即退出。")
        sys.exit(0)
    try:
        import deepspeed
    except ImportError as e:
        print(f"[缺少 deepspeed] {e}；请执行 pip install deepspeed 后重试。")
        sys.exit(0)

    if not os.path.isfile(args.data):
        print(f"[数据文件不存在] {args.data}；请准备 JSONL（每行含 prompt、response）后重试。")
        sys.exit(0)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    ds_cfg = build_deepspeed_config(args.zero_stage, args.micro_batch, args.grad_accum)
    ds_cfg["optimizer"]["params"]["lr"] = args.lr

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.config.use_cache = False

    ds_model, optimizer, _, _ = deepspeed.initialize(
        model=model, model_parameters=model.parameters(), config=ds_cfg
    )
    dataset = JsonlSFTDataset(args.data, tokenizer, args.max_len)
    sampler = torch.utils.data.distributed.DistributedSampler(dataset)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.micro_batch, sampler=sampler, collate_fn=dataset.collate)

    ds_model.train()
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        for batch in loader:
            batch = {k: v.to(ds_model.device) for k, v in batch.items()}
            out = ds_model(**batch)
            # 全卡标签全为 -100 时 loss 为 NaN，跳过该 batch
            if not torch.isnan(out.loss):
                ds_model.backward(out.loss)
                ds_model.step()
        if local_rank == 0:
            print(f"Epoch {epoch + 1}/{args.epochs} finished (ZeRO-{args.zero_stage}).")
    ds_model.save_16bit_model("./ds_zero_checkpoint")


if __name__ == "__main__":
    main()
