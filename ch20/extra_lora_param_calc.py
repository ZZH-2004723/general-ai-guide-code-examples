# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""LoRA 参数量与 QLoRA 训练显存估算脚本（纯 Python，无需 GPU 或第三方依赖）。

对应章节：第 20 章（20.1、20.3）
核对日期：2026-12-29
下次复核：2027-06-30

运行方式：
    python -X utf8 extra_lora_param_calc.py

说明：
1. 核心公式：W = W_0 + dW = W_0 + (alpha / r) * B * A（正文写作 ΔW）。
   单个形状为 (out_dim, in_dim) 的线性层挂 LoRA，可训练参数为 r * (in_dim + out_dim)。
2. 训练显存估算口径（量级估算，不含极端框架碎片）：
   - 冻结基座权重（QLoRA 4bit NF4）：每参数约 0.5 字节 + 分组 scale 常数约 0.56 字节；
   - LoRA 可训练参数：BF16 权重 2 字节 + BF16/FP32 梯度 2~4 字节 + AdamW 两份 FP32 动量 8 字节
     （若优化器保留 FP32 主权重再加 4 字节，合计按 16 字节/可训练参数保守估算）；
   - 激活与 KV/临时缓冲：与 batch、序列长度、层数、hidden_size 及是否开启梯度检查点相关，
     开启梯度检查点后按经验量级给区间；CUDA context 与推理/训练临时缓冲另加约 1~2 GiB。
"""

import json


def lora_linear_params(in_dim: int, out_dim: int, r: int) -> dict:
    lora_n = r * (in_dim + out_dim)
    full_n = in_dim * out_dim
    return {
        "full_params": full_n,
        "lora_params": lora_n,
        "ratio_pct": lora_n / full_n * 100.0,
    }


def model_target_shapes(n_layers: int, hidden: int, inter: int, preset: str) -> list[tuple[str, int, int]]:
    """返回需要挂 LoRA 的目标矩阵列表：[(名称, in_dim, out_dim), ...]（单个标准层内）。"""
    attn = [("q_proj", hidden, hidden), ("k_proj", hidden, hidden),
            ("v_proj", hidden, hidden), ("o_proj", hidden, hidden)]
    # 注意：GQA 模型的 k/v_proj 的 out_dim 是 n_kv_heads * head_dim，这里按 MHA 或等效维度估算，
    # 若已知 kv 维度可用 n_kv_ratio 折算（下方参数单独给出更精确函数）。
    mlp = [("gate_proj", hidden, inter), ("up_proj", hidden, inter), ("down_proj", inter, hidden)]
    if preset == "qv":
        return attn[0:1] + attn[2:3]
    if preset == "qkvo":
        return attn
    if preset == "all-linear":
        return attn + mlp
    raise ValueError(f"未知 preset: {preset}")


def target_shapes_gqa(n_layers: int, hidden: int, kv_dim: int, inter: int, preset: str):
    attn = [("q_proj", hidden, hidden), ("k_proj", hidden, kv_dim),
            ("v_proj", hidden, kv_dim), ("o_proj", hidden, hidden)]
    mlp = [("gate_proj", hidden, inter), ("up_proj", hidden, inter), ("down_proj", inter, hidden)]
    if preset == "qv":
        sel = [attn[0], attn[2]]
    elif preset == "qkvo":
        sel = attn
    elif preset == "all-linear":
        sel = attn + mlp
    else:
        raise ValueError(preset)
    return sel * n_layers


def estimate_qlora_vram_gib(total_params_b: float, trainable_params: int,
                            act_gib_low: float, act_gib_high: float,
                            trainable_bytes: int = 16) -> dict:
    frozen_gib = total_params_b * 1e9 * 0.56 / (1024 ** 3)
    train_state_gib = trainable_params * trainable_bytes / (1024 ** 3)
    # CUDA context 与 cuBLAS/cuDNN 工作区固定预留约 1.5 GiB
    ctx_gib = 1.5
    base_gib = frozen_gib + train_state_gib + ctx_gib
    return {
        "frozen_4bit_gib": round(frozen_gib, 2),
        "lora_optimizer_grad_gib": round(train_state_gib, 3),
        "fixed_context_gib": ctx_gib,
        "total_range_gib": [round(base_gib + act_gib_low, 1), round(base_gib + act_gib_high, 1)],
    }


def main() -> None:
    print("== 1. 单个 4096x4096 矩阵的 LoRA 参数量（r=16 缩放 alpha/r） ==")
    for r, alpha in [(8, 16), (16, 32), (32, 64), (64, 128)]:
        d = lora_linear_params(4096, 4096, r)
        print(f"r={r:2d}, alpha={alpha:3d}, alpha/r={alpha/r:.2f}: "
              f"原矩阵 {d['full_params']:,} 参数, LoRA {d['lora_params']:,} 参数 ({d['ratio_pct']:.3f}%)")

    print("\n== 2. 典型模型 QLoRA 可训练参数占比与总显存估算（bf16 计算 + AdamW 8bit/FP32 混合估算） ==")
    models = [
        # (名称, 总参数B, 层数, hidden, kv_dim(GQA), inter, act区间low/high GiB(开梯度检查点, seq~1024~2048))
        ("7B-GQA (32层, h=4096, kv=1024)", 7.0, 32, 4096, 1024, 11008, (3.0, 8.0)),
        ("14B-GQA (40层, h=5120, kv=1024)", 14.0, 40, 5120, 1024, 13824, (4.0, 10.0)),
        ("32B-GQA (64层, h=5120, kv=1024)", 32.0, 64, 5120, 1024, 27648, (6.0, 16.0)),
        ("70B-GQA (80层, h=8192, kv=1024)", 70.0, 80, 8192, 1024, 28672, (10.0, 26.0)),
    ]
    for name, p_b, nl, h, kvd, inter, (al, ah) in models:
        total_params = p_b * 1e9
        for preset in ("qv", "qkvo", "all-linear"):
            shapes = target_shapes_gqa(nl, h, kvd, inter, preset)
            lora_n = sum(r * (i + o) for _, i, o in shapes for r in [16])
            est = estimate_qlora_vram_gib(p_b, lora_n, al, ah)
            pct = lora_n / total_params * 100
            print(f"{name:34s} | {preset:10s} r=16: 可训练 {lora_n/1e6:6.2f}M ({pct:.2f}%) | "
                  f"冻结4bit {est['frozen_4bit_gib']:5.2f} GiB + LoRA状态 {est['lora_optimizer_grad_gib']:.2f} GiB "
                  f"+ 固定1.5 GiB + 激活({al}~{ah}) ≈ {est['total_range_gib'][0]}~{est['total_range_gib'][1]} GiB")

    print("\n== 3. 全参数微调（AdamW 混合精度）状态占用对比 ==")
    # 混合精度全参：FP32 主权重4 + 梯度4(或2) + Adam m/v 8 + BF16权重2 ≈ 16~18 字节/参数
    for p_b in (7.0, 14.0, 32.0):
        bytes_16 = p_b * 1e9 * 16 / (1024 ** 3)
        print(f"{p_b:.0f}B 全参数微调仅参数/梯度/优化器状态 ≈ {bytes_16:.1f} GiB（尚未计激活值与 CUDA 缓冲）")

    summary = {
        "lora_4096_r16": lora_linear_params(4096, 4096, 16),
        "lora_4096_r8": lora_linear_params(4096, 4096, 8),
    }
    print("\nJSON 摘要:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
