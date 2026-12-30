# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第30章配套：MoE 参数精算、Chinchilla 配比与推理时计算（Best-of-N）收益模拟。

1. 按 Mixtral 8x7B 公开配置精确计算总参数、非嵌入共享参数与每 Token 激活参数，
   并保留原书 moe_active_params 比例粗估作对照；给出 4bit 显存与 20 Token/参数配比。
2. Chinchilla 计算最优近似（C ≈ 6·N·D 与 D ≈ 20·N）预算换算。
3. Best-of-N 蒙特卡洛模拟（固定随机种子）：展示打分器存在假阳性时，准确率随 N 增大趋于饱和，
   而推理成本近似随 N 线性增长，说明“推理时计算不是免费午餐”。

依赖：仅 Python 3.8+ 标准库。
运行方式：python extra_moe_and_scaling.py
核验状态：已于 2026-12-29 在 Python 3.12.14（Windows，仅标准库）实跑通过。
"""
from __future__ import annotations

import math
import random


def moe_active_params(total_params, num_experts, top_k, shared_params=0):
    """原书比例粗估函数：shared_params 为所有专家共享的注意力、嵌入等参数。"""
    expert_params = total_params - shared_params
    per_expert = expert_params / num_experts
    return shared_params + top_k * per_expert


def mixtral_8x7b_params() -> dict:
    L, d, f = 32, 4096, 14336
    n_q, n_kv, vocab = 32, 8, 32000
    head_dim = d // n_q  # 128
    # 注意力层：q (d -> n_q*head_dim)，k/v (d -> n_kv*head_dim)，o (n_q*head_dim -> d)
    q = d * n_q * head_dim
    k = d * n_kv * head_dim
    v = d * n_kv * head_dim
    o = n_q * head_dim * d
    attn_layer = q + k + v + o
    norms_layer = 2 * d  # input_layernorm + post_attention_layernorm
    # SwiGLU 专家 FFN：w1(d->f)、w2(f->d)、w3(d->f)
    expert_ffn_layer = 3 * d * f
    router_layer = d * 8

    shared_attn_and_norms = L * (attn_layer + norms_layer)
    embedding = vocab * d
    lm_head = vocab * d  # Mixtral 8x7B 默认不绑定（tie）嵌入与输出头权重
    final_norm = d
    shared_total_non_embed = shared_attn_and_norms + final_norm  # 计算激活参数时常不计嵌入查表（非矩阵乘）
    shared_total_with_embed = shared_total_non_embed + embedding + lm_head

    per_expert_total = L * expert_ffn_layer
    experts_total = 8 * per_expert_total
    routers_total = L * router_layer

    total_params = shared_total_with_embed + experts_total + routers_total
    # 每 Token 激活：注意力+范数（不含嵌入查表）+ final_norm + 路由器 + Top-2 专家
    active_non_embed = shared_total_non_embed + routers_total + 2 * per_expert_total
    active_incl_embed = total_params - experts_total + 2 * per_expert_total

    return {
        "per_expert_ffn_layer": expert_ffn_layer,
        "per_expert_total": per_expert_total,
        "attn_layer": attn_layer,
        "shared_non_embed": shared_total_non_embed,
        "embedding": embedding,
        "total_params": total_params,
        "active_non_embed": active_non_embed,
        "active_incl_embed_lookup": active_incl_embed,
        "raw_4bit_gb_decimal": total_params * 4 / 8 / 1e9,
        "raw_4bit_gib": total_params * 4 / 8 / (1024 ** 3),
    }


def chinchilla_optimal(compute_flops: float, tokens_per_param: float = 20.0) -> tuple:
    """C ≈ 6·N·D，D ≈ k·N  =>  N ≈ sqrt(C / (6k))，D ≈ k·N。"""
    n = math.sqrt(compute_flops / (6.0 * tokens_per_param))
    d = tokens_per_param * n
    return n, d


def simulate_best_of_n(base_acc: float = 0.60, verifier_tpr: float = 0.90,
                       verifier_fpr: float = 0.20, trials: int = 20_000, seed: int = 20261229) -> list:
    """Best-of-N 近似模拟：N 个独立候选各自以 base_acc 概率答对（非原书 run 结果的照搬，为可复现玩具模型）。

    打分器（奖励模型/验证器）给正确候选“高分”的概率为 tpr，给错误候选“高分”的概率为 fpr。
    若所有候选得分均不高（低于阈值）则任取其一（近似把最高分候选猜对概率简化处理）；
    采用更直接的蒙特卡洛方式：对每个候选独立抽正确/错误与打分通过/未通过，按通过优先策略选第一个高分候选。
    """
    rng = random.Random(seed)
    rows = []
    for n in (1, 4, 16, 64):
        correct_selected = 0
        for _ in range(trials):
            # 生成 N 个候选：(是否正确, 打分是否判为优)
            cands = []
            for _j in range(n):
                is_ok = rng.random() < base_acc
                score_good = (rng.random() < verifier_tpr) if is_ok else (rng.random() < verifier_fpr)
                cands.append((score_good, is_ok))
            # 优先挑“打分判为优”的候选（多个并列时随机取第一个近似）
            good_ones = [ok for score_good, ok in cands if score_good]
            picked_ok = good_ones[0] if good_ones else cands[0][1]
            if picked_ok:
                correct_selected += 1
        acc = correct_selected / trials
        theoretical_upper = 1 - (1 - base_acc) ** n
        rows.append((n, acc, theoretical_upper))
    return rows


def main() -> None:
    print("=== 1. Mixtral 8x7B 参数与激活参数精算（公开结构配置） ===")
    info = mixtral_8x7b_params()
    print(f"单层单专家 FFN 参数（w1/w2/w3）= {info['per_expert_ffn_layer']:,} ≈ {info['per_expert_ffn_layer']/1e9:.4f}B")
    print(f"跨 {32} 层一个完整专家 = {info['per_expert_total']/1e9:.3f}B；8 个专家合计 = {8*info['per_expert_total']/1e9:.3f}B")
    print(f"共享注意力与各层 Norm（非嵌入）= {info['shared_non_embed']/1e9:.3f}B；嵌入层 = {info['embedding']/1e9:.3f}B（另有一份输出头 lm_head）")
    print(f"全模型总参数（含嵌入+输出头）= {info['total_params']/1e9:.3f}B（官方标称约 46.7B）")
    active_with_lookup = info['active_non_embed'] + info['embedding']
    print(f"每 Token 激活参数（非嵌入口径，Top-2）= {info['active_non_embed']/1e9:.3f}B；加嵌入查表约 {active_with_lookup/1e9:.3f}B（日常“约 12.9B”即此类近似口径；把嵌入和输出头都计入权重则为 {info['active_incl_embed_lookup']/1e9:.3f}B）")
    print(f"原书比例粗估（shared=1.6B）= {moe_active_params(46.7e9, 8, 2, 1.6e9)/1e9:.3f}B；不计共享 = {moe_active_params(46.7e9, 8, 2)/1e9:.3f}B")
    print(f"4bit 纯权重裸容量 = {info['raw_4bit_gb_decimal']:.2f} GB（十进制）= {info['raw_4bit_gib']:.2f} GiB；加分组量化缩放因子等开销约 24–25 GB，再加 KV 缓存与运行时开销")

    print("\n=== 2. Chinchilla 计算最优配比（C ≈ 6·N·D，D ≈ 20·N） ===")
    for c in (1e21, 1e22, 1e23, 1e24):
        n_opt, d_opt = chinchilla_optimal(c)
        print(f"训练算力 C={c:.0e} FLOPs → 最优参数 N≈{n_opt/1e9:.2f}B，训练 Token D≈{d_opt/1e9:.1f}B")

    print("\n=== 3. Best-of-N 准确率饱和 vs 成本线性增长（toy 模拟，20,000 次/档） ===")
    print("设定：基座单样本正确率 p=0.60；打分器真阳性率 tpr=0.90（正确答案得高分概率），假阳性率 fpr=0.20（错答案误判高分概率）")
    for n, acc, upper in simulate_best_of_n():
        print(f"N={n:2d}：实际挑对准确率 ≈ {acc:.2%}（相对完美打分器的理论上界 {upper:.2%}），相对 N=1 累计采样成本倍数 = {n}x（相对 N=1 的增幅约 {n-1}x）")


if __name__ == "__main__":
    main()
