# -*- coding: utf-8 -*-
# 实跑状态：C｜2026-12-29 未在离线隔离环境实跑通过（退出码 1）：ModuleNotFoundError: No module named 'torch'；py_compile 通过
"""
第11章配套脚本：用 PyTorch 标准 API 实现多头自注意力、因果掩码与 RoPE（代替手写全部反向传播）。
对应正文 11.1、11.2、11.3。原稿纯矩阵手算核对见同目录 extra_attention_numpy.py。

依赖：torch（CPU 或 GPU 均可；如需安装见 https://pytorch.org/ 官方命令）。
运行：python -X utf8 ch11/extra_torch_attention.py --batch 2 --seq 8 --d-model 32 --heads 4
核验说明：需第三方库 torch，本机未安装 torch 时以 py_compile 与逻辑审查核验，不做伪造实测。
"""
import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """手动显式 Q/K/V 投影 + softmax(QK^T/sqrt(d_k) + causal_mask)V，便于逐行对照公式。"""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        # (B, S, D) -> (B, H, S, d_k)
        q = self.q_proj(x).view(b, s, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_heads, self.d_k).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        causal = torch.triu(torch.ones(s, s, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = (weights @ v).transpose(1, 2).contiguous().view(b, s, self.d_model)
        return self.out_proj(out)


def precompute_rope_freqs(dim: int, max_seq: int, theta: float = 10000.0) -> torch.Tensor:
    """返回 (max_seq, dim/2) 的旋转角频率外积矩阵。"""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    pos = torch.arange(max_seq).float()
    return torch.outer(pos, inv_freq)


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    """对 (B, H, S, d_k) 应用旋转位置编码（相邻两维为一组二维平面旋转）。"""
    b, h, s, d = x.shape
    angles = precompute_rope_freqs(d, s).to(x.device)
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def main() -> None:
    parser = argparse.ArgumentParser(description="PyTorch 多头因果注意力与 RoPE 演示")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    args = parser.parse_args()

    torch.manual_seed(0)
    x = torch.randn(args.batch, args.seq, args.d_model)
    attn = CausalSelfAttention(args.d_model, args.heads)
    y = attn(x)
    print("PyTorch 版本:", torch.__version__)
    print("手动多头因果注意力输出形状:", tuple(y.shape))

    # 与 nn.MultiheadAttention 的因果模式结果做结构核对
    ref = nn.MultiheadAttention(args.d_model, args.heads, batch_first=True)
    mask = torch.triu(torch.full((args.seq, args.seq), float("-inf")), diagonal=1)
    y_ref, _ = ref(x, x, x, attn_mask=mask)
    print("nn.MultiheadAttention 参考输出形状:", tuple(y_ref.shape))

    q_rot = apply_rope(x.view(args.batch, args.seq, args.heads, args.d_model // args.heads).transpose(1, 2))
    print("RoPE 后 Q 形状:", tuple(q_rot.shape))

    # 反向传播自动微分检查：确认梯度非空且形状正确
    y.sum().backward()
    q_grad = attn.q_proj.weight.grad
    print("q_proj.weight 梯度形状与 L2 范数:",
          tuple(q_grad.shape), round(float(q_grad.norm().item()), 6))

    # 演示简短 SDPA 一行替代写法（PyTorch 2.x 推荐高效 API，自动处理缩放与 Flash 内核）
    sdpa = F.scaled_dot_product_attention(
        x.view(args.batch, args.seq, args.heads, -1).transpose(1, 2),
        x.view(args.batch, args.seq, args.heads, -1).transpose(1, 2),
        x.view(args.batch, args.seq, args.heads, -1).transpose(1, 2),
        is_causal=True,
    )
    print("F.scaled_dot_product_attention(is_causal=True) 一行式输出形状:", tuple(sdpa.shape))


if __name__ == "__main__":
    main()
