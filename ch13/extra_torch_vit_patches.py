# -*- coding: utf-8 -*-
# 实跑状态：C｜2026-12-29 未在离线隔离环境实跑通过（退出码 1）：ModuleNotFoundError: No module named 'torch'；py_compile 通过
"""第13章 · ViT 图像切块、线性投影、cls token 与位置编码完整流程（PyTorch，CPU 可运行）。

在原稿 unfold/permute/reshape 演示基础上补齐 proj、cls 拼接与位置编码，并核对 patch 顺序与直接切片一致。
依赖：pip install torch（纯 CPU 即可运行，无需下载预训练权重）
运行：python extra_torch_vit_patches.py
核验状态：通过 py_compile 语法检查；未在本机复跑（当前 Python 环境缺依赖包 torch）。
纯 NumPy 等价版本已在 extra_conv_vit_numpy.py 中实测通过，见 online/lab_results_ch10_14.md。
"""
import torch
import torch.nn as nn

torch.manual_seed(0)
img = torch.randn(1, 3, 224, 224)
d_model = 768

patches = img.unfold(2, 16, 16).unfold(3, 16, 16)
print("unfold 后：", tuple(patches.shape))
patches = patches.permute(0, 2, 3, 1, 4, 5)
print("permute 后：", tuple(patches.shape))
tokens = patches.reshape(1, 196, 3 * 16 * 16)
print("拉平为 patch 向量后：", tuple(tokens.shape))

# 核对行列优先切块顺序：第 (r=1, c=2) 块应等于原图对应像素切片拉平
ref_slice = img[:, :, 16:32, 32:48].reshape(1, 768)
print("patch(r=1,c=2) 与切片最大误差：", float((tokens[:, 1 * 14 + 2, :] - ref_slice).abs().max()))

proj = nn.Linear(768, d_model)
cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
pos_embed = nn.Parameter(torch.randn(1, 197, d_model) * 0.02)

x = proj(tokens)                                   # (1, 196, 768)
x = torch.cat([cls_token.expand(x.size(0), -1, -1), x], dim=1)  # (1, 197, 768)
x = x + pos_embed                                  # 加位置编码
print(f"224/16 = {224 // 16}, 14×14 = {14 * 14}, 序列长度 = 196+1 = {x.shape[1]}")
print("送入 Transformer Encoder 的最终输入形状：", tuple(x.shape))
