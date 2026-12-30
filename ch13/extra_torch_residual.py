# -*- coding: utf-8 -*-
# 实跑状态：C｜2026-12-29 未在离线隔离环境实跑通过（退出码 1）：ModuleNotFoundError: No module named 'torch'；py_compile 通过
"""第13章 · 原稿 PyTorch 20 子层残差对照脚本（来自原稿 13.1）。

依赖：pip install torch（纯 CPU 即可运行）
运行：
    python extra_torch_residual.py                 # 20 个子层对照
    python extra_torch_residual.py --sublayers 40  # 子层堆深一倍（40 个）再对照
核验状态：通过 py_compile 语法检查；未在本机复跑（当前 Python 环境缺依赖包 torch）。
等价纯 NumPy 版本 extra_conv_vit_numpy.py 已在本机实测通过，见 online/lab_results_ch10_14.md。
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F


def run(sublayers=20, steps=300):
    torch.manual_seed(0)
    X = torch.randn(512, 32)                        # 512 个 32 维输入样本
    y = (X @ torch.randn(32, 4)).argmax(dim=1)      # 4 类线性可分类别标签
    for use_residual in (True, False):
        torch.manual_seed(0)                        # 两组相同初始权重
        layers = [m for _ in range(sublayers) for m in (nn.Linear(32, 32), nn.ReLU())]
        head = nn.Linear(32, 4)
        params = [p for m in layers if isinstance(m, nn.Linear) for p in m.parameters()]
        opt = torch.optim.Adam(params + list(head.parameters()), lr=1e-3)
        for _ in range(steps):
            h = X
            for i in range(0, len(layers), 2):
                out = layers[i + 1](layers[i](h))
                h = (h + out) if use_residual else out
            loss = F.cross_entropy(head(h), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = (head(h).argmax(dim=1) == y).float().mean().item()
        print(f"sublayers={sublayers} 使用残差={use_residual}，最终 loss={loss.item():.4f}，训练准确率={acc:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sublayers", type=int, default=20)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    run(args.sublayers, args.steps)
