# -*- coding: utf-8 -*-
# 实跑状态：C｜2026-12-29 未在离线隔离环境实跑通过（退出码 1）：ModuleNotFoundError: No module named 'torch'；py_compile 通过
"""第10章 · 原稿 PyTorch MLP 三分类与多层梯度消失实验（整理自原稿 10.2 与动手试一试）。

功能：保留原稿 4 维三分类 MLP 训练脚本（含随机标签与三档学习率对照开关）及 8/10 层 Sigmoid vs ReLU 第一层梯度实验。
依赖：pip install torch（CPU 版即可）
运行：
    python extra_torch_mlp.py --mode mlp --lr 0.1
    python extra_torch_mlp.py --mode mlp --lr 0.001
    python extra_torch_mlp.py --mode mlp --random-labels
    python extra_torch_mlp.py --mode grad
核验状态：通过 py_compile 语法检查；未在本机复跑（当前 Python 环境缺依赖包 torch）。
完整实测记录说明见 online/lab_results_ch10_14.md；无需 PyTorch 的等价教学实验见 extra_mlp_numpy.py。
"""
import argparse
import torch
import torch.nn as nn


def run_mlp(lr=0.1, epochs=200, hidden=16, random_labels=False):
    torch.manual_seed(0)
    centers = torch.tensor([[3.0, 0.0, 0.0, 0.0], [-3.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]])
    y = torch.randint(0, 3, (300,))
    X = centers[y] + 0.5 * torch.randn(300, 4)
    if random_labels:
        y = torch.randint(0, 3, (300,))
        hidden = 64
        epochs = 1000
        opt_cls, opt_lr = torch.optim.Adam, 0.01
    else:
        opt_cls, opt_lr = torch.optim.SGD, lr
    X_tr, y_tr, X_te, y_te = X[:240], y[:240], X[240:], y[240:]
    model = nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Linear(hidden, 3))
    opt = opt_cls(model.parameters(), lr=opt_lr)
    loss_fn = nn.CrossEntropyLoss()
    for step in range(epochs):
        logits = model(X_tr)
        loss = loss_fn(logits, y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step < 20:
            print(f"step {step:2d}  loss {loss.item():.4g}")
    train_acc = model(X_tr).argmax(dim=1).eq(y_tr).float().mean().item()
    test_acc = model(X_te).argmax(dim=1).eq(y_te).float().mean().item()
    print(f"lr={opt_lr}, epochs={epochs}, random_labels={random_labels}: "
          f"final_loss={loss.item():.4f}, 训练集准确率={train_acc:.2%}, 测试集准确率={test_acc:.2%}")


def first_layer_grad(act_name, n_hidden=8):
    torch.manual_seed(0)
    layers = []
    for _ in range(n_hidden):
        layers += [nn.Linear(16, 16), nn.Sigmoid() if act_name == "sigmoid" else nn.ReLU()]
    net = nn.Sequential(*layers, nn.Linear(16, 2))
    x = torch.randn(32, 16)
    loss = nn.CrossEntropyLoss()(net(x), torch.randint(0, 2, (32,)))
    loss.backward()
    return net[0].weight.grad.abs().mean().item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mlp", "grad"], default="mlp")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--random-labels", action="store_true")
    args = parser.parse_args()
    if args.mode == "mlp":
        run_mlp(lr=args.lr, random_labels=args.random_labels)
    else:
        for depth in (8, 10):
            s = first_layer_grad("sigmoid", depth)
            r = first_layer_grad("relu", depth)
            print(f"{depth} 层 Sigmoid 第 1 层权重平均梯度: {s:.4e}; {depth} 层 ReLU: {r:.4e}; 比值: {r / s:.2e}")
