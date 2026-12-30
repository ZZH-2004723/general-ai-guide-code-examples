# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 13 章正文片段（小节锚点 ch13-s01）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
# 依赖：pip install torch；完整脚本见 ch13/extra_torch_residual.py
import torch, torch.nn as nn
layers = [m for _ in range(20) for m in (nn.Linear(32, 32), nn.ReLU())]
for use_res in (True, False):                # 两组共用同一初始权重与种子
    h = X
    for i in range(0, len(layers), 2):
        out = layers[i + 1](layers[i](h))
        h = h + out if use_res else out      # 唯一区别：是否加直连捷径 h
    loss = nn.functional.cross_entropy(head(h), y)
    loss.backward()                          # 再按 Adam 更新参数（脚本含完整循环）
