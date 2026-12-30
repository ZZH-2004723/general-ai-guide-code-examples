# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 10 章正文片段（小节锚点 ch10-s02）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
import torch
import torch.nn as nn
model = nn.Sequential(
    nn.Linear(2, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 3),                  # raw logits, CrossEntropyLoss includes softmax
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(200):               # 1 epoch = one full pass over training set
    model.train()
    optimizer.zero_grad()              # gradients accumulate unless cleared
    loss = loss_fn(model(X_train), y_train)
    loss.backward()                    # autograd computes all parameter gradients
    optimizer.step()

model.eval()
with torch.no_grad():
    test_acc = (model(X_test).argmax(dim=1) == y_test).float().mean()
