# 第10章 · 示例01 · 来源：主稿第1248行
# 功能：import torch
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第10章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14 + torch 2.16.0+cpu，PYTHONIOENCODING=utf-8，EXIT=0；step 0 loss 1.0730 → step 150 loss 0.5752，预测类别 [1, 1, 1, 2, 1]）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
import torch
import torch.nn as nn

torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(4, 8),   # 线性变换：4 -> 8
    nn.ReLU(),         # 非线性激活
    nn.Linear(8, 3),   # 输出 3 个类别的分数
)

X = torch.randn(16, 4)          # 16 条样本
y = torch.randint(0, 3, (16,))  # 真实类别 0/1/2

loss_fn = nn.CrossEntropyLoss() # 分类用交叉熵
opt = torch.optim.SGD(model.parameters(), lr=0.1)

for step in range(200):
    logits = model(X)           # ① 前向传播
    loss = loss_fn(logits, y)   # ② 算损失
    opt.zero_grad()             # ③ 清空旧梯度
    loss.backward()             # ④ 反向传播（自动链式法则）
    opt.step()                  # ⑤ 梯度下降：拧旋钮
    if step % 50 == 0:
        print(f"step {step:3d}  loss {loss.item():.4f}")

print("预测类别：", model(X).argmax(dim=1).tolist()[:5])
