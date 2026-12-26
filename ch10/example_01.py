# 第10章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：import torch
# 依赖：torch（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第10章对应段落（本次实跑摘要：训练集准确率：100.00%，测试集准确率：100.00%）
# 实跑状态：A｜在本环境隔离目录实跑通过（Python 3.12.14）（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import torch
import torch.nn as nn

torch.manual_seed(0)
# 造 300 条带规律的三分类样本：4 维特征，三个簇中心相隔很远，类别不是纯乱给的
centers = torch.tensor([[3.0, 0.0, 0.0, 0.0], [-3.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]])
y = torch.randint(0, 3, (300,))
X = centers[y] + 0.5 * torch.randn(300, 4)
X_tr, y_tr, X_te, y_te = X[:240], y[:240], X[240:], y[240:]  # 240 条训练，60 条留作测试

model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = nn.CrossEntropyLoss()

for step in range(200):  # 完整迭代 200 轮（epoch 等术语详见第 10.3 节）
    logits = model(X_tr)
    loss = loss_fn(logits, y_tr)
    opt.zero_grad()   # 清空上一批累加的梯度缓存
    loss.backward()   # 反向传播算梯度
    opt.step()        # 按梯度更新参数

train_acc = model(X_tr).argmax(dim=1).eq(y_tr).float().mean().item()
test_acc = model(X_te).argmax(dim=1).eq(y_te).float().mean().item()
print(f"训练集准确率：{train_acc:.2%}，测试集准确率：{test_acc:.2%}")
