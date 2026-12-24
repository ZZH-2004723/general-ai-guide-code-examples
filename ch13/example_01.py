# 第13章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：import torch
# 依赖：torch（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第13章对应段落（本次实跑摘要：使用残差=True，最终 loss=0.0040，训练准确率=100.0% | 使用残差=False，最终 loss=1.3769，训练准确率=30.3%）
# 实跑状态：A｜在本环境隔离目录实跑通过（Python 3.12.14）（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 依赖安装：pip install torch（纯CPU即可运行）
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
X = torch.randn(512, 32)                        # 512 个 32 维输入样本
y = (X @ torch.randn(32, 4)).argmax(dim=1)      # 4 类线性可分类别标签

for use_residual in (True, False):
    torch.manual_seed(0)                        # 两组用相同初始权重，对比才公平
    layers = [m for _ in range(20) for m in (nn.Linear(32, 32), nn.ReLU())]
    head = nn.Linear(32, 4)
    params = [p for m in layers if isinstance(m, nn.Linear) for p in m.parameters()]
    opt = torch.optim.Adam(params + list(head.parameters()), lr=1e-3)
    for step in range(300):
        h = X
        for i in range(0, len(layers), 2):
            out = layers[i + 1](layers[i](h))   # 一个 Linear + ReLU 子层
            h = (h + out) if use_residual else out  # 唯一区别：加不加跨层直连 h
        loss = F.cross_entropy(head(h), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (head(h).argmax(dim=1) == y).float().mean().item()
    print(f"使用残差={use_residual}，最终 loss={loss.item():.4f}，训练准确率={acc:.1%}")
