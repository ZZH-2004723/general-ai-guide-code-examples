# 第13章 · 迁移学习最小示例 · 来源：13.2 节新增代码（同步仓库命名）
# 功能：冻结 ResNet18 主干只训二分类头，对比 ImageNet 预训练权重 vs 随机初始化权重
# 依赖：torch、torchvision、numpy（CPU 版即可，首次运行自动下载 ResNet18 权重约 45MB）
# 运行：python transfer_resnet_cpu.py
# 预期输出：对照 A（冻结 ImageNet 预训练主干）准确率 100%，对照 B（随机初始化主干）准确率约 50%
# 实跑状态：A｜本机 CPU 隔离环境实跑通过（Python 3.12.14，耗时约 7 秒）：A loss=0.0002 acc=100.0%，B loss=0.1437 acc=50.0%（核验日期 2026-12-25）
# 完整脚本已同步存于配套代码仓库：ch13/transfer_resnet_cpu.py
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms import functional as TF
import numpy as np

def sample_xy(n, seed):
    """合成两类简单图像：0=红色圆点，1=蓝色方块（位置随机）。实战时换成 datasets.ImageFolder 读真实照片即可。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    xs, ys = [], []
    for _ in range(n):
        y = int(np.random.randint(0, 2))
        arr = np.full((64, 64, 3), 245, dtype=np.uint8)
        cy, cx = int(np.random.randint(14, 50)), int(np.random.randint(14, 50))
        yy, xx = np.ogrid[:64, :64]
        if y == 0:
            m = (yy - cy) ** 2 + (xx - cx) ** 2 <= 64
            arr[m] = (225, 40, 40)
        else:
            arr[cy - 8:cy + 8, cx - 8:cx + 8] = (40, 70, 225)
        xs.append(TF.to_tensor(TF.to_pil_image(arr)))
        ys.append(y)
    return torch.stack(xs), torch.tensor(ys)

norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet 均值与标准差
X_tr, y_tr = sample_xy(80, 0)   # 80 张训练图
X_te, y_te = sample_xy(40, 1)   # 40 张留作测试

def run_transfer(pretrained):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    for p in model.parameters():      # 第一步：冻结整个卷积主干，不更新它的权重
        p.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, 2)  # 第二步：只换一个新的二分类头
    opt = torch.optim.Adam(model.fc.parameters(), lr=0.01)
    for step in range(30):            # 只更新分类头参数，跑 30 步小批量梯度下降
        idx = torch.randint(0, len(X_tr), (16,))
        loss = nn.functional.cross_entropy(model(norm(X_tr[idx])), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        acc = model(norm(X_te)).argmax(1).eq(y_te).float().mean().item()
    return loss.item(), acc

loss_a, acc_a = run_transfer(True)
print(f"对照 A（冻结 ImageNet 预训练主干）：loss={loss_a:.4f}，测试准确率={acc_a:.1%}")
loss_b, acc_b = run_transfer(False)
print(f"对照 B（冻结随机初始化主干作对照）：loss={loss_b:.4f}，测试准确率={acc_b:.1%}")
