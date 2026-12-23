# 第13章 · 示例01 · 来源：主稿第1667行
# 功能：import torch
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第13章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14 + torch 2.16.0+cpu，EXIT=0；输出 torch.Size([2, 64]) 与 torch.Size([1, 196, 768])）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    """残差块：y = F(x) + x，梯度可沿捷径直达底层"""
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim)
        )
    def forward(self, x):
        return self.net(x) + x   # 抄近道：恒等映射

block = ResidualBlock(64)
print(block(torch.randn(2, 64)).shape)   # torch.Size([2, 64])

# ViT 第一步：224×224 切成 16×16 的 patch → 196 个"词"
patches = torch.randn(1, 3, 224, 224).unfold(2, 16, 16).unfold(3, 16, 16)
patches = patches.reshape(1, 3, 14, 14, 16, 16).permute(0, 2, 3, 1, 4, 5)
tokens = patches.reshape(1, 196, 3 * 16 * 16)
print(tokens.shape)                       # torch.Size([1, 196, 768])
