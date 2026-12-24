# 第13章 · 示例 example_02 · 来源：新版完整正文对应小节
# 功能：import torch
# 依赖：torch（参考版本见 ../requirements.lock.txt）
# 运行：python example_02.py
# 预期输出：见书稿第13章对应段落（本次实跑摘要：unfold 后： torch.Size([1, 3, 14, 14, 16, 16]) | permute 后： torch.Size([1, 14, 14, 3, 16, 16]) | torch.Size([1, ）
# 实跑状态：A｜在本环境隔离目录实跑通过（Python 3.12.14）（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import torch

patches = torch.randn(1, 3, 224, 224).unfold(2, 16, 16).unfold(3, 16, 16)
print("unfold 后：", patches.shape)
patches = patches.reshape(1, 3, 14, 14, 16, 16).permute(0, 2, 3, 1, 4, 5)
print("permute 后：", patches.shape)
tokens = patches.reshape(1, 196, 3 * 16 * 16)
print(tokens.shape)                       # torch.Size([1, 196, 768])
