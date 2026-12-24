# 第11章 · 示例01 · 来源：主稿第1403行
# 功能：import numpy as np
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第11章对应段落
# 实跑状态：A 已实跑（2026-12-23，Python 3.12.14，EXIT=0；含因果掩码，注意力权重每行和为1且上三角为0，输出形状 (4,8)）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
import numpy as np

np.random.seed(0)
seq_len, d_k = 4, 8
X = np.random.randn(seq_len, d_k)          # 4 个 token
Wq, Wk, Wv = [np.random.randn(d_k, d_k) * 0.1 for _ in range(3)]
Q, K, V = X @ Wq, X @ Wk, X @ Wv          # 由输入线性投影得到 Q/K/V

mask = np.triu(np.full((seq_len, seq_len), -np.inf), k=1) # 因果掩码
scores = Q @ K.T / np.sqrt(d_k) + mask # 相关度 / √dₖ
scores -= scores.max(axis=1, keepdims=True)  # 数值稳定技巧
weights = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
out = weights @ V                          # 按权重加权取内容

print("注意力权重（每行和为1）：\n", np.round(weights, 2))
print("输出形状：", out.shape)              # (4, 8)
