# 第11章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：import numpy as np
# 依赖：numpy（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第11章对应段落（本次实跑摘要：注意力权重（每行和为1）： |  [[1.   0.   0.   0.  ] |  [0.49 0.51 0.   0.  ]）
# 实跑状态：A｜在本环境隔离目录实跑通过（Python 3.12.14）（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import numpy as np

np.random.seed(0)
seq_len, d_k = 4, 8
X = np.random.randn(seq_len, d_k)          # 4 个 Token，形状 (seq_len, d_k)
Wq, Wk, Wv = [np.random.randn(d_k, d_k) * 0.1 for _ in range(3)]
Q, K, V = X @ Wq, X @ Wk, X @ Wv          # 由输入线性投影得到 Q/K/V，形状均为 (seq_len, d_k)

mask = np.triu(np.full((seq_len, seq_len), -np.inf), k=1)  # 因果掩码，形状 (seq_len, seq_len)
scores = Q @ K.T / np.sqrt(d_k) + mask     # 相关度 / √dₖ 再加掩码，形状 (seq_len, seq_len)
scores -= scores.max(axis=1, keepdims=True)  # 每行减去最大值防 exp 上溢（详见第 10.1 节）
weights = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)  # 按行 Softmax
out = weights @ V                          # 按权重加权取内容，形状 (seq_len, d_k)

print("注意力权重（每行和为1）：\n", np.round(weights, 2))
print("输出形状：", out.shape)              # (4, 8)
