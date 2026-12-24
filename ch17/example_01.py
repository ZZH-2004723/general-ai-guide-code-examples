# 第17章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：import numpy as np
# 依赖：faiss、numpy（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第17章对应段落（本次实跑摘要：IVF-PQ 命中 ID: [  0 342 479] 距离 D: [0.0038 0.0079 0.0081] | 精确 Top-3 ID: [  0 381 176] Top-3 重合数: 1）
# 实跑状态：A｜在本环境隔离目录实跑通过（Python 3.12.14）（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import numpy as np
import faiss

np.random.seed(42)
d = 128
centers = np.random.rand(20, d).astype("float32") * 20
x = np.vstack([c + np.random.randn(500, d).astype("float32") for c in centers])
# 先做 L2 归一化（向量长度缩为 1）后，L2 距离的排序与余弦相似度排序完全等价（L2² = 2 − 2×余弦相似度）；这里的 D 是距离，数值越小越相似
faiss.normalize_L2(x)

nlist, m = 100, 8                 # 100 个桶；每 16 维压成 1 字节 → 128 维约 8 字节编码
quantizer = faiss.IndexFlatL2(d)
index = faiss.IndexIVFPQ(quantizer, d, nlist, m, 8)
index.train(x)                    # 先训练桶心与 PQ 码本，再加入向量
index.add(x)

flat = faiss.IndexFlatL2(d)       # 精确暴力索引，存标准答案供算重合率
flat.add(x)
q = x[:1].copy()                  # 归一化后的查询向量
index.nprobe = 10
D, I = index.search(q, k=3)
D_exact, I_exact = flat.search(q, k=3)
print("IVF-PQ 命中 ID:", I[0], "距离 D:", np.round(D[0], 4))
print("精确 Top-3 ID:", I_exact[0], "Top-3 重合数:", len(set(I[0]) & set(I_exact[0])))
