# 第17章 · 示例01 · 来源：主稿第2214行
# 功能：import faiss, numpy as np
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第17章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14，EXIT=0；faiss IndexIVFPQ 检索返回 [[0 9221 3161]]）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
import faiss, numpy as np

d = 128                          # 向量维度
x = np.random.rand(10000, d).astype("float32")
nlist, m = 100, 8                # 100 个桶；每 16 维压成 1 字节 → 128 维 ≈ 8 字节
quantizer = faiss.IndexFlatL2(d)
index = faiss.IndexIVFPQ(quantizer, d, nlist, m, 8)
faiss.normalize_L2(x)
index.train(x); index.add(x)
index.nprobe = 10                # 只搜 10 个桶，平衡速度与精度
D, I = index.search(x[:1], k=3)
print(I)
