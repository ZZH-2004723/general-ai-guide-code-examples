# 第17章 · 示例 example_02 · 来源：新版完整正文对应小节
# 功能：import numpy as np
# 依赖：hnswlib、numpy（参考版本见 ../requirements.lock.txt）
# 运行：python example_02.py
# 预期输出：见书稿第17章对应段落
# 实跑状态：C｜涉及 hnswlib 索引库运行，单独用本地脚本核验或在文件头注明（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import numpy as np
import hnswlib

dim = 128
data = np.random.rand(1000, dim).astype("float32")
texts = [f"第{i}号片段正文" for i in range(1000)]
meta = {i: {"owner": "me" if i % 2 == 0 else "teammate"} for i in range(1000)}

index = hnswlib.Index(space="cosine", dim=dim)   # 返回余弦距离，越小越相似
index.init_index(max_elements=1000, ef_construction=200, M=16)
index.add_items(data)
index.set_ef(64)                                 # 查询时搜索广度，需 >= k

labels, distances = index.knn_query(data[42:43], k=5)
ids = [int(i) for i in labels[0] if meta[int(i)]["owner"] == "me"][:3]
dists = [d for i, d in zip(labels[0], distances[0]) if meta[int(i)]["owner"] == "me"][:3]
print("IDs:", ids, "余弦距离(越小越相似):", np.round(dists, 4), "换算余弦相似度:", np.round(1 - np.array(dists), 4))
print("对应原文:", [texts[i] for i in ids])
