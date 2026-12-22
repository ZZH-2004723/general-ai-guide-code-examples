# 第17章 · 示例02 · 来源：主稿第2239行
# 功能：import numpy as np
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_02.py
# 预期输出：见书稿第17章对应段落
# 实跑状态：B｜通过语法检查（py_compile），未做运行时验证（检查日期 2026-12-21）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
import numpy as np
import hnswlib

dim = 128                      # 向量维度
data = np.random.rand(1000, dim).astype("float32")
index = hnswlib.Index(space="cosine", dim=dim)   # 余弦相似度
index.init_index(max_elements=1000, ef_construction=200, M=16)
index.add_items(data)

labels, distances = index.knn_query(data[42:43], k=3)
print("最相似的 3 条：", labels[0], "距离：", distances[0])
# ef 越大越准也越慢：index.set_ef(64)
