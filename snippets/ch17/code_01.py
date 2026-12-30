# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 17 章正文片段（小节锚点 ch17-s02）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
import numpy as np, faiss  # 安装：pip install faiss-cpu numpy（Windows 包名也是 faiss-cpu）

dim = 768
index = faiss.IndexFlatIP(dim)              # 内积索引；配合 normalize_L2 即等价余弦相似度
texts, metas = [], []                       # 行号 i 对应 texts[i] 与 metas[i]，必须同步维护

def add_chunks(items):
    vecs = np.array([it["vector"] for it in items], dtype=np.float32)
    faiss.normalize_L2(vecs)                # 原地做 L2 归一化，让内积 == 余弦相似度
    index.add(vecs)
    texts.extend(it["text"] for it in items)
    metas.extend(it["metadata"] for it in items)

def search(query_vec, owner, k=5):
    q = np.array([query_vec], dtype=np.float32)
    faiss.normalize_L2(q)
    scores, ids = index.search(q, min(k * 10, max(1, index.ntotal)))  # 多取候选再做权限过滤
    out = [{"text": texts[i], "score": float(s), **metas[i]}
           for s, i in zip(scores[0], ids[0]) if i >= 0 and metas[i]["owner"] == owner]
    return out[:k]                          # 生产环境优先用引擎原生 prefilter 代替后过滤
