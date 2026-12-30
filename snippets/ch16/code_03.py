# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 16 章正文片段（小节锚点 ch16-s04）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
def rrf_fuse(rankings, k0=60, top_n=10):
    """rankings: 多路检索各自按序返回的 chunk_id 列表，与原始分数无关。"""
    scores = {}
    for ids in rankings:
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k0 + rank)
    return sorted(scores, key=scores.get, reverse=True)[:top_n]
