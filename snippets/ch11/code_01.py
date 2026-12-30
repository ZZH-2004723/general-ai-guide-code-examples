# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 11 章正文片段（小节锚点 ch11-s01）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
import numpy as np

def single_head_attention(X, Wq, Wk, Wv, causal=True):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv        # Q/K/V from the same input X
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)          # scaled dot-product scores
    if causal:
        scores = scores + np.triu(np.full((len(X), len(X)), -np.inf), k=1)
    scores = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    return weights @ V, weights
