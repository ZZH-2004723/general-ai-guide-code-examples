# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 27 章正文片段（小节锚点 ch27-s02）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
a, b = [1,1,0,1,0,0,1,0,1,1], [1,1,0,0,0,0,1,1,1,1]
n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
pe = sum((a.count(c)/n) * (b.count(c)/n) for c in set(a) | set(b))
print(f"agree={po:.2f}, kappa={(po - pe) / (1 - pe):.2f}")  # agree=0.80, kappa=0.58
