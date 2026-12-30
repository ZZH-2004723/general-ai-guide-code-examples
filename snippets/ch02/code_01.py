# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 2 章正文片段（小节锚点 ch02-s02）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
import math, random
scores = {"好": 3.0, "不错": 2.5, "奇怪": 1.0}
for temp in (0.3, 1.0, 1.8):
    weights = [math.exp(s / temp) for s in scores.values()]
    draw = [random.choices(list(scores), weights)[0] for _ in range(200)]
    print(f"T={temp}: 挑中“好”的比例约为 {draw.count('好') / 200:.0%}")
