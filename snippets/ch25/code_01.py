# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 25 章正文片段（小节锚点 ch25-s03）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
a, b = 0.72, 0.45  # group pass rates
diff, ratio = abs(a - b), min(a, b) / max(a, b)
warn = ratio < 0.80 or diff > 0.20  # empirical alerts, not legal lines
