# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 28 章正文片段（小节锚点 ch28-s04）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
def guard_ok(a, b, max_p95_regress=0.05):
    p95_regress = (b["p95_latency"] - a["p95_latency"]) / a["p95_latency"]
    safe_ok = b["safety_violation_rate"] <= a["safety_violation_rate"]
    return p95_regress <= max_p95_regress and safe_ok

group_a = {"completion": 0.62, "first_pass": 0.48, "p95_latency": 4.0, "safety_violation_rate": 0.002}
group_b = {"completion": 0.69, "first_pass": 0.55, "p95_latency": 4.3, "safety_violation_rate": 0.002}
print("guard passed:", guard_ok(group_a, group_b))  # False: latency regressed 7.5% > 5%
