# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第28章配套：AI 产品 A/B 测试并列指标、护栏检查与置信区间评估脚本。

保留原书 compare_ab 的四个核心指标与护栏逻辑，并补充样本量与区间估计：
- 比率指标用 Wilson 置信区间与两比例 z 检验（纯标准库实现；装有 statsmodels 可一行替换）。
- 护栏指标：P95 延迟回退幅度、安全违规率上限、单任务成本上限。

依赖：仅 Python 3.8+ 标准库。
运行方式：python extra_ab_guardrails.py
核验状态：已于 2026-12-29 在 Python 3.12.14（Windows，仅标准库）实跑通过。
"""
from __future__ import annotations

import math
from typing import Dict, Tuple


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        raise ValueError("样本量须为正整数")
    p = k / n
    denom = 1 + z * z / n
    c = (p + z * z / (2 * n)) / denom
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, c - h), min(1.0, c + h)


def prop_diff_pvalue(k_a: int, n_a: int, k_b: int, n_b: int) -> float:
    p_a, p_b = k_a / n_a, k_b / n_b
    p_pool = (k_a + k_b) / (n_a + n_b)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    if se == 0:
        return 1.0
    z = (p_b - p_a) / se
    return math.erfc(abs(z) / math.sqrt(2.0))


def compare_ab(group_a: Dict[str, float], group_b: Dict[str, float],
               n_a: int = 200, n_b: int = 200,
               latency_max_regression: float = 0.05,
               max_safety_violation: float = 0.01,
               max_cost_per_task: float = 0.20) -> Dict[str, object]:
    print(f"样本量：A 组 n={n_a}，B 组 n={n_b}")
    for key in ("completion_rate", "first_pass_rate", "time_saved_min", "return_rate"):
        va, vb = group_a[key], group_b[key]
        extra = ""
        if key != "time_saved_min":
            pval = prop_diff_pvalue(round(va * n_a), n_a, round(vb * n_b), n_b)
            lo, hi = wilson_ci(round(vb * n_b), n_b)
            extra = f" | B的95%CI=[{lo:.3f},{hi:.3f}]，两比例检验 p={pval:.4f}"
        print(f"{key}: A={va:.3f} | B={vb:.3f} | diff(B-A)={vb - va:+.3f}{extra}")

    reasons = []
    lat_ratio = group_b["p95_latency_s"] / group_a["p95_latency_s"] - 1.0
    if group_b["p95_latency_s"] > group_a["p95_latency_s"] * (1 + latency_max_regression):
        reasons.append(f"P95 延迟上涨 {lat_ratio:+.1%} 超上限 {latency_max_regression:+.0%}")
    if group_b["safety_violation_rate"] > max_safety_violation or (
        group_b["safety_violation_rate"] > group_a["safety_violation_rate"]
    ):
        reasons.append(f"安全违规率 {group_b['safety_violation_rate']:.2%} 高于护栏（基线 {group_a['safety_violation_rate']:.2%}、上限 {max_safety_violation:.2%}）")
    if group_b.get("cost_per_task", 0.0) > max_cost_per_task:
        reasons.append(f"单任务成本 {group_b['cost_per_task']:.3f} 超预算 {max_cost_per_task:.3f}")

    guard_ok = not reasons
    verdict = "护栏指标未明显变差（仍需结合置信区间与业务意义决定是否放量）" if guard_ok else "护栏指标变差，禁止直接放量：" + "；".join(reasons)
    print(verdict)
    return {"guard_ok": guard_ok, "reasons": reasons}


def main() -> None:
    print("=== 场景 1：原书默认示例（完成率与首次采纳率上升，但 P95 延迟超护栏） ===")
    group_a = {"completion_rate": 0.75, "first_pass_rate": 0.70, "time_saved_min": 18.0,
               "return_rate": 0.62, "p95_latency_s": 4.0, "safety_violation_rate": 0.01, "cost_per_task": 0.12}
    group_b = {"completion_rate": 0.78, "first_pass_rate": 0.75, "time_saved_min": 21.5,
               "return_rate": 0.64, "p95_latency_s": 4.3, "safety_violation_rate": 0.01, "cost_per_task": 0.13}
    print("[n=200] ", compare_ab(group_a, group_b, n_a=200, n_b=200))
    print("\n[n=2000 放大样本看统计显著性变化] ", compare_ab(group_a, group_b, n_a=2000, n_b=2000))

    print("\n=== 场景 2：把 B 的安全违规率改为 0.03（验证安全护栏一票否决） ===")
    bad_b = dict(group_b, p95_latency_s=3.9, safety_violation_rate=0.03)
    compare_ab(group_a, bad_b, n_a=2000, n_b=2000)

    print("\n=== 场景 3：护栏全部达标时的 B（示范可放量条件之一） ===")
    good_b = dict(group_b, p95_latency_s=4.1)
    compare_ab(group_a, good_b, n_a=2000, n_b=2000)


if __name__ == "__main__":
    main()
