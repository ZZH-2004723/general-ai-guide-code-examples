# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""用途：按输入/输出单价、缓存命中率、思考输出量、成功率与人工复核时长，比较“每成功任务成本”。
对应章节：《AI：从认知到创造》第6章 6.4（成本核算与预算口径）。
运行方式：python extra_cost_compare.py（仅用 Python 标准库，离线运行，无需 API Key）。
预期输出摘要：打印原书静态算例 0.124 美元校验、快速档与旗舰档的单次成本/每成功任务成本对照，
以及低/中/高三档思考强度下输出 Token 与费用估算；表中单价均为静态演算假设，非实时报价。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class CostProfile:
    name: str
    input_price: float          # 美元 / 百万 Token（输入）
    output_price: float         # 美元 / 百万 Token（输出，含思考 Token）
    cache_hit_ratio: float      # 前缀缓存命中比例（0~1）
    cache_discount: float       # 命中部分按原价几折计费（如 0.1 表示一折）
    input_tokens: float         # 每次尝试输入 Token 数
    base_output_tokens: float   # 每次尝试非思考输出 Token 数
    thinking_tokens: float      # 每次尝试思考输出 Token 数
    success_rate: float         # 一次成功率（假设各次尝试独立）
    human_minutes: float        # 每次尝试摊到的人工核对/修改分钟数
    hourly_wage: float          # 人工时薪（美元/小时）


def attempt_cost(p: CostProfile) -> float:
    """单次模型尝试的 Token 费用（含缓存命中折扣）。"""
    uncached = p.input_tokens * (1.0 - p.cache_hit_ratio)
    cached = p.input_tokens * p.cache_hit_ratio
    in_fee = (uncached + cached * p.cache_discount) * p.input_price / 1_000_000
    out_fee = (p.base_output_tokens + p.thinking_tokens) * p.output_price / 1_000_000
    return in_fee + out_fee


def cost_per_success(p: CostProfile) -> tuple[float, float, float]:
    """返回 (每次尝试模型费, 每成功任务模型费, 含人工摊销的每成功任务成本)。"""
    if not 0 < p.success_rate <= 1:
        raise ValueError("success_rate 必须在 (0, 1] 内")
    tries = 1.0 / p.success_rate
    model_once = attempt_cost(p)
    human_once = p.human_minutes / 60.0 * p.hourly_wage
    model_total = model_once * tries
    full_total = (model_once + human_once) * tries
    return model_once, model_total, full_total


def print_table(rows: list[CostProfile]) -> None:
    print(f"{'方案':<22}{'单次模型费($)':>14}{'每成功模型费($)':>16}{'含人工每成功($)':>16}")
    for p in rows:
        once, m_succ, full = cost_per_success(p)
        print(f"{p.name:<22}{once:>14.4f}{m_succ:>16.4f}{full:>16.4f}")


def main() -> None:
    static_example = 0.03 * 2 + 0.008 * 8
    assert abs(static_example - 0.124) < 1e-9
    print(f"原书静态算例：0.03×2+0.008×8={static_example:.3f}（美元）")

    print("\n[1] 快速档与旗舰档对比（单价、成功率和人工耗时均为静态假设）")
    fast = CostProfile("快速档(低思考)", 2.0, 8.0, 0.5, 0.1, 30000, 8000, 0, 0.70, 6.0, 30.0)
    strong = CostProfile("旗舰档(中思考)", 8.0, 32.0, 0.5, 0.1, 30000, 8000, 2000, 0.92, 2.0, 30.0)
    print_table([fast, strong])

    print("\n[2] 同一模型切换思考强度档位（单价与成功率假设不变，仅输出量变化）")
    levels = [
        CostProfile("低思考强度", 8.0, 32.0, 0.5, 0.1, 30000, 8000, 0, 0.85, 3.0, 30.0),
        CostProfile("中思考强度", 8.0, 32.0, 0.5, 0.1, 30000, 8000, 6000, 0.90, 2.0, 30.0),
        CostProfile("高思考强度", 8.0, 32.0, 0.5, 0.1, 30000, 8000, 24000, 0.91, 2.0, 30.0),
    ]
    print_table(levels)
    print("\n提示：实际单价以官网价目页为准；缓存命中越高，长前缀输入部分越省。")


if __name__ == "__main__":
    main()
