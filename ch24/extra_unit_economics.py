# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""AI 系统单位经济（每千次有效请求总成本）与降本杠杆、容量估算脚本（纯 Python 标准库）。

对应章节：第 24 章（24.3 五层系统架构与成本容量估算、24.4 上线治理与持续迭代）
核对日期：2026-12-29
下次复核：2027-06-30

运行方式：
    python -X utf8 extra_unit_economics.py

单位经济口径（元 / 千次有效请求）：
    每千次有效请求总成本
      = 基础设施成本（算力租金或自有折旧 + 存储带宽）摊销
      + 人工复核成本（转人工复核比例 × 单次复核成本）
      + 漏检返工成本（未经人工复核就交付给用户的错误结果，引发用户重问、人工补救与工单处理成本）

说明：
1. “有效请求”指一次交付即合格、无需用户重问或事后返工的请求。若只算算力账单或把分母换成总 HTTP 200 请求数，
   会掩盖“盲目裁撤人工复核 → 漏检错误大量流出 → 返工与客诉成本反升”的隐性代价。
2. 复核并非全由复核员兜底返工：复核中模型原始答错的部分由人工直接修正交付，故复核部分合格交付率取 review_pass_rate。
3. 脚本中的算力月租、复核单价、漏检补救单价均为演示假设参数（非市场报价），实际建模请代入企业合同价与实测返工工时。
"""

import json
import math


def cost_per_1k_effective(
    scenario_name: str,
    monthly_gpu_cost_yuan: float,          # 自有 GPU 月度折旧+电费或云 GPU 预留月度租金（元/月）
    monthly_storage_net_ops_yuan: float,   # 存储、带宽与平台运维摊销（元/月）
    requests_per_day: int,                 # 每天发起的业务请求量
    raw_success_rate: float,               # 未经人工复核的模型原始一次合格交付率（0~1）
    cache_hit_discount_ratio: float,       # 前缀/结果缓存命中带来的算力折扣比例（0~1，作用于可缓存算力部分）
    routed_small_model_ratio: float,       # 分流到小模型的请求比例（0~1）
    big_to_small_cost_ratio: float,        # 小模型相对大模型单次推理成本比例（如 0.2）
    human_review_rate: float,              # 转人工复核比例（0~1）
    human_review_cost_per_item_yuan: float,  # 单次人工复核成本（元/条）
    review_pass_rate: float,               # 进入人工复核后最终合格交付率（人工修正/兜底后）
    rework_cost_per_failure_yuan: float,   # 每次漏检错误交付导致的下游返工/补救平均成本（元/次）
) -> dict:
    monthly_requests = requests_per_day * 30.0
    # 未走人工复核的请求按原始成功率交付，漏检部分 = 未复核比例 × 原始失败率
    unreviewed_share = 1.0 - human_review_rate
    effective_rate = unreviewed_share * raw_success_rate + human_review_rate * review_pass_rate
    unreviewed_fail_rate = unreviewed_share * (1.0 - raw_success_rate)

    monthly_effective = monthly_requests * effective_rate
    if monthly_effective <= 0:
        raise ValueError("有效请求数必须大于 0")

    # 缓存/小模型路由降本作用于算力租金，存储带宽不打折（保守口径）
    lever_multiplier = (1.0 - cache_hit_discount_ratio) * (
        (1.0 - routed_small_model_ratio) + routed_small_model_ratio * big_to_small_cost_ratio
    )
    adjusted_gpu_cost = monthly_gpu_cost_yuan * lever_multiplier
    adjusted_total_infra = adjusted_gpu_cost + monthly_storage_net_ops_yuan

    infra_per_1k_eff = adjusted_total_infra / monthly_effective * 1000.0
    human_per_1k_eff = (monthly_requests * human_review_rate * human_review_cost_per_item_yuan) / monthly_effective * 1000.0
    rework_per_1k_eff = (monthly_requests * unreviewed_fail_rate * rework_cost_per_failure_yuan) / monthly_effective * 1000.0
    total_per_1k_eff = infra_per_1k_eff + human_per_1k_eff + rework_per_1k_eff

    return {
        "scenario": scenario_name,
        "effective_rate_pct": round(effective_rate * 100, 2),
        "unreviewed_fail_rate_pct": round(unreviewed_fail_rate * 100, 2),
        "monthly_effective_requests": round(monthly_effective, 0),
        "adjusted_monthly_gpu_cost_yuan": round(adjusted_gpu_cost, 2),
        "monthly_infra_total_yuan": round(adjusted_total_infra, 2),
        "infra_cost_per_1k_effective_yuan": round(infra_per_1k_eff, 2),
        "human_review_cost_per_1k_effective_yuan": round(human_per_1k_eff, 2),
        "rework_cost_per_1k_effective_yuan": round(rework_per_1k_eff, 2),
        "total_cost_per_1k_effective_yuan": round(total_per_1k_eff, 2),
        "rework_share_pct": round(rework_per_1k_eff / total_per_1k_eff * 100, 1),
    }


def capacity_plan(user_peak_rps: float, avg_gpu_occupancy_s: float, target_utilization: float, continuous_batching_factor: float = 1.0) -> dict:
    """按第 24.3 节口径用单请求 GPU 纯占用时间（不含排队）算副本数，避免用含排队的平均等待做循环论证。"""
    if avg_gpu_occupancy_s <= 0 or target_utilization <= 0 or target_utilization > 1:
        raise ValueError("纯占用时间须 > 0，目标利用率须在 (0, 1] 内")
    single_gpu_capacity_rps = (1.0 / avg_gpu_occupancy_s) * continuous_batching_factor
    theoretical_min_replicas = user_peak_rps / single_gpu_capacity_rps
    recommended_replicas = theoretical_min_replicas / target_utilization
    return {
        "peak_requests_per_s": user_peak_rps,
        "avg_gpu_occupancy_seconds_no_queue": avg_gpu_occupancy_s,
        "continuous_batching_factor": continuous_batching_factor,
        "target_utilization": target_utilization,
        "theoretical_min_replicas": round(theoretical_min_replicas, 2),
        "recommended_replicas_with_util_headroom": round(recommended_replicas, 2),
        "recommended_gpu_count_ceiled": math.ceil(recommended_replicas),
    }


def main() -> None:
    print("== 1. 每千次有效请求总成本对比（演示参数：算力月租 12000 元、存储带宽 2000 元/月、单次复核 2.5 元、单次漏检返工 6 元） ==")
    common = dict(
        monthly_gpu_cost_yuan=12000.0,
        monthly_storage_net_ops_yuan=2000.0,
        requests_per_day=50000,
        big_to_small_cost_ratio=0.2,
        human_review_cost_per_item_yuan=2.5,
        review_pass_rate=0.98,
        rework_cost_per_failure_yuan=6.0,
    )
    scenarios = [
        cost_per_1k_effective(
            scenario_name="基线：全走大模型、无缓存路由、原始合格率 88%、转人工复核率 8%",
            raw_success_rate=0.88, cache_hit_discount_ratio=0.0, routed_small_model_ratio=0.0,
            human_review_rate=0.08, **common,
        ),
        cost_per_1k_effective(
            scenario_name="优化后：缓存命中折扣 + 60% 小模型路由 + 高质量微调使原始合格率升至 92%，转人工率降到 3%",
            raw_success_rate=0.92, cache_hit_discount_ratio=0.25, routed_small_model_ratio=0.60,
            human_review_rate=0.03, **common,
        ),
        cost_per_1k_effective(
            scenario_name="反例：盲目省人工把复核率砍到 0.5%（漏检大量流出），原始合格率仍 88% 不变",
            raw_success_rate=0.88, cache_hit_discount_ratio=0.0, routed_small_model_ratio=0.0,
            human_review_rate=0.005, **common,
        ),
    ]
    print(json.dumps(scenarios, ensure_ascii=False, indent=2))

    print("\n== 2. GPU 推理容量估算（对照 24.3 节 4 req/s 峰值、2 秒纯占用、70% 利用率算例） ==")
    print(json.dumps(capacity_plan(user_peak_rps=4.0, avg_gpu_occupancy_s=2.0, target_utilization=0.70, continuous_batching_factor=1.0),
                     ensure_ascii=False, indent=2))
    print("开启连续批处理且压测实测单卡等效吞吐提升 4 倍时：")
    print(json.dumps(capacity_plan(user_peak_rps=4.0, avg_gpu_occupancy_s=2.0, target_utilization=0.70, continuous_batching_factor=4.0),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
