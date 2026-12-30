# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第29章配套：云端 API vs 自研/私有化部署 TCO 与单位经济模型脚本。

原书 monthly_cost 只比较 Token 账单与 GPU 租金，容易漏掉私有化部署的硬件折旧、电力制冷、运维人力、
软件许可、数据治理、闲置率，以及云端 API 一侧的数据合规改造、人工兜底、供应商切换成本。
本脚本把这些项显式拆开，并保留原书 monthly_cost 函数作对照。

币种说明：内部统一按“美元/年”（USD/year）记账，参数均为教学假设值而非实时厂商报价；
人民币与美元换算须按读者查询当日的实际汇率自行调整（可用 CNY_PER_USD 常量换算展示）。
适用地区：通用企业测算框架（示例单价参考美国/国际云市场量级，非特定地区报价）。

依赖：仅 Python 3.8+ 标准库。
运行方式：python extra_tco_model.py
核验状态：已于 2026-12-29 在 Python 3.12.14（Windows，仅标准库）实跑通过。
"""
from __future__ import annotations

from typing import Dict

CNY_PER_USD = 7.2  # 仅作展示换算的教学假设汇率（2026-12-29 非实时牌价，实际以央行/银行牌价为准）


def monthly_cost(cloud_per_1m_tokens, monthly_tokens, gpu_hourly, hours):
    """原书云端 vs 本地 GPU 租金月度粗算（未含任何隐性成本）。"""
    cloud = cloud_per_1m_tokens * (monthly_tokens / 1_000_000)
    local = gpu_hourly * hours
    return cloud, local


def api_tco_annual(monthly_tasks: int, input_tokens: int, output_tokens: int,
                   price_in_per_1m: float, price_out_per_1m: float,
                   retry_rate: float = 0.15, cache_discount_ratio: float = 0.10,
                   human_review_rate: float = 0.20, review_minutes: float = 4.0,
                   labor_hourly_usd: float = 30.0,
                   annual_compliance_usd: float = 20_000.0,
                   annual_switching_amortized_usd: float = 10_000.0) -> Dict[str, float]:
    """云端 API 一年总拥有成本（含合规改造与供应商切换摊销）。"""
    raw_in_cost = monthly_tasks * input_tokens / 1e6 * price_in_per_1m * 12
    raw_out_cost = monthly_tasks * output_tokens / 1e6 * price_out_per_1m * 12
    # 重试推高调用量，缓存命中降低部分输入价格
    effective_api = (raw_in_cost * (1 - cache_discount_ratio) + raw_out_cost) * (1 + retry_rate)
    review_annual = monthly_tasks * 12 * human_review_rate * (review_minutes / 60.0) * labor_hourly_usd
    total = effective_api + review_annual + annual_compliance_usd + annual_switching_amortized_usd
    return {
        "api_bill": effective_api,
        "human_review": review_annual,
        "compliance": annual_compliance_usd,
        "switching_amortized": annual_switching_amortized_usd,
        "total": total,
        "per_task": total / (monthly_tasks * 12),
    }


def selfhost_tco_annual(gpu_count: int, gpu_capex_each: float, server_other_capex: float,
                        depreciation_years: float = 3.0, it_power_kw_each: float = 1.2,
                        pue: float = 1.4, electricity_usd_per_kwh: float = 0.12,
                        ops_fte: float = 0.5, ops_fte_salary_annual: float = 120_000.0,
                        software_license_annual: float = 5_000.0,
                        data_governance_annual: float = 10_000.0,
                        utilization: float = 0.60,
                        capacity_tasks_per_month_full: float = 40_000.0,
                        annual_tasks_demanded: float | None = None) -> Dict[str, float]:
    """私有化/本地 GPU 部署年度 TCO：实际完成任务数取 min(需求量, 产能上限)，避免拿闲置产能摊低单价。"""
    hardware_capex = gpu_count * gpu_capex_each + server_other_capex
    depreciation = hardware_capex / depreciation_years
    total_it_kw = gpu_count * it_power_kw_each  # 简化：非 GPU 主机功耗按差额计入 it_power_kw_each 口径
    facility_kw = total_it_kw * pue
    power_annual = facility_kw * 24 * 365 * electricity_usd_per_kwh
    ops_annual = ops_fte * ops_fte_salary_annual
    fixed_total = depreciation + power_annual + ops_annual + software_license_annual + data_governance_annual

    capacity_annual = capacity_tasks_per_month_full * 12 * utilization  # 利用率折算年产能
    served_annual = min(capacity_annual, annual_tasks_demanded) if annual_tasks_demanded is not None else capacity_annual
    return {
        "depreciation": depreciation,
        "power_facility": power_annual,
        "ops_labor": ops_annual,
        "software_license": software_license_annual,
        "data_governance": data_governance_annual,
        "fixed_total": fixed_total,
        "capacity_annual": capacity_annual,
        "served_annual": served_annual,
        "effective_utilization": served_annual / (capacity_tasks_per_month_full * 12),
        "per_task_served": fixed_total / served_annual if served_annual else float("inf"),
    }


def unit_economics(revenue_per_user_month: float, tasks_per_user_month: int,
                   cost_per_task: float, human_fallback_rate: float,
                   fallback_minutes: float, labor_hourly: float,
                   cac_amortized_month: float = 8.0, support_amortized_month: float = 3.0) -> Dict[str, float]:
    """单位经济：单用户月毛利 = 订阅收入 - 推理成本 - 人工兜底成本 - 获客摊销 - 售后摊销。"""
    inference_cost = tasks_per_user_month * cost_per_task
    fallback_cost = (tasks_per_user_month * human_fallback_rate
                     * (fallback_minutes / 60.0) * labor_hourly)
    total_cost = inference_cost + fallback_cost + cac_amortized_month + support_amortized_month
    margin = revenue_per_user_month - total_cost
    margin_rate = margin / revenue_per_user_month if revenue_per_user_month else 0.0
    return {
        "revenue": revenue_per_user_month, "inference": inference_cost,
        "fallback": fallback_cost, "overhead_amortized": cac_amortized_month + support_amortized_month,
        "total_cost": total_cost, "margin": margin, "margin_rate": margin_rate,
    }


def main() -> None:
    print("=== 1. 原书 monthly_cost 两种计费口径对照（USD） ===")
    for hours_label, h in [("包月独占 24*30=720 小时", 24 * 30), ("按需每天 2 小时 2*30=60 小时", 2 * 30)]:
        c, l = monthly_cost(15, 20_000_000, 0.8, h)
        print(f"{hours_label}：云端 API ${c:.0f}/月 vs GPU 租金 ${l:.0f}/月（均未含运维与合规）")

    print("\n=== 2. 年度完整 TCO 对比（教学假设参数，非厂商实时报价） ===")
    for label, tasks in [("低频探索期：2,000 任务/月", 2_000),
                         ("稳定成长期：20,000 任务/月", 20_000),
                         ("高负载期：80,000 任务/月", 80_000)]:
        api = api_tco_annual(monthly_tasks=tasks, input_tokens=2000, output_tokens=800,
                             price_in_per_1m=3.0, price_out_per_1m=15.0)
        # 私有化假设 4 张 GPU，理论满负荷每月可处理 40,000 任务；需求按 min(需求, 有效产能) 计实际完成量
        sh = selfhost_tco_annual(gpu_count=4, gpu_capex_each=25_000.0, server_other_capex=40_000.0,
                                 utilization=1.0, capacity_tasks_per_month_full=40_000.0,
                                 annual_tasks_demanded=tasks * 12)
        print(f"[{label}] 需求 {tasks:,}/月（{tasks*12:,}/年）：")
        print(f"  云端 API：账单 ${api['api_bill']:,.0f} + 人工复核 ${api['human_review']:,.0f} + 合规 ${api['compliance']:,.0f} + 切换摊销 ${api['switching_amortized']:,.0f} = 年 TCO ${api['total']:,.0f}（${api['per_task']:.3f}/任务）")
        print(f"  私有化 4 卡：年折旧 ${sh['depreciation']:,.0f} + 电力散热(PUE1.4) ${sh['power_facility']:,.0f} + 运维人力 ${sh['ops_labor']:,.0f} + 软件许可 ${sh['software_license']:,.0f} + 数据治理 ${sh['data_governance']:,.0f} = 固定年 TCO ${sh['fixed_total']:,.0f}；实际完成 {sh['served_annual']:,.0f} 任务/年（等效利用率 {sh['effective_utilization']:.0%}，${sh['per_task_served']:.3f}/任务）")

    print("\n=== 3. 单位经济：重度推理用户在补贴期低价 API 恢复原价后的毛利反转（USD/用户/月） ===")
    print("设定：月订阅收入 $50；每用户每月 500 次复杂任务（平均输入 4,000、输出 3,000 Token）；人工兜底率 5%、每次 3 分钟、时薪 $20；获客售后摊销 $8/月。")
    for label, price_out in [("补贴期低 API 单价（输入 $1 / 输出 $5 每百万Token）", 5.0),
                             ("恢复常规价（输入 $3 / 输出 $15 每百万Token）", 15.0)]:
        p_in = 1.0 if price_out < 10 else 3.0
        tmp = api_tco_annual(1000, 4000, 3000, p_in, price_out, retry_rate=0.15,
                             human_review_rate=0.0, annual_compliance_usd=0.0, annual_switching_amortized_usd=0.0)
        ue = unit_economics(revenue_per_user_month=50.0, tasks_per_user_month=500,
                            cost_per_task=tmp["per_task"], human_fallback_rate=0.05,
                            fallback_minutes=3.0, labor_hourly=20.0,
                            cac_amortized_month=5.0, support_amortized_month=3.0)
        print(f"[{label}] 单任务推理 ${ue['inference']/500:.4f} → 单用户月推理 ${ue['inference']:.2f} + 人工兜底 ${ue['fallback']:.2f} + 获客售后摊销 ${ue['overhead_amortized']:.2f} = 总成本 ${ue['total_cost']:.2f}；月收入 $50 时单位毛利 ${ue['margin']:+.2f}（毛利率 {ue['margin_rate']:+.1%}）")

    print(f"\n注：展示用参考汇率 1 USD ≈ {CNY_PER_USD} CNY（假设值，非 2026-12-29 实时牌价，请以银行当日牌价换算）。")


if __name__ == "__main__":
    main()
