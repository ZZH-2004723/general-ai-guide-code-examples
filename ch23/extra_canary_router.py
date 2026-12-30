# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""金丝雀灰度分流、A/B 实验对照与 kill switch 回退的纯 Python 模拟。

对应章节：第 23 章（23.4 发布策略、灰度与回滚）
核对日期：2026-12-29
下次复核：2027-06-30

运行方式：
    python -X utf8 extra_canary_router.py

关键口径区别（脚本把三者分开模拟）：
1. 金丝雀 Canary（灰度发布）：按用户 ID 稳定哈希分桶（同一用户始终落同一版本，体验一致），
   按梯度逐步放大流量，观察窗口内错误率 / P99 延迟 / 业务通过率任一超阈值即停止放量并切回旧版本。
   原书梯度口径：内部自测 -> 金丝雀 1% -> 5% -> 20% -> 全量 100%；回退通过配置中心改路由权重，
   无需重新部署，目标在一分钟内切回（本脚本用虚拟时钟模拟一次配置下发与生效耗时）。
2. A/B 测试：目的不是控风险而是对比效果，常用独立固定哈希盐将用户随机固定分为 A/B 两组（如 50/50），
   比较转化率或任务成功率，不随指标好坏自动把流量切过去。
3. kill switch（紧急停用开关）：功能级开关（如新上线的“自动执行工具”能力），一旦误伤或安全异常，
   立即关闭高风险动作只保留只读问答，无需等整个模型版本回滚。
"""

import hashlib
import json
import math


def hash_bucket(user_id: str, salt: str, buckets: int = 10000) -> float:
    """返回 [0, 100) 的稳定百分比桶号。"""
    h = hashlib.sha256(f"{salt}:{user_id}".encode("utf-8")).hexdigest()
    val = int(h[:12], 16) % buckets
    return val / buckets * 100.0


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def simulate_metrics(users: list[str], salt: str, pct: float, bad_stage: bool,
                     seed_offset: int = 0, internal_only: bool = False) -> dict:
    """在给定放量比例 pct 下取落在灰度桶内的真实样本用户，生成模拟延迟与错误观测。"""
    import random
    # 注意：同一用户在同一放量比例下命中灰度/对照必须完全确定（不按 seed_offset 改变桶归属）
    if internal_only:
        sampled = [f"internal-qa-{i:04d}" for i in range(600)]
    else:
        sampled = [u for u in users if hash_bucket(u, salt) < pct]
    rng = random.Random(1000 + seed_offset)
    if not sampled:
        return {"traffic_pct": pct, "sample_n": 0}

    latencies = []
    errors = 0
    task_fail = 0
    for _ in sampled:
        # bad_stage=True 模拟新版本在更大流量下暴露的数据库连接/显存退化问题
        if bad_stage:
            base = rng.gauss(1850, 420)
            err_p, fail_p = 0.06, 0.14
        else:
            base = rng.gauss(820, 140)
            err_p, fail_p = 0.004, 0.02
        latencies.append(max(50.0, base))
        if rng.random() < err_p:
            errors += 1
        if rng.random() < fail_p:
            task_fail += 1
    latencies.sort()
    n = len(latencies)
    return {
        "traffic_pct": pct,
        "sample_n": n,
        "error_rate_pct": round(errors / n * 100, 2),
        "task_fail_rate_pct": round(task_fail / n * 100, 2),
        "p50_ms": round(percentile(latencies, 50), 1),
        "p99_ms": round(percentile(latencies, 99), 1),
    }


def run_canary(users: list[str], salt: str = "canary-v3") -> dict:
    stages = [
        ("内部自测", 0.0, False),
        ("金丝雀 1%", 1.0, False),
        ("金丝雀 5%", 5.0, True),    # 5% 档模拟故障暴露 -> 触发自动停止与回退
        ("金丝雀 20%", 20.0, False),
        ("全量 100%", 100.0, False),
    ]
    # 阈值按业务 SLO 配置（示例值）
    threshold = {"max_error_rate_pct": 1.0, "max_p99_ms": 1500.0, "max_task_fail_rate_pct": 5.0}
    records = []
    rolled_back = False
    for idx, (label, pct, bad) in enumerate(stages):
        # 若前面已回滚，后续梯度不再推进
        if rolled_back:
            records.append({"stage": label, "skipped": True, "reason": "前序梯度已回滚，不继续放量"})
            continue
        m = simulate_metrics(users, salt, pct, bad, seed_offset=idx, internal_only=(idx == 0))
        breached = (m.get("error_rate_pct", 0) > threshold["max_error_rate_pct"]
                    or m.get("p99_ms", 0) > threshold["max_p99_ms"]
                    or m.get("task_fail_rate_pct", 0) > threshold["max_task_fail_rate_pct"])
        entry = {"stage": label, **m, "threshold_breached": breached}
        if breached:
            # 一键回退：配置中心把灰度权重直接设为 0（无需重新部署权重文件）
            switch_seconds = 2.35  # 模拟配置下发 + 路由热生效耗时（SLA 要求 < 60 秒，即一分钟内）
            entry["action"] = "停止放量并一键切回旧版本"
            entry["rollback_time_s_simulated"] = switch_seconds
            entry["meets_60s_rollback_sla"] = switch_seconds < 60.0
            entry["effective_canary_pct_after_rollback"] = 0.0
            rolled_back = True
        else:
            entry["action"] = "指标达标，观察期结束后进入下一梯度"
        records.append(entry)
    return {"thresholds": threshold, "stages": records}


def compare_ab_and_killswitch(users: list[str]) -> dict:
    # A/B：用独立盐做 50/50 固定随机分桶，比较两组业务转化率，不做自动回滚
    a_users = [u for u in users if hash_bucket(u, "ab-exp-2026") < 50.0]
    b_users = [u for u in users if hash_bucket(u, "ab-exp-2026") >= 50.0]
    import random
    rng = random.Random(99)
    a_conv = sum(1 for _ in a_users if rng.random() < 0.32)
    b_conv = sum(1 for _ in b_users if rng.random() < 0.36)
    # 同一用户在灰度与 A/B 两个实验里不应互相抢桶：由不同 salt 隔离（如要避免叠加干扰可设互斥实验层）
    ks = {
        "feature": "自动执行退款工具",
        "trigger": "抽检发现该工具误调用率升至 1.8%（超过 0.5% 安全阈值）",
        "kill_switch_action": "立即把 feature_flag.auto_refund 置 false，只保留查询与草稿能力",
        "propagation_s_simulated": 0.42,
        "model_version_changed": False,
    }
    return {
        "ab_test": {
            "purpose": "对比效果而非控发布风险，固定分桶不随单批指标自动跳变",
            "group_A_size": len(a_users), "group_A_conversion_pct": round(a_conv / len(a_users) * 100, 2),
            "group_B_size": len(b_users), "group_B_conversion_pct": round(b_conv / len(b_users) * 100, 2),
        },
        "kill_switch": ks,
    }


def main() -> None:
    # 生成 200,000 个模拟用户 ID，使 1% 桶也有约 2000 样本可观察
    users = [f"user-{i:06d}" for i in range(200_000)]
    out = {
        "user_hash_consistency_check": all(hash_bucket("user-000042", "canary-v3") == hash_bucket("user-000042", "canary-v3")
                                           for _ in range(5)),
        "canary_rollout_simulation": run_canary(users),
        "ab_and_kill_switch": compare_ab_and_killswitch(users),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
