# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""限流、并发槽位、指数退避、熔断与优雅降级的纯 Python 离散时间模拟。

对应章节：第 23 章（23.3 网关治理、缓存、降级与观测）
核对日期：2026-12-29
下次复核：2027-06-30

运行方式（零第三方依赖、固定步长虚拟时钟、不真正 sleep，输出确定可复现）：
    python -X utf8 extra_rate_limit_backoff.py

模型说明：
- 令牌桶（Token Bucket）：每用户桶容量 capacity，每秒补充 rate 个令牌；桶空即触发限流（HTTP 429）。
- 并发槽位与有界队列（背压 backpressure）：限制同时在途的模型请求数 max_in_flight，其余进入有界队列；
  队列满则直接拒绝（HTTP 503），防止无限排队把显存和内存拖垮。
- 指数退避 + 随机抖动（jitter）：偶发抖动第 k 次重试等待 base*2^(k-1) + uniform(0, jitter_max)，设次数上限；
  已确认下游持续故障时不盲目狂重试，直接交给熔断与降级。
- 熔断器（Circuit Breaker）：最近 window_size 次下游调用失败占比达到 failure_threshold 时跳闸，
  冷却 open_seconds 秒期间直接走降级路径（备用模型 -> 检索原文/模板兜底），给下游恢复时间；冷却结束半开试探一次。
  注意区分：故障熔断保护系统稳定性；预算超限停调（预算配额阀门）控制的是花费上限，两者不是一回事。
"""

import json
import random
from collections import Counter


class TokenBucket:
    def __init__(self, rate_per_s: float, capacity: int):
        self.rate = rate_per_s
        self.capacity = capacity
        self.tokens = float(capacity)
        self.last_t = 0.0

    def allow(self, t: float) -> bool:
        dt = max(0.0, t - self.last_t)
        self.tokens = min(self.capacity, self.tokens + dt * self.rate)
        self.last_t = t
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


class CircuitBreaker:
    def __init__(self, window_size: int = 20, failure_ratio: float = 0.5, open_seconds: float = 15.0):
        self.window_size = window_size
        self.failure_ratio = failure_ratio
        self.open_seconds = open_seconds
        self.recent_ok: list[bool] = []
        self.open_until = -1.0
        self.half_open_trials = 0

    def is_open(self, t: float) -> bool:
        if self.open_until < 0:
            return False
        if t >= self.open_until:
            # 冷却到期进入半开，只放行少量试探流量
            self.open_until = -2.0  # -2 表示半开状态
            self.recent_ok.clear()
            return False
        return True

    def allow_call(self, t: float) -> bool:
        if self.is_open(t):
            return False
        if self.open_until == -2.0:
            # 半开状态：限制并发试探数，本模型用简单放行并由 record 裁决
            return True
        return True

    def record(self, t: float, ok: bool) -> bool:
        """记录结果；返回本次调用后是否新触发了跳闸。"""
        if self.open_until == -2.0:  # 半开试探
            if ok:
                self.open_until = -1.0
                self.recent_ok.clear()
                return False
            self.open_until = t + self.open_seconds
            self.recent_ok.clear()
            return True
        self.recent_ok.append(ok)
        if len(self.recent_ok) > self.window_size:
            self.recent_ok.pop(0)
        if len(self.recent_ok) == self.window_size:
            fail_ratio = 1.0 - (sum(1 for x in self.recent_ok if x) / self.window_size)
            if fail_ratio >= self.failure_ratio:
                self.open_until = t + self.open_seconds
                self.recent_ok.clear()
                return True
        return False


def fallback_chain(t: float, stats: Counter, trace: list[str]) -> None:
    """优雅降级阶梯：首选模型不可用 -> 备用模型（若其健康） -> 检索原文/模板兜底，并明确告知用户。"""
    backup_healthy = not (22.0 <= t <= 32.0)  # 模拟备用模型在部分时段也短暂拥塞
    if backup_healthy:
        stats["fallback_backup_success"] += 1
        if len(trace) < 16 and int(t * 10) % 25 == 0:
            trace.append(f"t={t:6.2f}s 主模型不可用 -> 切换备用模型生成成功（已标记备用模型回答）")
    else:
        stats["fallback_template_answer"] += 1
        if len(trace) < 16:
            trace.append(f"t={t:6.2f}s 主模型与备用模型均繁忙 -> 返回检索原文与模板兜底（明确提示服务繁忙）")


def simulate(hour_s: float = 120.0, rate_per_user_s: float = 2.0, bucket_cap: int = 8,
             max_in_flight: int = 4, queue_limit: int = 6, seed: int = 7, dt: float = 0.05) -> dict:
    rng = random.Random(seed)
    bucket = TokenBucket(rate_per_s=rate_per_user_s, capacity=bucket_cap)
    breaker = CircuitBreaker(window_size=20, failure_ratio=0.5, open_seconds=15.0)
    stats = Counter()
    trace: list[str] = []

    active_until: list[float] = []  # 在途槽位完成时刻
    queue: list[float] = []         # 排队请求的到达时刻（FIFO）
    arrival_interval = 0.2          # 到达速率 5 req/s（高于限流均值 2 req/s，制造过载洪峰）
    next_arrival = 0.0
    max_queue_len = 0
    total_ticks = int(hour_s / dt) + int(60.0 / dt)  # 预留排空时间

    def serve_one(start_t: float) -> None:
        """在已拿到并发槽位时执行一次模型调用（含有限重试逻辑与熔断记录）。"""
        down = 20.0 <= start_t <= 55.0  # 主模型持续故障窗口
        transient_fail = rng.random() < 0.10
        retries = 0
        ok = not down and not transient_fail
        while not ok and not down and retries < 2:
            # 指数退避 + 抖动（此处只累计退避次数指标，不把模拟时钟拉长）
            _backoff = 0.5 * (2 ** retries) + rng.uniform(0.0, 0.3)
            retries += 1
            stats["transient_retries_with_backoff"] += 1
            ok = rng.random() > 0.15  # 重试后大概率成功

        service_s = 1.0
        active_until.append(start_t + service_s)
        if ok:
            stats["primary_success"] += 1
            breaker.record(start_t, True)
        else:
            stats["primary_failed"] += 1
            tripped = breaker.record(start_t, False)
            if tripped:
                stats["circuit_tripped_count"] += 1
                trace.append(f"t={start_t:6.2f}s 窗口失败率超阈值 -> 熔断器跳闸 {breaker.open_seconds:.0f}s，请求转入降级")
            fallback_chain(start_t, stats, trace)

    for tick in range(total_ticks):
        t = tick * dt
        # 1. 释放在途完成的槽位
        active_until = [ft for ft in active_until if ft > t + 1e-9]
        max_queue_len = max(max_queue_len, len(queue))
        # 2. 队列补位进入空闲槽位
        while queue and len(active_until) < max_in_flight:
            arrive_t = queue.pop(0)
            stats["queue_waited_count"] += 1
            stats["queue_total_wait_s"] += (t - arrive_t)
            serve_one(t)
        # 3. 产生新请求（在 hour_s 之前）
        if t + 1e-9 >= next_arrival and next_arrival < hour_s:
            while next_arrival <= t + 1e-9:
                next_arrival += arrival_interval
            stats["arrived_total"] += 1
            # 第一关：令牌桶限流
            if not bucket.allow(t):
                stats["rate_limited_429"] += 1
                if len(trace) < 6:
                    trace.append(f"t={t:6.2f}s 单用户令牌桶耗尽 -> HTTP 429 限流")
                continue
            # 第二关：熔断打开期间直接走降级阶梯（不占主模型槽位）
            if breaker.open_until >= 0 and t < breaker.open_until:
                stats["circuit_open_rejected_to_fallback"] += 1
                fallback_chain(t, stats, trace)
                continue
            # 第三关：并发槽位与有界队列
            if len(active_until) < max_in_flight and not queue:
                serve_one(t)
            elif len(queue) < queue_limit:
                queue.append(t)
            else:
                stats["backpressure_queue_full_503"] += 1

    # 排空统计
    served = stats["primary_success"] + stats["primary_failed"]
    stats["requests_admitted_to_slots"] = served
    stats["queue_max_observed"] = min(queue_limit, max_queue_len)
    stats["queue_total_wait_s"] = round(stats["queue_total_wait_s"], 2)
    return {
        "params": {
            "duration_s": hour_s, "token_bucket_rate_per_s": rate_per_user_s, "bucket_capacity": bucket_cap,
            "max_in_flight_slots": max_in_flight, "queue_limit": queue_limit, "arrival_rate_per_s": round(1.0 / arrival_interval, 2),
            "downstream_failure_window_s": [20.0, 55.0], "seed": seed,
        },
        "stats": dict(stats),
        "sample_events": trace[:16],
    }


def main() -> None:
    print(json.dumps(simulate(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
