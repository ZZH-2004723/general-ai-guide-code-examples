# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第19章配套：平台无关的轻量工作流引擎（幂等、断点恢复、重试边界、熔断、DLQ、人工门禁）。

纯 Python 标准库实现，无需第三方包与 API Key：
    python ch19/extra_workflow_engine.py
演示四个生产核心场景的确定性行为：
  1. 外部动作已执行但断点未落盘即崩溃 -> 从 checkpoint 恢复且幂等键阻止重复发信；
  2. 人工审批节点超时 -> 默认拒绝（不是默认通过），外部写计数保持 0；
  3. 400 参数错误不重试直达死信队列(DLQ)；503 抖动指数退避重试后成功；
  4. 连续 503 触发熔断器打开，后续请求不再打下游接口。
"""
from contextlib import closing
import json
import os
import random
import sqlite3
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError


class NodeError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code  # HTTP 语义状态码或内部码


class CircuitOpenError(NodeError):
    def __init__(self):
        super().__init__(499, "熔断器处于 OPEN 状态，拒绝调用下游")


RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}


class CircuitBreaker:
    def __init__(self, failure_threshold=3):
        self.failure_threshold = failure_threshold
        self.failures = 0
        self.state = "closed"

    def call(self, fn):
        if self.state == "open":
            raise CircuitOpenError()
        try:
            out = fn()
        except NodeError as exc:
            if exc.code in (500, 502, 503, 504):
                self.failures += 1
                if self.failures >= self.failure_threshold:
                    self.state = "open"
            raise
        self.failures = 0
        return out


class WorkflowRuntime:
    """管理幂等占位表、已执行副作用表与死信队列文件，全部落盘到 workdir。"""

    def __init__(self, workdir):
        self.workdir = workdir
        os.makedirs(workdir, exist_ok=True)
        self.db_path = os.path.join(workdir, "effects.db")
        self.dlq_path = os.path.join(workdir, "dlq.jsonl")
        self.ckpt_path = os.path.join(workdir, "checkpoint.json")
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute("CREATE TABLE IF NOT EXISTS idem_effects ("
                             "idem_key TEXT PRIMARY KEY, result TEXT, ts REAL)")
        self.node_exec_counts = {}  # 统计每个节点实际执行次数（用于证明断点恢复不重跑已成功节点）

    def run_once_idempotent(self, idem_key, action):
        """带外部副作用的幂等执行：先查已落盘结果；未落盘才执行动作并立即写入。"""
        with closing(sqlite3.connect(self.db_path, timeout=10)) as conn:
            row = conn.execute("SELECT result FROM idem_effects WHERE idem_key=?", (idem_key,)).fetchone()
            if row:
                return json.loads(row[0]), True  # True 表示命中幂等缓存、没有重复执行
            result = action()
            with conn:
                conn.execute("INSERT INTO idem_effects(idem_key, result, ts) VALUES (?,?,?)",
                             (idem_key, json.dumps(result, ensure_ascii=False), time.time()))
            return result, False

    def save_checkpoint(self, state, next_node):
        tmp = self.ckpt_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"state": state, "next_node": next_node}, f, ensure_ascii=False)
        os.replace(tmp, self.ckpt_path)  # 原子替换，避免写一半损坏 checkpoint

    def load_checkpoint(self):
        with open(self.ckpt_path, encoding="utf-8") as f:
            return json.load(f)

    def to_dlq(self, event):
        with open(self.dlq_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")


def retry_with_policy(fn, max_attempts=4, base_delay=0.05, cap_delay=0.4, timeout_s=2.0):
    """只重试网络抖动/限流(429/5xx)；4xx 参数/鉴权错误立即抛出不重试；带超时与指数退避抖动。"""
    attempt = 0
    history = []
    while True:
        attempt += 1
        t0 = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                out = pool.submit(fn).result(timeout=timeout_s)
            dt = time.perf_counter() - t0
            history.append({"attempt": attempt, "ok": True, "elapsed_ms": round(dt * 1000, 1)})
            return out, history
        except NodeError as exc:
            dt = round((time.perf_counter() - t0) * 1000, 1)
            retryable = exc.code in RETRYABLE_CODES
            history.append({"attempt": attempt, "ok": False, "code": exc.code, "retryable": retryable, "elapsed_ms": dt})
            if not retryable or attempt >= max_attempts:
                raise
            delay = min(cap_delay, base_delay * (2 ** (attempt - 1))) + random.Random(attempt).uniform(0, 0.01)
            history[-1]["sleep_s"] = round(delay, 4)
            time.sleep(delay)
        except FutureTimeoutError:
            if attempt >= max_attempts:
                raise NodeError(504, "节点执行超时且达到最大重试次数")


def human_approval_gate(state, timeout_default="reject"):
    """人工接管门禁：明确 approve 才放行；reject / timeout / 未确认一律默认拒绝。"""
    decision = state.get("approval_decision") or "timeout"
    if decision == "approve":
        return "approved"
    if decision == "reject":
        return "rejected_manual"
    return "rejected_timeout_default_reject" if timeout_default == "reject" else "hold"


def scenario_crash_resume_and_idempotency(base_dir):
    print("=== 场景1：崩溃断点恢复 + 外部发信幂等（副作用绝不重发）===")
    workdir = os.path.join(base_dir, "s1")
    rt = WorkflowRuntime(workdir)
    nodes = ["trigger_check", "retrieve_evidence", "prepare_notice", "send_external_email"]
    crash_injected = {"done": False}

    def external_send(state):
        # 模拟真实外部邮件网关：返回已发出的邮件回执
        return {"message_id": f"mail-{state['run_id']}", "to": state["recipient"]}

    # 精确模拟“外部副作用已发出且幂等回执已入库、但 workflow checkpoint 尚未来得及更新”就被强杀的窗口
    def run_once_then_crash(idem_key, action):
        with closing(sqlite3.connect(rt.db_path, timeout=10)) as conn:
            row = conn.execute("SELECT result FROM idem_effects WHERE idem_key=?", (idem_key,)).fetchone()
            if row:
                return json.loads(row[0]), True  # 第二次恢复时直接命中回执，不再调用外部发信
            receipt = action()
            with conn:
                conn.execute("INSERT INTO idem_effects(idem_key, result, ts) VALUES (?,?,?)",
                             (idem_key, json.dumps(receipt, ensure_ascii=False), time.time()))
        if not getattr(rt, "_crashed_once", False):
            rt._crashed_once = True
            raise RuntimeError("模拟进程在副作用完成后、checkpoint 落盘前被强杀")
        return receipt, False

    rt.run_once_idempotent = run_once_then_crash

    def run_flow(resume=False):
        if resume:
            ck = rt.load_checkpoint()
            state, start_idx = ck["state"], ck["next_node"]
        else:
            state = {"run_id": "R20261229", "recipient": "boss@example.com", "steps_done": []}
            start_idx = 0
        for idx in range(start_idx, len(nodes)):
            name = nodes[idx]
            rt.node_exec_counts[name] = rt.node_exec_counts.get(name, 0) + 1
            if name == "trigger_check":
                state["checked"] = True
            elif name == "retrieve_evidence":
                state["evidence"] = "projects.md#1"
            elif name == "prepare_notice":
                state["draft"] = "项目A进展简报草稿"
            elif name == "send_external_email":
                idem_key = f"{state['run_id']}:send_email"  # 业务唯一键幂等：重跑也用同一个 key
                res, hit_cache = rt.run_once_idempotent(idem_key, lambda: external_send(state))
                state["email_receipt"] = res
                state["hit_idem_cache"] = hit_cache
            state["steps_done"].append(name)
            rt.save_checkpoint(state, idx + 1)
        return state

    crashed = False
    try:
        run_flow(resume=False)
    except RuntimeError as exc:
        crashed = True
        print(f"  第一次运行崩溃：{exc}（checkpoint 里 next_node 仍指向 send_external_email）")
    assert crashed
    final_state = run_flow(resume=True)
    print(f"  第二次断点恢复完成：节点实际执行次数统计 = {rt.node_exec_counts}（前三个节点没有重跑）")
    print(f"  恢复时是否命中幂等缓存未重发邮件：hit_idem_cache={final_state['hit_idem_cache']}，message_id={final_state['email_receipt']['message_id']}")


def scenario_human_timeout(base_dir):
    print("\n=== 场景2：人工接管门禁（超时默认拒绝，不默认放行）===")
    for label, decision in [("审批人点击拒绝", "reject"), ("审批超时未处理(None)", None), ("审批人点击同意", "approve")]:
        st = {"approval_decision": decision}
        gate_result = human_approval_gate(st)
        external_writes = 1 if gate_result == "approved" else 0
        print(f"  {label}: gate={gate_result} -> 外部副作用执行次数={external_writes}")


def scenario_retry_and_dlq(base_dir):
    print("\n=== 场景3：重试边界（400不重试 vs 503重试）与死信队列 DLQ ===")
    rt = WorkflowRuntime(os.path.join(base_dir, "s3"))
    calls_400 = {"n": 0}

    def bad_param_call():
        calls_400["n"] += 1
        raise NodeError(400, "字段 amount 为负数，业务参数非法")

    try:
        retry_with_policy(bad_param_call)
    except NodeError as exc:
        rt.to_dlq({"event_id": "E-400", "code": exc.code, "attempts": calls_400["n"], "reason": str(exc)})
        print(f"  400 参数错误：实际调用 {calls_400['n']} 次（不重试），已写入 dlq.jsonl")

    flaky_calls = {"n": 0}

    def flaky_503_call():
        flaky_calls["n"] += 1
        if flaky_calls["n"] < 3:
            raise NodeError(503, "下游服务暂时不可用")
        return {"order_id": "OK-7788"}

    res, hist = retry_with_policy(flaky_503_call, max_attempts=4, base_delay=0.05)
    print(f"  503 网络抖动：共尝试 {flaky_calls['n']} 次后成功，结果={res}")
    print(f"  退避记录：{hist}")


def scenario_circuit_breaker():
    print("\n=== 场景4：熔断器（连续失败打开后不再放大下游压力）===")
    cb = CircuitBreaker(failure_threshold=3)
    downstream_calls = {"n": 0}

    def dead_service():
        downstream_calls["n"] += 1
        raise NodeError(503, "下游持续 503")

    for i in range(1, 6):
        try:
            cb.call(dead_service)
        except NodeError as exc:
            print(f"  第 {i} 次请求：抛 code={exc.code} ({exc})，当前熔断器 state={cb.state}，下游累计被调用 {downstream_calls['n']} 次")


def main():
    with tempfile.TemporaryDirectory(prefix="wf_engine_") as base_dir:
        scenario_crash_resume_and_idempotency(base_dir)
        scenario_human_timeout(base_dir)
        scenario_retry_and_dlq(base_dir)
        scenario_circuit_breaker()
    print("\n全部工作流可靠性场景演示完毕（临时目录已自动清理）。")


if __name__ == "__main__":
    main()
