# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第18章配套：MCP client-server 最小通信与安全门禁 + 子智能体/多 Agent 编排模拟。

全部使用 Python 标准库离线运行，无需 API Key：
    python ch18/extra_mcp_multiagent_demo.py
内部子进程模式（由客户端自动拉起，不要手动调用）：
    python ch18/extra_mcp_multiagent_demo.py --mcp-server
"""
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time

SERVER_TOKEN = "demo-local-token-2026"
CALENDAR = {"2026-12-23": ["10:00 周例会", "15:00 交付物复核"]}
DOCS = {
    "projects.md#1": "项目A截止日期：2026-12-20",
    "notes.md#1": "例会纪要补充交付规范：正式提交须随附逐项核对验收标准的检查清单",
    "notes.md#2": "交给我「整理项目A交付物并核对验收标准」，截止前三天完成初稿",
}


def mcp_server_loop():
    """MCP 服务端最小实现：通过 stdin/stdout 逐行处理 JSON-RPC 2.0 消息。"""
    todos_created = []

    def list_tools():
        return {"tools": [
            {"name": "search_profile", "description": "只读检索个人资料块",
             "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
            {"name": "get_calendar", "description": "只读查询指定日期日历安排",
             "inputSchema": {"type": "object", "properties": {"date": {"type": "string"}}, "required": ["date"]}},
            {"name": "create_todo", "description": "创建外部待办（有副作用，未确认只能生成草稿）",
             "inputSchema": {"type": "object", "properties": {"title": {"type": "string"}, "due": {"type": "string"},
                                                             "confirmed": {"type": "boolean"}}, "required": ["title", "due"]}},
        ]}

    def call_tool(name, args, ctx):
        # 服务端侧鉴权：没有合法令牌直接拒绝（MCP Server 不等于天然可信）
        if ctx.get("auth_token") != SERVER_TOKEN:
            return {"error": "MCP 鉴权失败：无效令牌"}
        if name == "search_profile":
            hits = [f"{k}: {v}" for k, v in DOCS.items() if "截止" in args.get("query", "") or True][:2]
            return {"content": hits}
        if name == "get_calendar":
            return {"date": args.get("date"), "events": CALENDAR.get(args.get("date"), [])}
        if name == "create_todo":
            # 服务端侧双重拦截：即使客户端漏了审批闸门，未 confirmed 也不写库
            if not args.get("confirmed"):
                return {"need_human": True, "pending": {"title": args.get("title"), "due": args.get("due")},
                        "note": "已挂起为草稿，未写入外部待办库"}
            item = {"title": args["title"], "due": args["due"]}
            todos_created.append(item)
            return {"need_human": False, "created": item, "total_created_in_server": len(todos_created)}
        return {"error": f"未知工具：{name}"}

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        method = req.get("method")
        if method == "initialize":
            resp = {"protocolVersion": "2024-11-05", "serverInfo": {"name": "profile-mcp-demo", "version": "1.0"}}
        elif method == "tools/list":
            resp = list_tools()
        elif method == "tools/call":
            p = req.get("params", {})
            resp = call_tool(p.get("name"), p.get("arguments", {}), p.get("_meta", {}))
        else:
            resp = {"error": f"不支持的方法 {method}"}
        out = {"jsonrpc": "2.0", "id": req.get("id"), "result": resp}
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
        sys.stdout.flush()


class MiniMCPClient:
    """MCP 客户端连接器：启动 Server 子进程、发现工具、转发 tools/call 请求。"""

    def __init__(self):
        self.proc = subprocess.Popen([sys.executable, "-X", "utf8", os.path.abspath(__file__), "--mcp-server"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf-8", bufsize=1)
        self._next_id = 1
        self._rpc("initialize", {"protocolVersion": "2024-11-05"})
        self.tools = self._rpc("tools/list", {})["tools"]

    def _rpc(self, method, params):
        rid = self._next_id
        self._next_id += 1
        payload = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        resp = json.loads(line)
        assert resp["id"] == rid
        return resp["result"]

    def to_openai_tools_schema(self):
        """把 MCP tools/list 自动转成 Function Calling tools 格式。"""
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                  "parameters": t["inputSchema"]}} for t in self.tools]

    def call_tool(self, name, args, approved=False, token=SERVER_TOKEN):
        """客户端 Harness 门禁：有副作用工具先查人工审批，再带鉴权令牌发给 Server。"""
        need_approval = name in {"create_todo"}
        if need_approval and not approved:
            args = dict(args)
            args["confirmed"] = False
        elif need_approval and approved:
            args = dict(args)
            args["confirmed"] = True
        result = self._rpc("tools/call", {"name": name, "arguments": args,
                                          "_meta": {"auth_token": token}})
        return result

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


# ---------------- 子智能体与多 Agent 编排模拟 ----------------

def worker_subagent(task_name, contract, unit_latency=0.04):
    """每个子智能体在独立上下文里执行任务；模拟耗时与 Token 账本。"""
    work_units = contract["steps"]
    trace = []
    tokens = contract["prompt_overhead_tokens"]
    for i in range(work_units):
        time.sleep(unit_latency)  # 模拟一次模型/工具步骤耗时
        tokens += 90
        trace.append(f"{task_name}:step{i + 1}")
    return {"task": task_name, "summary": f"{task_name}完成", "tokens": tokens,
            "trace_len": len(trace), "parent_ctx_written": None}


def simulate_delegation_hazards():
    print("=== 3. 多 Agent 治理：无门禁 vs 有门禁的并发写入与重复扣费模拟 ===")
    tasks = [f"子任务{i}" for i in range(6)]
    # 不设幂等与预算去重：3 个派发源重复派发前 4 个任务，总执行 10 次子任务
    duplicated = tasks + tasks[:4]
    naive_results = list(map(lambda t: worker_subagent(t, {"steps": 1, "prompt_overhead_tokens": 120}), duplicated))
    naive_tokens = sum(r["tokens"] for r in naive_results)

    # 有门禁：任务契约声明幂等键 task_id、预算上限 max_tokens、子智能体不可再向下委派(depth=1)
    seen_keys = set()
    unique_tasks = []
    for t in duplicated:
        if t not in seen_keys:
            seen_keys.add(t)
            unique_tasks.append(t)
    budget_cap_tokens = 1600
    guarded_results = []
    spent = 0
    for t in unique_tasks:
        r = worker_subagent(t, {"steps": 1, "prompt_overhead_tokens": 120})
        if spent + r["tokens"] > budget_cap_tokens:
            guarded_results.append({"task": t, "skipped": "预算熔断", "tokens": 0})
            continue
        spent += r["tokens"]
        guarded_results.append(r)
    print(f"  无幂等去重：收到 10 次重复子任务指派，实际执行 {len(naive_results)} 次，总 Token={naive_tokens}（重复扣费 {naive_tokens - sum(r['tokens'] for r in naive_results[:6])}）")
    print(f"  幂等去重+预算闸门：去重后仅 {len(unique_tasks)} 个唯一任务，实际执行 {sum(1 for r in guarded_results if not r.get('skipped'))} 次，总 Token={spent}（上限 {budget_cap_tokens}）")

    # 共享文件并发写冲突演示（最后写入者覆盖先写者） vs 隔离文件+主管合并
    shared_doc = {"notes": ""}
    def unsafe_writer(idx):
        old = shared_doc["notes"]
        time.sleep(0.02)
        shared_doc["notes"] = (old + f"[子{idx}]" if old else f"[子{idx}]")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(unsafe_writer, range(4)))
    print(f"  无隔离共享字典并发写：4 个子智能体只有 1 份结果幸存 -> {shared_doc['notes']}")

    isolated_outputs = {}
    def safe_worker(idx):
        local_report = f"[子{idx}]结论"  # 子智能体只写自己的局部结果槽位
        time.sleep(0.02)
        isolated_outputs[f"sub_{idx}"] = local_report
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(safe_worker, range(4)))
    merged = " ".join(isolated_outputs[k] for k in sorted(isolated_outputs))
    print(f"  上下文与输出槽隔离 + 主管合并：4 份结果完整保留 -> {merged}")


def main():
    print("=== 1. MCP client-server 离线联调（tools/list + tools/call）===")
    client = MiniMCPClient()
    try:
        converted = client.to_openai_tools_schema()
        print(f"从 MCP Server 发现 {len(client.tools)} 个工具并转为 Function Calling schema："
              f"{[t['function']['name'] for t in converted]}")
        bad_auth = client.call_tool("get_calendar", {"date": "2026-12-23"}, token="wrong-token")
        print(f"错误令牌调用服务端被拒：{bad_auth['error']}")
        cal = client.call_tool("get_calendar", {"date": "2026-12-23"})
        print(f"正确令牌查 2026-12-23 日历：{cal}")

        print("\n--- 写入工具 create_todo 三重确认流程 ---")
        r_unapproved = client.call_tool("create_todo", {"title": "整理交付物", "due": "2026-12-17"}, approved=False)
        print(f"人工未批准（客户端门禁拦截 confirmed=False）：{r_unapproved}")
        r_approved = client.call_tool("create_todo", {"title": "整理交付物", "due": "2026-12-17"}, approved=True)
        print(f"人工批准后（approved=True -> confirmed=True）：{r_approved}")
    finally:
        client.close()

    print("\n=== 2. 子智能体并行 vs 单智能体串行的耗时与 Token 成本对比 ===")
    # 场景A：4 个真正独立的子任务（如分别核对 4 个无关项目）——适合拆子智能体
    t0 = time.perf_counter()
    seq_res = [worker_subagent(f"独立核对{i}", {"steps": 3, "prompt_overhead_tokens": 40}) for i in range(4)]
    seq_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(worker_subagent, f"独立核对{i}", {"steps": 3, "prompt_overhead_tokens": 120}) for i in range(4)]
        par_res = [f.result() for f in futs]
    par_wall = time.perf_counter() - t1
    print(f"独立并行子任务：单智能体串行总耗时 {seq_wall:.3f}s，4 个子智能体并行总耗时 {par_wall:.3f}s；"
          f"Token 合计 串行 {sum(r['tokens'] for r in seq_res)} vs 并行 {sum(r['tokens'] for r in par_res)}（并行子智能体各自加载契约开销更高）")

    # 场景B：强顺序依赖的简单线性任务（A的结果直接喂给B喂给C）——不适合拆子智能体
    lin_steps = 3
    single_tokens = 300 + lin_steps * 90  # 共享上下文只加载一次公共提示
    sub_tokens = sum(220 + 90 for _ in range(lin_steps))  # 每换一个子智能体都要重述目标契约与交接摘要
    print(f"强顺序线性任务：单智能体直接做 Token 约 {single_tokens}；拆成 {lin_steps} 个串行子智能体后交接契约叠加 Token 约 {sub_tokens}（放大 {sub_tokens/single_tokens:.2f} 倍）且无法并行提速")

    simulate_delegation_hazards()


if __name__ == "__main__":
    if "--mcp-server" in sys.argv:
        mcp_server_loop()
    else:
        main()
