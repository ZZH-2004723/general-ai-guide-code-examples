# 第18章 ReAct 工具循环、MCP 通信与子智能体编排实测记录

- 对应章节：第 18 章（18.2 ReAct 与 Function Calling、18.3 Skill 与 MCP、18.4 多智能体与护栏）
- 配套脚本：代码仓库 `ch18/extra_react_loop.py` 与 `ch18/extra_mcp_multiagent_demo.py`（GitHub: https://github.com/ZZH-2004723/general-ai-guide-code-examples ）
- 核对日期：2026-12-29
- 下次复核：2027-06-30
- 运行环境：Windows x64，Python 3.12.14（MSC v.1944 64 bit，dsh-primary-runtime）；离线自检仅用标准库，MCP 演示通过 `subprocess.Popen` 拉起真实子进程走 stdin/stdout 交换 JSON-RPC 2.0 消息。

## 1. Function Calling / ReAct 离线自检

命令：`python -X utf8 ch18/extra_react_loop.py --self-test`（退出码 0）

```text
=== 1. AST 计算器安全测试 ===
                                    '25 * 2' -> 50
                              '(10 + 4) / 3' -> 4.666666666666667
       "__import__('os').system('echo bad')" -> 计算被拒绝：不允许的表达式节点：Call，只允许数字和四则运算
                                    '10 / 0' -> 计算被拒绝：除数不能为 0

=== 2. 离线模拟正常两轮工具调用（先查天气再计算）===
{
  "status": "completed",
  "answer": "北京现在 25℃，温度乘以 2 等于 50。",
  "trace": [
    {
      "step": 1,
      "type": "tool",
      "name": "get_weather",
      "arguments": "{\"city\": \"北京\"}",
      "result": "25℃，晴",
      "tool_call_id": "call_1"
    },
    {
      "step": 2,
      "type": "tool",
      "name": "calculator",
      "arguments": "{\"expression\": \"25 * 2\"}",
      "result": "50",
      "tool_call_id": "call_2"
    },
    {
      "step": 3,
      "type": "final",
      "finish_reason": "stop"
    }
  ]
}

=== 3. MAX_STEPS=1 熔断测试 ===
{
  "status": "incomplete",
  "reason": "max_steps_exceeded",
  "answer": "已达最大步数 1，暂停自动循环并交由人工检查。",
  "trace": [
    {
      "step": 1,
      "type": "tool",
      "name": "get_weather",
      "arguments": "{\"city\": \"北京\"}",
      "result": "25℃，晴",
      "tool_call_id": "call_1"
    }
  ]
}

=== 4. 参数 Schema 校验与非法 JSON 容错测试 ===
  缺必填参数 city: {"error": "参数校验失败：缺少必填参数：city"}
  非法 JSON 字符串: {"error": "arguments 不是合法 JSON：Expecting property name enclosed in double quotes"}

全部离线自检断言通过。
```

验证要点：AST 白名单拒绝了函数调用 `__import__` 与除零；assistant 的 `tool_calls` 原消息先进入历史，随后每条 `role="tool"` 消息带配对的 `tool_call_id`（`call_1`、`call_2`）；`max_steps=1` 触发结构化未完成返回 `reason="max_steps_exceeded"`。

## 2. 缺 API Key 时请求在线模型的优雅退出

测试时清空 `OPENAI_API_KEY` 与 `DEEPSEEK_API_KEY` 环境变量后运行 `python -X utf8 ch18/extra_react_loop.py --api`：

```text
未检测到 API Key，跳过在线模型测试（以退出码 0 正常结束）。
请设置环境变量 OPENAI_API_KEY（或 DEEPSEEK_API_KEY），可选设置 OPENAI_BASE_URL 与 OPENAI_MODEL。
```

若已安装 `openai` SDK 并配置好环境变量（`OPENAI_API_KEY`、可选 `OPENAI_BASE_URL`、可选 `OPENAI_MODEL`），加上 `--api` 即走真实模型调用；真实模型的下一步分支由概率生成决定，运行轨迹可能与教学脚本不同。

## 3. MCP client-server 联调与子智能体编排模拟

命令：`python -X utf8 ch18/extra_mcp_multiagent_demo.py`（退出码 0）

```text
=== 1. MCP client-server 离线联调（tools/list + tools/call）===
从 MCP Server 发现 3 个工具并转为 Function Calling schema：['search_profile', 'get_calendar', 'create_todo']
错误令牌调用服务端被拒：MCP 鉴权失败：无效令牌
正确令牌查 2026-12-23 日历：{'date': '2026-12-23', 'events': ['10:00 周例会', '15:00 交付物复核']}

--- 写入工具 create_todo 三重确认流程 ---
人工未批准（客户端门禁拦截 confirmed=False）：{'need_human': True, 'pending': {'title': '整理交付物', 'due': '2026-12-17'}, 'note': '已挂起为草稿，未写入外部待办库'}
人工批准后（approved=True -> confirmed=True）：{'need_human': False, 'created': {'title': '整理交付物', 'due': '2026-12-17'}, 'total_created_in_server': 1}

=== 2. 子智能体并行 vs 单智能体串行的耗时与 Token 成本对比 ===
独立并行子任务：单智能体串行总耗时 0.486s，4 个子智能体并行总耗时 0.143s；Token 合计 串行 1240 vs 并行 1560（并行子智能体各自加载契约开销更高）
强顺序线性任务：单智能体直接做 Token 约 570；拆成 3 个串行子智能体后交接契约叠加 Token 约 930（放大 1.63 倍）且无法并行提速
=== 3. 多 Agent 治理：无门禁 vs 有门禁的并发写入与重复扣费模拟 ===
  无幂等去重：收到 10 次重复子任务指派，实际执行 10 次，总 Token=2100（重复扣费 840）
  幂等去重+预算闸门：去重后仅 6 个唯一任务，实际执行 6 次，总 Token=1260（上限 1600）
  无隔离共享字典并发写：4 个子智能体只有 1 份结果幸存 -> [子3]
  上下文与输出槽隔离 + 主管合并：4 份结果完整保留 -> [子0]结论 [子1]结论 [子2]结论 [子3]结论
```

注意第 3 节模拟并发写字典时结果可能随线程调度不同而变化（本机一次跑出只剩 `[子3]`，另一次跑出只剩别的某一个——这正是竞态“不可复现地丢更新”的含义）；而加上输出槽隔离与主管合并后，四份结果始终完整保留。墙钟耗时与 QPS 为本机单次实测小样本数值，仅用于展示“并行总时延取最长分支”与“子智能体上下文隔离但契约开销放大 Token”的机制。
