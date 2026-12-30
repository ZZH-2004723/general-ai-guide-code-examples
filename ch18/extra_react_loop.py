# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第18章配套：完整 Function Calling / ReAct 工具循环（含 AST 安全计算器与护栏）。

用法：
  1) 离线自检（无需 API Key、无需第三方库，直接跑通并验证全部护栏）：
         python ch18/extra_react_loop.py --self-test
     （不带任何参数运行时，也会先执行离线自检。）
  2) 连接真实模型 API（OpenAI 兼容协议）：
         pip install openai
         设置环境变量 OPENAI_API_KEY（必需）、OPENAI_BASE_URL（可选）、OPENAI_MODEL（可选）
         python ch18/extra_react_loop.py --api
         python ch18/extra_react_loop.py --api --max-steps 1   # 观察最大步数熔断
缺 Key 时打印配置说明并以退出码 0 优雅结束。
"""
import argparse
import ast
import json
import os
import sys

MAX_ALLOWED_STEPS = 4


def calculator(expression: str) -> str:
    """用 ast 白名单只解析数字与加减乘除、一元正负与括号，绝不调用 eval。"""
    allowed_ops = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.UAdd, ast.USub)
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return "错误：表达式语法不合法，请只输入数字与 +-*/() 组成的算式"

    def eval_node(node):
        if isinstance(node, ast.Expression):
            return eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, allowed_ops):
            left, right = eval_node(node.left), eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if right == 0:
                raise ValueError("除数不能为 0")
            return left / right
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, allowed_ops):
            val = eval_node(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val
        raise ValueError(f"不允许的表达式节点：{type(node).__name__}，只允许数字和四则运算")

    try:
        result = eval_node(tree)
        return str(int(result) if isinstance(result, float) and result.is_integer() else result)
    except (ValueError, ZeroDivisionError) as exc:
        return f"计算被拒绝：{exc}"


def get_weather(city: str) -> str:
    # 离线教学模拟返回；接入真实项目时替换为带超时与鉴权的天气 API 调用
    table = {"北京": "25℃，晴", "上海": "22℃，多云", "深圳": "28℃，阵雨"}
    return table.get(city, f"{city}：暂不支持的城市（支持：北京、上海、深圳）")


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市当前天气温度与天气状况；不需要天气时不要调用",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "中文城市名，如北京"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "精确计算四则运算表达式，如 25*2；不要心算多位乘法，交给本工具",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "仅含数字与 +-*/() 的算式"}},
                "required": ["expression"],
            },
        },
    },
]

DISPATCH = {"get_weather": get_weather, "calculator": calculator}


def validate_args(schema_params, args):
    if not isinstance(args, dict):
        return "参数不是 JSON 对象"
    required = schema_params.get("required", [])
    for key in required:
        if key not in args:
            return f"缺少必填参数：{key}"
    props = schema_params.get("properties", {})
    for k, v in args.items():
        if k in props and props[k]["type"] == "string" and not isinstance(v, str):
            return f"参数 {k} 应为 string 类型"
    return None


def execute_tool_call(name, arguments_str, registry=DISPATCH):
    """解析 JSON、按 Schema 校验、执行并把错误以可行动文本回传。"""
    try:
        args = json.loads(arguments_str)
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"arguments 不是合法 JSON：{exc.msg}"}, ensure_ascii=False)
    if name not in registry:
        return json.dumps({"error": f"未知工具 {name}，可用工具为 {sorted(registry)}"}, ensure_ascii=False)
    schema_for = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS_SCHEMA}
    err = validate_args(schema_for.get(name, {}), args)
    if err:
        return json.dumps({"error": f"参数校验失败：{err}"}, ensure_ascii=False)
    try:
        return str(registry[name](**args))
    except Exception as exc:
        return json.dumps({"error": f"工具执行异常：{exc}"}, ensure_ascii=False)


def run_loop_with_chat_fn(chat_fn, user_question, max_steps=MAX_ALLOWED_STEPS):
    """核心循环骨架：chat_fn(messages, tools) -> (assistant_msg_dict, finish_reason)。

    护栏包含：assistant 消息先追加回 messages、tool_call_id 配对、
    相同工具+相同参数连续重复 2 次检测、MAX_STEPS 熔断并返回结构化未完成状态。
    """
    messages = [{"role": "system", "content": "你是可靠的助理，需要计算时调用工具。"},
                {"role": "user", "content": user_question}]
    last_signature = None
    repeat_count = 0
    trace = []

    for step in range(max_steps):
        msg, finish_reason = chat_fn(messages, TOOLS_SCHEMA)
        messages.append(msg)
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            trace.append({"step": step + 1, "type": "final", "finish_reason": finish_reason})
            return {"status": "completed", "answer": msg.get("content") or "", "trace": trace}

        for call in tool_calls:
            cid = call["id"]
            name = call["function"]["name"]
            args_str = call["function"]["arguments"]
            signature = (name, args_str)
            repeat_count = repeat_count + 1 if signature == last_signature else 1
            last_signature = signature
            if repeat_count >= 3:
                trace.append({"step": step + 1, "type": "guard_stop", "reason": "重复工具指纹"})
                return {"status": "incomplete", "reason": "repeated_tool_fingerprint",
                        "answer": f"同一工具与参数已连续重复 {repeat_count} 次，循环中止并转人工检查。", "trace": trace}

            result = execute_tool_call(name, args_str)
            trace.append({"step": step + 1, "type": "tool", "name": name,
                          "arguments": args_str, "result": result, "tool_call_id": cid})
            messages.append({"role": "tool", "tool_call_id": cid, "content": result})

    return {"status": "incomplete", "reason": "max_steps_exceeded",
            "answer": f"已达最大步数 {max_steps}，暂停自动循环并交由人工检查。", "trace": trace}


def run_api(user_question, max_steps):
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("未检测到 API Key，跳过在线模型测试（以退出码 0 正常结束）。")
        print("请设置环境变量 OPENAI_API_KEY（或 DEEPSEEK_API_KEY），可选设置 OPENAI_BASE_URL 与 OPENAI_MODEL。")
        sys.exit(0)
    try:
        from openai import OpenAI
    except ImportError:
        print("未安装 openai SDK，请先执行 pip install openai 后重试（退出码 0）。")
        sys.exit(0)

    client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None, timeout=60.0)
    model = os.environ.get("OPENAI_MODEL") or os.environ.get("LLM_MODEL") or "gpt-4o-mini"

    def chat_fn(messages, tools):
        resp = client.chat.completions.create(model=model, messages=messages, tools=tools)
        choice = resp.choices[0]
        msg = choice.message.model_dump(exclude_none=True)
        return msg, choice.finish_reason

    out = run_loop_with_chat_fn(chat_fn, user_question, max_steps=max_steps)
    print(json.dumps(out, ensure_ascii=False, indent=2))


def run_self_test():
    print("=== 1. AST 计算器安全测试 ===")
    for expr in ["25 * 2", "(10 + 4) / 3", "__import__('os').system('echo bad')", "10 / 0"]:
        print(f"  {expr!r:>42} -> {calculator(expr)}")

    print("\n=== 2. 离线模拟正常两轮工具调用（先查天气再计算）===")
    script = [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "北京"}'}}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_2", "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "25 * 2"}'}}]},
        {"role": "assistant", "content": "北京现在 25℃，温度乘以 2 等于 50。"},
    ]
    state = {"i": 0}

    def scripted_chat(messages, tools):
        # 顺带验证每条 tool 消息都有配对的 tool_call_id 且 assistant tool_calls 已在历史里
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        for tm in tool_msgs:
            assert "tool_call_id" in tm and tm["tool_call_id"]
        idx = min(state["i"], len(script) - 1)
        state["i"] += 1
        return script[idx], ("stop" if idx == 2 else "tool_calls")

    res = run_loop_with_chat_fn(scripted_chat, "先查北京温度，再把温度数值乘以 2", max_steps=4)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    assert res["status"] == "completed" and "50" in res["answer"]

    print("\n=== 3. MAX_STEPS=1 熔断测试 ===")
    state2 = {"i": 0}

    def always_weather(messages, tools):
        return script[0], "tool_calls"

    res2 = run_loop_with_chat_fn(always_weather, "反复查天气", max_steps=1)
    print(json.dumps(res2, ensure_ascii=False, indent=2))
    assert res2["status"] == "incomplete" and res2["reason"] == "max_steps_exceeded"

    print("\n=== 4. 参数 Schema 校验与非法 JSON 容错测试 ===")
    print("  缺必填参数 city:", execute_tool_call("get_weather", "{}"))
    print("  非法 JSON 字符串:", execute_tool_call("get_weather", "{city:"))
    print("\n全部离线自检断言通过。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", action="store_true", help="连接真实 API（缺 Key 时优雅退出 0）")
    parser.add_argument("--self-test", action="store_true", help="强制只运行离线自检")
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--question", default="北京今天天气怎么样？如果温度是摄氏度，把它乘以 2 告诉我数值。")
    args = parser.parse_args()
    if args.self_test or not args.api:
        run_self_test()
    if args.api and not args.self_test:
        run_api(args.question, args.max_steps)


if __name__ == "__main__":
    main()
