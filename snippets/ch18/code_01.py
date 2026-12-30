# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 18 章正文片段（小节锚点 ch18-s02）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
import json, os
from openai import OpenAI
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))  # 密钥只读环境变量
MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
def search_profile(query: str) -> str:  # 真实项目替换为第17章检索函数
    return f"关于「{query}」：项目A截止日期为 2026-12-20（projects.md#1）"
DISPATCH = {"search_profile": search_profile}
tools = [{"type": "function", "function": {
    "name": "search_profile", "description": "检索个人资料库，返回相关段落与块号",
    "parameters": {"type": "object",
                   "properties": {"query": {"type": "string", "description": "检索词"}},
                   "required": ["query"]}}}]
messages = [{"role": "user", "content": "项目A截止日期是哪天？"}]
for _ in range(4):  # MAX_STEPS = 4 预算熔断
    msg = client.chat.completions.create(model=MODEL, messages=messages, tools=tools).choices[0].message
    messages.append(msg)
    if not msg.tool_calls:
        print(msg.content); break
    for call in msg.tool_calls:
        try:
            result = DISPATCH[call.function.name](**json.loads(call.function.arguments))
        except (KeyError, json.JSONDecodeError, TypeError) as e:
            result = f"调用失败（请修正工具名或参数）：{e}"
        messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
else: print("已达最大步数上限，暂停自动循环并转人工检查。")
