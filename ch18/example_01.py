# 第18章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：import json, os
# 依赖：json、openai（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第18章对应段落
# 实跑状态：C｜需 openai 包、API Key 与网络调用，本环境未实跑（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import json, os
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")  # 换成你的服务支持的模型名

def get_weather(city: str) -> str:
    return "25℃，晴"  # 教学演示用的模拟返回；接入真实项目时替换为天气API请求

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询指定城市的当前天气",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "城市名，如北京"}},
            "required": ["city"],
        },
    },
}]
messages = [{"role": "user", "content": "北京今天天气怎么样？"}]
MAX_STEPS = 4

for step in range(MAX_STEPS):
    resp = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
    msg = resp.choices[0].message
    messages.append(msg)  # 把模型的回复（含可能的 tool_calls）追加回对话历史
    if not msg.tool_calls:  # 模型不再要求调用工具：给出最终回答并结束
        print(msg.content)
        break
    for call in msg.tool_calls:  # 遍历所有并行工具调用（不能只取 [0]）
        if call.function.name == "get_weather":
            args = json.loads(call.function.arguments)  # arguments 是 JSON 字符串，需解析成字典
            result = get_weather(**args)
        else:
            result = f"未知工具：{call.function.name}"
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,  # 必须等于本次工具调用的 id，用于配对
            "content": str(result),
        })
else:
    print(f"已达最大步数 {MAX_STEPS}，暂停自动循环并交由人工检查。")
