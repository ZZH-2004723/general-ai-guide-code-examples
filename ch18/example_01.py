# 第18章 · 示例01 · 来源：主稿第2355行
# 功能：import os, json
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第18章对应段落
# 实跑状态：C｜需 API Key，本环境未实跑；含旧模型名（D 类历史标注，不保证当期可用）（检查日期 2026-12-21）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
import os, json
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询指定城市的天气",   # 说明写得好，调用才准
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "城市名"}},
            "required": ["city"],
        },
    },
}]
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
    tools=tools,
)
call = resp.choices[0].message.tool_calls[0]
args = json.loads(call.function.arguments)      # → {"city": "北京"}
print("模型想调用：", call.function.name, args)
# 下一步：你的代码真正执行 get_weather，再把结果作为 tool 消息发回去
