# 第15章 · 示例 example_03 · 来源：新版完整正文对应小节
# 功能：import os
# 依赖：openai、os（参考版本见 ../requirements.lock.txt）
# 运行：python example_03.py
# 预期输出：见书稿第15章对应段落
# 实跑状态：C｜需 openai 包、API Key 与网络调用，本环境未实跑（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 最小多轮对话示例
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com/v1",  # 端点示例，以官方文档为准，改成OpenAI地址即可切回
)
history = [{"role": "system", "content": "你是一个简洁的中文助手。"}]
while True:
    user = input("你：")
    if user in ("exit", "quit"):
        break
    history.append({"role": "user", "content": user})
    resp = client.chat.completions.create(
        model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=history, temperature=0.7, max_tokens=500,
    )
    reply = resp.choices[0].message.content  # 取第一条候选回复文本
    print("AI：", reply, "| finish_reason:", resp.choices[0].finish_reason,
          "| usage:", resp.usage.prompt_tokens, resp.usage.completion_tokens)
    history.append({"role": "assistant", "content": reply})
