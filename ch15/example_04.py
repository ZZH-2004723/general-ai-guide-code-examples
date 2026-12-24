# 第15章 · 示例 example_04 · 来源：新版完整正文对应小节
# 功能：import os
# 依赖：openai、os（参考版本见 ../requirements.lock.txt）
# 运行：python example_04.py
# 预期输出：见书稿第15章对应段落
# 实跑状态：C｜需 openai 包、API Key 与网络调用，本环境未实跑（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import os
from openai import OpenAI

client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                base_url="https://api.deepseek.com/v1")
parts = []
with client.chat.completions.create(
    model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
    messages=[{"role": "user", "content": "用三句话解释流式输出"}],
    stream=True,
) as stream:
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            parts.append(delta)
            print(delta, end="", flush=True)
full_reply = "".join(parts)
