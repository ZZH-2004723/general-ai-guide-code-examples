# 第15章 · 示例 example_02 · 来源：新版完整正文对应小节
# 功能：import os
# 依赖：openai、os（参考版本见 ../requirements.lock.txt）
# 运行：python example_02.py
# 预期输出：见书稿第15章对应段落
# 实跑状态：C｜需 openai 包、OPENAI_API_KEY 与网络调用，本环境未实跑（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import os
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
resp = client.responses.create(
    model=os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"),  # 示例模型名，见官方文档
    instructions="你是一个简洁的中文助手。",
    input="用一句话解释什么是 API",
    max_output_tokens=200,
)
print(resp.output_text)


# ---- 使用消息数组的 Responses 调用（沿用上面 client 对象）----
resp = client.responses.create(
    model=os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"),
    input=[
        {"role": "system", "content": "回答不超过两句话。"},
        {"role": "user", "content": "什么是 API？"},
    ],
    max_output_tokens=200,
)
