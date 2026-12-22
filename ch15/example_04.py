# 第15章 · 示例04 · 来源：主稿第1953行（书稿为片段，此处补成完整脚本）
# 功能：DeepSeek 兼容端点上的流式输出，边显示边保留完整副本
# 依赖：pip install openai（见 ../requirements.lock.txt）
# 运行：export DEEPSEEK_API_KEY="sk-..." 后 python example_04.py
# 预期输出：逐字打印三句话解释流式输出，结束时打印完整文本与字符数
# 实跑状态：C｜需 DEEPSEEK_API_KEY，本环境未实跑（检查日期 2026-12-21）
# 注意：模型名为 2026-12 快照，调用前核对第6章价格与政策附表
import os

from openai import OpenAI

MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")  # 当期名见第6章附表
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com/v1",
)

full = []
print("AI：", end="", flush=True)
with client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "用三句话解释流式输出"}],
    stream=True,
    max_tokens=300,
) as stream:
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
            full.append(delta)
answer = "".join(full)
print(f"\n[完整副本 {len(answer)} 字，可交给后续步骤存档或加工]")
