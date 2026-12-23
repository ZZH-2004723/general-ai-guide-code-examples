# 第15章 · 示例06 · 来源：主稿第0行（书稿为片段，此处补成完整脚本）
# 功能：Anthropic Messages API 最小调用，演示系统提示与用户消息分离
# 依赖：pip install anthropic（见 ../requirements.lock.txt）
# 运行：export ANTHROPIC_API_KEY="sk-..." 与 ANTHROPIC_MODEL="当期模型ID" 后 python example_06.py
# 预期输出：打印模型对一条中文问题的简短回答
# 实跑状态：C 需外部条件未实跑（2026-12-22 复核：py_compile 通过；需 ANTHROPIC_API_KEY 与 ANTHROPIC_MODEL，未输入密钥、未调用付费 API）
# 注意：模型名不写死在代码中，按第6章附表与厂商官网核对后通过环境变量填入
import os

from anthropic import Anthropic

MODEL = os.environ["ANTHROPIC_MODEL"]  # 运行前按第6章附表填入当期模型 ID
client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

message = client.messages.create(
    model=MODEL,
    max_tokens=300,
    system="你是一位耐心的技术解释者，回答不超过三句话。",
    messages=[{"role": "user", "content": "用一句话解释 Messages API 与 Chat Completions 的区别。"}],
)
for block in message.content:
    if getattr(block, "type", None) == "text":
        print(block.text)
