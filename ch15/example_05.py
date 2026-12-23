# 第15章 · 示例05 · 来源：主稿第0行（书稿为片段，此处补成完整脚本）
# 功能：Responses API 完整多轮服务，保留会话状态并输出最终答复
# 依赖：pip install openai（见 ../requirements.lock.txt）
# 运行：export OPENAI_API_KEY="sk-..." 后 python example_05.py
# 预期输出：打印两次问答的回应，最后打印会话中累计的输入与输出 Token 数
# 实跑状态：C 需外部条件未实跑（2026-12-22 复核：py_compile 通过；需 OPENAI_API_KEY 与 OPENAI_MODEL，未输入密钥、未调用付费 API）
# 注意：模型名为 2026-12 快照，调用前核对第6章价格与政策附表；本例不写死密钥
import os

from openai import OpenAI

MODEL = os.environ["OPENAI_MODEL"]  # 运行前按第6章附表填入当期模型 ID
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

previous_response_id = None
for question in [
    "用一句话说明什么是 Responses API。",
    "接着上一问，再说一个适合使用它的场景。",
]:
    kwargs = {"model": MODEL, "input": question, "max_output_tokens": 200}
    if previous_response_id:
        kwargs["previous_response_id"] = previous_response_id
    response = client.responses.create(**kwargs)
    previous_response_id = response.id
    print(f"用户：{question}")
    print(f"AI：{response.output_text}\n")

total_in = getattr(response.usage, "input_tokens", None)
total_out = getattr(response.usage, "output_tokens", None)
print(f"本轮用量：输入 {total_in} Token，输出 {total_out} Token")
