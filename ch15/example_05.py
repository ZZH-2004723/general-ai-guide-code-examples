# 第15章 · 示例 example_05 · 来源：新版完整正文对应小节
# 功能：import os
# 依赖：openai、os（参考版本见 ../requirements.lock.txt）
# 运行：python example_05.py
# 预期输出：见书稿第15章对应段落
# 实跑状态：C｜仓库保留的 previous_response_id 两轮完整示例（对应 15.2 说明）；需 OPENAI_API_KEY 与网络调用，本环境未实跑（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import os

from openai import OpenAI

MODEL = os.environ["OPENAI_MODEL"]  # 运行前按第6章模型说明填入当期模型 ID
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
