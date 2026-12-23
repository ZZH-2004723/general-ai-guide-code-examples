# 第15章 · 示例02 · 来源：主稿第1901行
# 功能：import os
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_02.py
# 预期输出：见书稿第15章对应段落
# 实跑状态：D 历史示例（旧模型 gpt-4.1-mini，正文已标历史；另需 OPENAI_API_KEY，未实跑；2026-12-22 核查）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
import os
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
resp = client.responses.create(
    model=os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"),  # 当期模型名见第6章附表
    instructions="你是一个简洁的中文助手。",
    input="用一句话解释什么是 API",
)
print(resp.output_text)
