# 第15章 · 示例02 · 来源：主稿第1901行
# 功能：import os
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_02.py
# 预期输出：见书稿第15章对应段落
# 实跑状态：C｜需 OPENAI_API_KEY，本环境未实跑；含旧模型名（D 类历史标注，不保证当期可用）（检查日期 2026-12-21）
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
