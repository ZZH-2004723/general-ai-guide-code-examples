# 第15章 · 示例03 · 来源：主稿第1926行
# 功能：import os
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_03.py
# 预期输出：见书稿第15章对应段落
# 实跑状态：D 历史示例（旧 API ID deepseek-chat，正文已标历史；另需 DEEPSEEK_API_KEY，未实跑；2026-12-22 核查）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com/v1",  # 改成 OpenAI 地址即可切回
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
    reply = resp.choices[0].message.content
    print("AI：", reply)
    history.append({"role": "assistant", "content": reply})
