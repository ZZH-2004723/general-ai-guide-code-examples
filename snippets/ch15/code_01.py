# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 15 章正文片段（小节锚点 ch15-s01）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],  # 只读环境变量，不落盘到代码
    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com"),
    timeout=30.0,      # 超时秒数：防止线程被慢请求无限挂住
    max_retries=2,     # SDK 内置重试次数（与外层重试不要叠加，见 15.4）
)
resp = client.chat.completions.create(
    model=os.environ.get("LLM_MODEL", "deepseek-chat"),
    messages=[
        {"role": "system", "content": "你是严谨的助理，不确定就明说。"},
        {"role": "user", "content": "用一句话解释什么是幂等。"},
    ],
    temperature=0,
)
print(resp.choices[0].message.content)
