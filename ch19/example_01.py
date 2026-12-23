# 第19章 · 示例01 · 来源：主稿第2499行
# 功能：from flask import Flask, request, jsonify
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第19章对应段落
# 实跑状态：D 历史示例（旧模型 gpt-4o-mini，正文已标历史；另需 OPENAI_API_KEY 与 8000 端口，未实跑；2026-12-22 核查）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
from flask import Flask, request, jsonify
from openai import OpenAI
import os

app = Flask(__name__)
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

@app.post("/hook")
def hook():
    body = request.get_json() or {}          # 对应 n8n 里的 {{$json.body}}
    reply = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user",
                   "content": "把这条客户反馈分类并摘要：" + str(body)}],
    ).choices[0].message.content
    return jsonify({"summary": reply})

app.run(port=8000)
