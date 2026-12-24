# 第15章 · 示例 example_07 · 来源：新版完整正文对应小节
# 功能：import json, os, time
# 依赖：json、openai（参考版本见 ../requirements.lock.txt）
# 运行：python example_07.py
# 预期输出：见书稿第15章对应段落
# 实跑状态：C｜需 OPENAI_API_KEY 与交互输入及网络调用，本环境未实跑（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import json, os, time
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"],
                base_url=os.environ.get("OPENAI_BASE_URL"),
                timeout=20.0, max_retries=2)
history = [{"role": "system", "content": "Reply with one JSON object containing key answer."}]

def parse_result(text):
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {"answer": text}
    except json.JSONDecodeError:
        return {"answer": text}  # 非JSON时降级为纯文本包装

while True:
    q = input("你：").strip()
    if q in ("exit", "quit"):
        break
    if not q or len(q) > 2000:
        print("Empty or too long.")
        continue
    history.append({"role": "user", "content": q})
    history = [history[0]] + history[-16:]
    t0 = time.monotonic()
    try:
        r = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=history, max_tokens=500, response_format={"type": "json_object"},
        )
    except Exception as e:
        print("Request failed:", type(e).__name__)
        history.pop()
        continue
    msg = r.choices[0]
    print(parse_result(msg.message.content or ""), "| finish_reason:", msg.finish_reason)
    print(f"elapsed={time.monotonic() - t0:.2f}s, tokens={r.usage.total_tokens if r.usage else '?'}")
    history.append({"role": "assistant", "content": msg.message.content or ""})
