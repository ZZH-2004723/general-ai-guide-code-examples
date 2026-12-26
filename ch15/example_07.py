# 第15章 · 示例 example_07 · 来源：新版完整正文对应小节
# 功能：带 JSON Mode 字段校验、有限重试与历史管理的护栏对话循环
# 依赖：json、openai（参考版本见 ../requirements.lock.txt）
# 运行：python example_07.py
# 预期输出：见书稿第15章对应段落
# 实跑状态：B｜py_compile 通过，JSON 字段校验、有限重试、网络异常不重试与多轮历史去重逻辑已用 Mock 客户端离线实测通过；真实 API 调用需 OPENAI_API_KEY
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import json, os, sys, time
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"],
                base_url=os.environ.get("OPENAI_BASE_URL"),
                timeout=20.0, max_retries=2)
history = [{"role": "system", "content": "Reply with one JSON object containing key answer (string)."}]

class OutputInvalid(ValueError):
    """JSON Mode 只保证 JSON 语法合法，不保证含 answer 键或类型正确，因此须自行校验字段。"""

def parse_result(text):
    obj = json.loads(text)  # 语法错误抛 JSONDecodeError（ValueError 子类）
    if not isinstance(obj, dict) or "answer" not in obj or not isinstance(obj["answer"], str):
        raise OutputInvalid(f"缺少字符串类型的 answer 字段: {obj!r}")
    return obj

def chat_guarded(q, max_tries=3):
    """本轮消息放 turn 局部暂存：只有校验通过才写入 history；格式错有限重试，超限转人工。"""
    turn = [{"role": "user", "content": q}]
    for attempt in range(1, max_tries + 1):
        t0 = time.monotonic()
        raw = ""
        try:
            r = client.chat.completions.create(
                model=os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"),
                messages=history + turn, max_tokens=500, response_format={"type": "json_object"},
            )
            msg = r.choices[0]
            raw = msg.message.content or ""
            result = parse_result(raw)
        except (json.JSONDecodeError, OutputInvalid) as e:
            print(f"[第{attempt}次校验失败：{e}]", file=sys.stderr)
            if attempt < max_tries:
                turn.append({"role": "assistant", "content": raw})
                turn.append({"role": "user", "content": "请仅输出一个含字符串键 answer 的 JSON 对象。"})
            continue
        except Exception as e:
            print("Request failed（网络/服务异常）：", type(e).__name__)
            return None
        history.extend([turn[0], {"role": "assistant", "content": raw}])
        history[:] = ([history[0]] + history[1:])[-17:]  # 只保留 system 与最近 16 条正式问答（失败轮次不留痕）
        print(result, "| finish_reason:", msg.finish_reason)
        print(f"elapsed={time.monotonic() - t0:.2f}s, tokens={r.usage.total_tokens if r.usage else '?'}")
        return result
    print("[转人工处理：连续多次未产出合规 JSON，停止自动重试，不包装成正常答案返回]")
    return None

while True:
    q = input("你：").strip()
    if q in ("exit", "quit"):
        break
    if not q or len(q) > 2000:
        print("Empty or too long.")
        continue
    chat_guarded(q)
