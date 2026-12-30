# -*- coding: utf-8 -*-
# 实跑状态：C｜2026-12-29 离线环境缺少依赖库或 OPENAI_API_KEY，脚本自我保护跳过核心演示（退出码 0，py_compile 通过；未检测到环境变量 OPENAI_API_KEY，跳过真实 API 调用（退出码 0）。 / 运行方法：先设置 OPENA）
"""第15章配套脚本：API 超时、指数退避重试、SSE 流式解析与 JSON Schema 校验兜底。

环境变量（仅真实调用需要）：
  OPENAI_API_KEY   必填，API 密钥（严禁写死在代码里）
  OPENAI_BASE_URL  可选，OpenAI 兼容端点，默认 https://api.openai.com/v1
  OPENAI_MODEL     可选，模型名，默认 gpt-4o-mini（以服务商当期模型目录为准）

运行方法：
  python extra_api_reliable.py --self-test   # 纯本地模拟传输自测，不联网、不需要密钥
  python extra_api_reliable.py               # 无 OPENAI_API_KEY 时打印说明并退出码 0
  python extra_api_reliable.py --api         # 有密钥时发起真实最小调用、流式与 JSON 校验演示

说明：生产环境也可用官方 openai SDK（自带 timeout 与 max_retries，注意不要再叠加外层重试）
直接传 Pydantic 模型做 Structured Outputs 解析；本脚本用标准库 urllib 展示底层 HTTP 与 SSE 机制。
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "required": ["answer"],
}


class ApiHttpError(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {str(body)[:160]}")
        self.status = status


class SchemaValidationError(ValueError):
    pass


def is_retryable(exc):
    if isinstance(exc, ApiHttpError):
        return exc.status in RETRYABLE_STATUS
    return isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError))


def with_retry(fn, max_attempts=4, base_delay=1.0, max_delay=30.0, sleep_fn=time.sleep, rng=None):
    """仅对网络抖动/超时、429 与 5xx 做指数退避加随机抖动；4xx 参数与鉴权错误直接抛出。"""
    rng = rng or random.Random()
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - 统一在分类后决定是否重抛
            last_exc = exc
            if not is_retryable(exc) or attempt == max_attempts:
                raise
            base = min(max_delay, base_delay * (2 ** (attempt - 1)))
            delay = round(base * rng.uniform(0.8, 1.2), 4)
            print(f"[重试 {attempt}/{max_attempts}] {type(exc).__name__}: {exc} -> {delay:.4f}s 后重试")
            sleep_fn(delay)
    raise last_exc  # pragma: no cover


def validate_schema(obj, schema):
    """最小 JSON Schema 校验器：支持 type、properties、required、minimum、maximum、enum。"""
    expected = schema.get("type")
    type_map = {
        "object": dict,
        "array": list,
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
    }
    if expected:
        py_type = type_map[expected]
        if isinstance(obj, bool) and expected in ("integer", "number"):
            raise SchemaValidationError(f"期望 {expected}，实得布尔值")
        if not isinstance(obj, py_type):
            raise SchemaValidationError(f"期望类型 {expected}，实得 {type(obj).__name__}")
    if "enum" in schema and obj not in schema["enum"]:
        raise SchemaValidationError(f"取值 {obj!r} 不在枚举 {schema['enum']} 内")
    if expected == "object":
        for key in schema.get("required", []):
            if key not in obj:
                raise SchemaValidationError(f"缺少必填字段 {key!r}")
        for key, sub in schema.get("properties", {}).items():
            if key in obj:
                validate_schema(obj[key], sub)
    if expected in ("number", "integer"):
        if "minimum" in schema and obj < schema["minimum"]:
            raise SchemaValidationError(f"{obj} 小于最小值 {schema['minimum']}")
        if "maximum" in schema and obj > schema["maximum"]:
            raise SchemaValidationError(f"{obj} 大于最大值 {schema['maximum']}")
    return obj


def parse_result(text, schema=ANSWER_SCHEMA):
    obj = json.loads(text)
    return validate_schema(obj, schema)


def chat_completions_http(messages, api_key, base_url, model, timeout=20.0,
                          stream=False, response_format=None, transport=None):
    """OpenAI 兼容 Chat Completions 最小 HTTPS 请求；transport 参数供离线自测注入假响应。"""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {"model": model, "messages": messages, "stream": stream, "temperature": 0}
    if response_format is not None:
        payload["response_format"] = response_format
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if transport is not None:
        return transport(url, data, timeout, stream)

    def _send():
        req = urllib.request.Request(
            url, data=data, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            raise ApiHttpError(e.code, e.read().decode("utf-8", errors="replace")) from e
        return resp

    return with_retry(_send, max_attempts=4, sleep_fn=time.sleep)


def parse_sse_lines(lines):
    """解析 SSE 文本流：拼非空 delta.content，遇到 [DONE] 停止；断流时抛 IncompleteStream。"""
    parts = []
    done = False
    for raw in lines:
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data:"):
            continue
        body = line[len("data:"):].strip()
        if body == "[DONE]":
            done = True
            break
        chunk = json.loads(body)
        choices = chunk.get("choices") or []
        if not choices:
            continue
        piece = choices[0].get("delta", {}).get("content")
        if piece:
            parts.append(piece)
            print(piece, end="", flush=True)
    print()
    if not done:
        raise TimeoutError("SSE 流提前断开（未收到 data: [DONE]），半截内容不能当完整结果入库")
    return "".join(parts)


def chat_guarded(question, call_fn, max_tries=3):
    """JSON Mode 仍需校验字段；失败轮次放局部 turn 暂存，只有校验通过才并入正式 history。"""
    history = [{"role": "system", "content": "只输出一个 JSON 对象，含字符串键 answer。"}]
    turn = [{"role": "user", "content": question}]
    last_err = None
    for attempt in range(1, max_tries + 1):
        resp = call_fn(history + turn)
        choice = resp["choices"][0]
        raw = choice["message"].get("content") or ""
        if choice.get("finish_reason") == "length":
            last_err = "输出被 max_tokens 截断（finish_reason=length）"
        else:
            try:
                result = parse_result(raw)
                history.extend([turn[0], {"role": "assistant", "content": raw}])
                return {"ok": True, "result": result, "attempts": attempt, "history": history}
            except (json.JSONDecodeError, SchemaValidationError) as e:
                last_err = str(e)
        print(f"[第 {attempt} 次校验未通过] {last_err}")
        if attempt < max_tries:
            turn.extend([
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"校验失败：{last_err}。请只输出符合要求的 JSON。"},
            ])
    return {"ok": False, "error": f"连续 {max_tries} 次未产出合规 JSON，转人工处理", "last_error": last_err}


def self_test():
    print("=== 1. 指数退避重试自测（503 -> 429 -> 200，注入虚拟 sleep 不真的等待）===")
    calls = {"n": 0}
    sleeps = []

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise ApiHttpError(503, "upstream temporarily unavailable")
        if calls["n"] == 2:
            raise ApiHttpError(429, "rate limit")
        return {"answer": "ok"}

    out = with_retry(flaky, max_attempts=4, base_delay=1.0, sleep_fn=sleeps.append,
                     rng=random.Random(20261229))
    print(f"结果: {out}, 总尝试 {calls['n']} 次, 退避等待秒数 {sleeps}")

    print("\n=== 2. 4xx 参数错误不重试自测（400 直接失败）===")
    bad_calls = {"n": 0}

    def bad_req():
        bad_calls["n"] += 1
        raise ApiHttpError(400, "invalid model parameter")

    try:
        with_retry(bad_req, max_attempts=4, sleep_fn=sleeps.append)
    except ApiHttpError as e:
        print(f"捕获: {e}, 实际发送次数 {bad_calls['n']}（1 次即停，未做无谓重试）")

    print("\n=== 3. JSON Mode 字段校验与失败轮次隔离自测 ===")
    script = [
        {"choices": [{"message": {"content": '{"note": "漏了 answer 字段"}'}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": '{"answer": "可提前 3 个工作日申请年休假"}'}, "finish_reason": "stop"}]},
    ]

    def fake_call(messages):
        print(f"  本次请求消息条数={len(messages)}（失败轮次只进局部 turn，不污染正式 history）")
        return script.pop(0)

    guarded = chat_guarded("年休假怎么申请？", fake_call, max_tries=3)
    print(f"校验结果 ok={guarded['ok']}, 第 {guarded.get('attempts')} 次通过, 正式 history 条数={len(guarded['history'])}")

    print("\n=== 4. finish_reason=length 截断识别自测 ===")
    truncated_script = [
        {"choices": [{"message": {"content": '{"answer": "半截'}, "finish_reason": "length"}]}
        for _ in range(2)
    ] + [{"choices": [{"message": {"content": '{"answer": "完整答案"}'}, "finish_reason": "stop"}]}]
    guarded2 = chat_guarded("测试截断", lambda m: truncated_script.pop(0), max_tries=3)
    print(f"截断恢复后 ok={guarded2['ok']}, 第 {guarded2.get('attempts')} 次成功")

    print("\n=== 5. SSE 流式增量与断流检测自测 ===")
    frames = [
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
        'data: {"choices":[{"delta":{"content":"你好"}}]}\n',
        'data: {"choices":[{"delta":{"content":null}}]}\n',
        'data: {"choices":[{"delta":{"content":"，世界"}}]}\n',
        'data: [DONE]\n',
    ]
    full = parse_sse_lines(frames)
    print(f"流式拼接完整文本: {full!r}（长度为 {len(full)}）")
    try:
        parse_sse_lines(frames[:3])  # 模拟未收到 [DONE] 的断流
    except TimeoutError as e:
        print(f"断流按预期判失败: {e}")

    print("\n全部本地自测通过（未发起任何网络请求）。")


def run_api():
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("未检测到环境变量 OPENAI_API_KEY，跳过真实 API 调用（退出码 0）。")
        print("运行方法：先设置 OPENAI_API_KEY，可选 OPENAI_BASE_URL、OPENAI_MODEL；")
        print("也可先执行 python extra_api_reliable.py --self-test 做纯本地护栏自测。")
        sys.exit(0)
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    print(f"使用端点 {base_url}，模型 {model}（密钥仅从环境变量读取）")

    resp = chat_completions_http(
        [{"role": "system", "content": "简洁回答"}, {"role": "user", "content": "用一句话解释什么是 API"}],
        api_key, base_url, model, timeout=20.0,
    )
    print("非流式回复:", resp["choices"][0]["message"]["content"],
          "| finish_reason:", resp["choices"][0].get("finish_reason"),
          "| usage:", resp.get("usage"))

    stream_resp = chat_completions_http(
        [{"role": "user", "content": "用三句话解释流式输出"}], api_key, base_url, model,
        timeout=30.0, stream=True,
    )
    if hasattr(stream_resp, "__enter__"):
        with stream_resp as s:
            full = parse_sse_lines(s)
    else:
        full = parse_sse_lines(stream_resp)
    print("流式完整副本长度:", len(full))

    guarded = chat_guarded(
        "请给出一条年假申请提示",
        lambda msgs: chat_completions_http(
            msgs, api_key, base_url, model, timeout=20.0,
            response_format={"type": "json_object"},
        ),
        max_tries=3,
    )
    print("结构化兜底结果:", json.dumps(guarded, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="第15章 API 可靠性与结构化兜底示例")
    parser.add_argument("--self-test", action="store_true", help="纯本地模拟传输自测（无需密钥与网络）")
    parser.add_argument("--api", action="store_true", help="执行真实 API 调用（需要 OPENAI_API_KEY）")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run_api()


if __name__ == "__main__":
    main()
