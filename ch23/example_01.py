# 第23章 · 示例01 · 来源：主稿第3121行
# 功能：import os, time, hmac, json
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第23章对应段落
# 实跑状态：D 历史示例（UPSTREAM_MODEL 默认 Qwen/Qwen2.5-7B-Instruct 为旧模型，正文已标历史；另需 AI_API_KEY、Redis 与上游服务，未实跑；2026-12-22 核查）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
import os, time, hmac, json
import httpx, redis
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse

API_KEY = os.environ.get("AI_API_KEY", "")
UPSTREAM_URL = os.environ.get("UPSTREAM_URL", "http://localhost:8000/v1/chat/completions")
UPSTREAM_KEY = os.environ.get("UPSTREAM_KEY", "")
UPSTREAM_MODEL = os.environ.get("UPSTREAM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MIN", "60"))
if not API_KEY:
    raise RuntimeError("请先设置环境变量 AI_API_KEY")

app = FastAPI()
r = redis.Redis(host="localhost", port=6379, db=0)

def model_stream(messages):
    '''调用本地 vLLM 等 OpenAI 兼容服务，逐段产出 SSE 中的文本增量。'''
    headers = {"Content-Type": "application/json"}
    if UPSTREAM_KEY:
        headers["Authorization"] = f"Bearer {UPSTREAM_KEY}"
    payload = {"model": UPSTREAM_MODEL, "messages": messages, "stream": True}
    with httpx.Client(timeout=120) as client:
        with client.stream("POST", UPSTREAM_URL, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                delta = chunk["choices"][0]["delta"].get("content")
                if delta:
                    yield delta

@app.post("/v1/chat/completions")
async def chat(x_api_key: str = Header(...), body: dict = None):
    # 1) 认证：用常量时间比较，避免时序侧信道；密钥只从环境变量读取
    if not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(401, "Invalid API Key")
    # 2) Redis 滑动窗口限流：阈值由 RATE_LIMIT_PER_MIN 控制
    uid = hmac.new(API_KEY.encode(), x_api_key.encode(), "sha256").hexdigest()[:16]
    now = time.time()
    key = f"rate:{uid}"
    r.zremrangebyscore(key, 0, now - 60)
    if r.zcard(key) >= RATE_LIMIT:
        raise HTTPException(429, "Rate limit exceeded")
    r.zadd(key, {str(now): now})
    r.expire(key, 60)
    # 3) 流式输出：把上游增量以 SSE 转发给客户端
    def gen():
        for tok in model_stream(body["messages"]):
            yield f"data: {json.dumps({'delta': tok}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
