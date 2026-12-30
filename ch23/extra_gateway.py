# 实跑状态：C｜2026-12-29 离线环境缺少依赖库或 OPENAI_API_KEY，脚本自我保护跳过核心演示（退出码 0，py_compile 通过；[缺少依赖] No module named 'httpx' / 请先执行：pip install fastapi uv）
"""FastAPI 流式网关完整代码（鉴权、按用户分桶限流、SSE 透传与断流错误通知）。

对应章节：第 23 章（23.2 推理引擎与服务封装、23.3 网关治理）
核对日期：2026-12-29
下次复核：2027-06-30

依赖安装：
    pip install fastapi uvicorn redis httpx
同时需要运行 Redis 服务端（例如 Docker：docker run -d --name redis-dev -p 6379:6379 redis:7）。
缺 Python 依赖时打印安装命令并以退出码 0 结束。

启动步骤：
1. 启动本地推理上游（示例为 vLLM）：
     vllm serve 你的模型标签 --port 8000
2. 设置环境变量后启动网关：
   - Linux / macOS / Git Bash：
       export API_KEY="test-gateway-key" UPSTREAM_API_KEY="local-no-key"
       export UPSTREAM_URL="http://localhost:8000/v1/chat/completions"
       export UPSTREAM_MODEL="你的模型标签" RATE_LIMIT_PER_MIN=600
       python -m uvicorn extra_gateway:app --port 9000
   - Windows PowerShell：
       $env:API_KEY="test-gateway-key"; $env:UPSTREAM_API_KEY="local-no-key"
       $env:UPSTREAM_URL="http://localhost:8000/v1/chat/completions"
       $env:UPSTREAM_MODEL="你的模型标签"; $env:RATE_LIMIT_PER_MIN="600"
       python -m uvicorn extra_gateway:app --port 9000
   注意环境变量只在设置它的那个终端生效，换终端要用默认值回退或重新设置。

客户端请求示例：
    curl -X POST http://localhost:9000/chat -H "Content-Type: application/json" \
      -H "x-api-key: test-gateway-key" -H "x-user-id: alice" -d '{"prompt":"用一句话介绍 RAG"}'
注意：
- 网关只接受 POST，业务内容放在 JSON 请求体 prompt 字段（不是 ?prompt= 查询参数）；
- FastAPI 参数 x_user_id 默认对应连字符请求头 x-user-id（不是下划线 x_user_id），x_api_key 同理对应 x-api-key；
- 压测对比“直连上游”与“经网关”时，限流阈值要放开（如 RATE_LIMIT_PER_MIN=600）且使用多个 x-user-id，
  否则单用户桶触发 429 会把限流拒绝误算成模型吞吐差。
"""

import sys

try:
    import hashlib
    import hmac
    import json
    import os
    import time
    import uuid

    import httpx
    import redis
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel
except ImportError as e:
    print(f"[缺少依赖] {e}")
    print("请先执行：pip install fastapi uvicorn redis httpx，并确认本机 Redis 服务已启动。")
    sys.exit(0)


class ChatReq(BaseModel):
    prompt: str  # 从 JSON 请求体 {"prompt": "..."} 读取


app = FastAPI()
API_KEY = os.environ.get("API_KEY", "")
UPSTREAM_KEY = os.environ.get("UPSTREAM_API_KEY", "local-no-key")
UPSTREAM_URL = os.environ.get("UPSTREAM_URL", "http://localhost:8000/v1/chat/completions")
UPSTREAM_MODEL = os.environ.get("UPSTREAM_MODEL") or "Qwen/Qwen2.5-7B-Instruct"  # 空串也回退默认演示型号
rdb = redis.Redis(host=os.environ.get("REDIS_HOST", "localhost"), port=6379, decode_responses=True)
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MIN", "60"))  # 每用户每分钟最大请求数
WINDOW = 60


@app.post("/chat")
async def chat(req: ChatReq, x_api_key: str = Header(default=""), x_user_id: str = Header(default="demo-user")):
    if not API_KEY or not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="invalid api key or gateway API_KEY not configured")
    # 演示按用户标识哈希分桶；生产环境应从网关验证过的身份 token 解析 user_id，不能盲信客户端自报头
    uid = hmac.new(API_KEY.encode(), x_user_id.encode(), hashlib.sha256).hexdigest()[:16]
    now = time.time()
    key = f"rate:{uid}"
    pipe = rdb.pipeline()
    pipe.zremrangebyscore(key, 0, now - WINDOW)          # 清理窗口外旧记录
    pipe.zadd(key, {f"{now:.6f}-{uuid.uuid4().hex[:8]}": now})  # 加随机后缀防同一微秒覆盖
    pipe.zcard(key)
    pipe.expire(key, WINDOW)
    count = pipe.execute()[2]
    if count > RATE_LIMIT:
        raise HTTPException(status_code=429, detail="rate limit exceeded")

    # 使用 async def + httpx.AsyncClient：在途流式请求不占 FastAPI 默认约 40 个同步 worker 线程
    client = httpx.AsyncClient(timeout=60.0)
    upstream_req = client.build_request(
        "POST", UPSTREAM_URL,
        headers={"Authorization": f"Bearer {UPSTREAM_KEY}"},
        json={"model": UPSTREAM_MODEL, "messages": [{"role": "user", "content": req.prompt}], "stream": True},
    )
    try:
        # 先拿到上游响应状态再返回 StreamingResponse：上游报错时客户端收到真实 HTTP 错误码而不是 200
        resp = await client.send(upstream_req, stream=True)
    except httpx.HTTPError as e:
        await client.aclose()
        raise HTTPException(status_code=502, detail=f"upstream connect failed: {type(e).__name__}")

    if resp.status_code >= 400:
        body = (await resp.aread())[:200]
        await resp.aclose()
        await client.aclose()
        raise HTTPException(status_code=resp.status_code, detail=f"upstream error: {body!r}")

    async def stream_upstream():
        try:
            async for line in resp.aiter_lines():
                if line:
                    yield (line + "\n\n").encode("utf-8")
        except httpx.HTTPError as e:
            # 流中途出错时以 SSE error 事件通知客户端，避免客户端把半截输出当完整答案
            payload = json.dumps({"error": f"stream interrupted: {type(e).__name__}"}, ensure_ascii=False)
            yield f"data: {payload}\n\ndata: [DONE]\n\n".encode("utf-8")
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(stream_upstream(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=9000)
