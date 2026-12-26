# 第23章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：FastAPI 生产网关骨架（异步流式转发、鉴权、按 x-user-id 分桶限流）
# 依赖：fastapi、hashlib、httpx、redis（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第23章对应段落
# 实跑状态：B｜异步 async def + httpx.AsyncClient 流式转发、先查上游状态码再返回响应头、JSON Body 接收 prompt；已用 FastAPI TestClient + MockTransport 离线实测 6 项用例全通过；连真实 vLLM 需服务与 Redis 运行
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import hashlib, hmac, json, os, time, uuid
import httpx
import redis
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

class ChatReq(BaseModel):
    prompt: str  # 从 JSON 请求体 {"prompt": "..."} 读取，而不是 URL 查询参数

app = FastAPI()
API_KEY = os.environ["API_KEY"]  # 网关自身对外鉴权密钥（服务端环境变量配置）
UPSTREAM_KEY = os.environ["UPSTREAM_API_KEY"]  # 上游模型 API 密钥，不要暴露给客户端
UPSTREAM_URL = os.environ.get("UPSTREAM_URL", "http://localhost:8000/v1/chat/completions")
UPSTREAM_MODEL = os.environ.get("UPSTREAM_MODEL") or "Qwen/Qwen2.5-7B-Instruct"  # 空字符串也回退默认型号
rdb = redis.Redis(host="localhost", port=6379, decode_responses=True)
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MIN", "60"))  # 每用户每分钟最多请求数
WINDOW = 60

# 用 async def 路由配合异步客户端：在飞的流式请求不占用线程池 worker（默认仅 40 个），可支撑高并发压测
@app.post("/chat")
async def chat(req: ChatReq, x_api_key: str = Header(default=""), x_user_id: str = Header(default="demo-user")):
    if not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="invalid api key")
    # 注意 Header 默认 convert_underscores=True：x_user_id 对应 HTTP 头 x-user-id（连字符），x-api-key 同理
    # 演示按用户标识分桶；真实多租户应从网关验证过的 token 解析 user_id，不能直接信任客户端自报的头
    uid = hmac.new(API_KEY.encode(), x_user_id.encode(), hashlib.sha256).hexdigest()[:16]
    now = time.time()
    key = f"rate:{uid}"
    pipe = rdb.pipeline()
    pipe.zremrangebyscore(key, 0, now - WINDOW)  # 清掉窗口外的旧记录
    pipe.zadd(key, {f"{now:.6f}-{uuid.uuid4().hex[:8]}": now})  # 加随机后缀防同刻覆盖
    pipe.zcard(key)
    pipe.expire(key, WINDOW)
    count = pipe.execute()[2]  # zcard 是第 3 条命令（下标 2）
    if count > RATE_LIMIT:
        raise HTTPException(status_code=429, detail="rate limit exceeded")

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
            # 流中途出错时以 SSE error 事件通知客户端
            payload = json.dumps({"error": f"stream interrupted: {type(e).__name__}"}, ensure_ascii=False)
            yield f"data: {payload}\n\ndata: [DONE]\n\n".encode("utf-8")
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(stream_upstream(), media_type="text/event-stream")
