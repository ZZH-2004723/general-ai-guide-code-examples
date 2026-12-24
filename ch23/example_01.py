# 第23章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：import hashlib, hmac, os, time, uuid
# 依赖：fastapi、hashlib、httpx、redis（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第23章对应段落
# 实跑状态：C｜涉及 HTTP 客户端/服务调用，本环境未实跑运行时（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import hashlib, hmac, os, time, uuid
import httpx
import redis
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse

app = FastAPI()
API_KEY = os.environ["API_KEY"]  # 网关自身对外鉴权密钥（服务端环境变量配置）
UPSTREAM_KEY = os.environ["UPSTREAM_API_KEY"]  # 上游模型 API 密钥，不要暴露给客户端
UPSTREAM_URL = os.environ.get("UPSTREAM_URL", "http://localhost:8000/v1/chat/completions")
UPSTREAM_MODEL = os.environ.get("UPSTREAM_MODEL", "Qwen/Qwen2.5-7B-Instruct")  # 示例型号，可换
rdb = redis.Redis(host="localhost", port=6379, decode_responses=True)
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MIN", "60"))  # 每用户每分钟最多请求数
WINDOW = 60

# 普通 def 路由由 FastAPI 放进线程池执行，内部的同步 redis / httpx 调用不会卡死异步事件循环；
# 若需大规模高并发可改用 redis.asyncio 与 httpx.AsyncClient（此时路由写 async def）
@app.post("/chat")
def chat(prompt: str, x_api_key: str = Header(default=""), x_user_id: str = Header(default="demo-user")):
    if not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="invalid api key")
    # 演示：基于用户标识分桶。真实多租户系统应从网关验证过的 token 中解析 user_id，
    # 不能直接信任客户端自报的 x-user-id 头，否则别人改个头就能挤爆别人的限流额度。
    uid = hmac.new(API_KEY.encode(), x_user_id.encode(), hashlib.sha256).hexdigest()[:16]
    now = time.time()
    key = f"rate:{uid}"
    pipe = rdb.pipeline()
    pipe.zremrangebyscore(key, 0, now - WINDOW)  # 清掉窗口外的旧记录
    # member 加唯一后缀防止同一微秒内两次请求 member 相同互相覆盖计数
    pipe.zadd(key, {f"{now:.6f}-{uuid.uuid4().hex[:8]}": now})
    pipe.zcard(key)
    pipe.expire(key, WINDOW)
    # pipeline 依次返回 4 条命令结果，zcard 是第 3 条（下标 2），不是 expire 所在的下标 3
    count = pipe.execute()[2]
    if count > RATE_LIMIT:
        raise HTTPException(status_code=429, detail="rate limit exceeded")

    def stream_upstream():
        # 流式转发上游 token 块（SSE 格式说明见第15.2节）
        with httpx.Client(timeout=60.0) as client:
            with client.stream(
                "POST", UPSTREAM_URL,
                headers={"Authorization": f"Bearer {UPSTREAM_KEY}"},
                json={"model": UPSTREAM_MODEL, "messages": [{"role": "user", "content": prompt}], "stream": True},
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line:
                        yield (line + "\n\n").encode("utf-8")

    return StreamingResponse(stream_upstream(), media_type="text/event-stream")
