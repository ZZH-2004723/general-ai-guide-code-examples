# 第 23 章配套：限流、熔断降级、缓存治理与金丝雀/开关实战指南

- 对应章节：第 23 章（23.3 网关治理、缓存、降级与观测；23.4 灰度发布、版本回退与发布核对）
- 来源：《AI：从认知到创造》part5 正文外移资料；配套脚本 `extra_rate_limit_backoff.py、extra_canary_router.py、extra_gateway.py`（位于随书仓库代码目录 `chNN/` 下）
- 核对日期：2026-12-29
- 下次复核：2027-06-30
- 时效说明：Redis Lua 行为、FastAPI/Starlette 中间件栈与 uvicorn 超时参数随版本演进；模拟脚本输出为固定随机种子（seed=7 等）的确定性结果，可重复复现。下次复核日 2027-06-30。

## 1. 限流、排队、熔断与降级的层次关系

四层机制解决的是四种不同问题，不能相互替代：

- 令牌桶限流（Token Bucket）：控制“请求进入速率”。桶容量决定允许突发多少请求（应对瞬时点击抖动），补充速率决定长期平均放行速度。按 `user_id` / `tenant_id` 维度做第一级公平限流，防止单租户打爆全局；全局再加一个服务容量桶兜底。
- 并发槽位限制（In-flight Semaphore / Bulkhead 舱壁隔离）：限制“同时在 GPU/上游推理上执行的任务数”。令牌桶只管新请求进入频率，如果上一个任务还没做完（长输出请求 TTFT 后还要持续 Decode 几十秒），令牌桶按速率放行仍会让在途并发无限累积，必须配合在途信号量封顶。
- 有界排队与背压（Bounded Queue & Backpressure）：超出的请求进入有长度上限的队列短暂等待（设最大排队超时，如 2～5 秒），队列满立即返回 HTTP 429 并带 `Retry-After` 响应头，把压力明确推回客户端，而不是无界排队直到内存耗尽、全部请求超时报 504。无界队列是雪崩的温床——队列里的请求等到轮到时，用户早就超时关页面了。
- 熔断（Circuit Breaker）与优雅降级（Fallback）：滑动时间窗统计主模型调用失败率（例如 10 秒窗内请求数 ≥ 20 且失败率 > 50%），触发后熔断 N 秒（如 15～30 秒），期间请求不再打到已故障的主模型上，直接走降级链路：主模型超时/不可用 → 切换备用模型（换更小模型或其他可用实例）→ 备用也不可用或业务策略禁止时返回“检索原文 + 模板答案”并明确提示服务繁忙，绝不把空字符串或半截乱码当成功答案返回。

## 2. 重试退避的工程细节（防止“重试风暴”）

1. 只对幂等请求重试：纯查询生成可以退避重试；工具调用中涉及扣款、退款、发邮件、写库等有副作用的动作，必须依赖业务幂等键（Idempotency Key）或干脆不自动重试。
2. 指数退避 + 随机抖动（Full Jitter）：第 `k` 次重试等待时间取 `random(0, min(cap, base * 2**k))`（例如 base=0.2s、cap=3s），避免几百个同时失败的客户端在同一时刻齐刷刷重连把刚恢复的模型再次冲垮。
3. 重试预算上限：不仅限制单请求重试次数（如最多 2 次），还在全局统计“重试流量占总请求比例”，超过阈值（如 20%）就停止重试直接快速失败。
4. 只在流建立前重试：SSE 流一旦向客户端输出了正文 token，中途断流不可自动从头重发（会把开头重复拼到用户已看到的文本后面），只能发送明确错误事件并结束流。

## 3. Redis 分布式限流与网关落地说明

`ch23/extra_gateway.py` 是一个 FastAPI 网关完整示例，包含：

- `x-api-key` 与 `x-user-id` 校验（HTTP 头规范化连字符命名）、按用户 ID 的 Redis 令牌桶限流；
- 请求 Pydantic 校验、先确认上游状态码再向客户端开 SSE 流（避免上游 500 却向客户端先发了 200 流头）；
- `async def` + `httpx.AsyncClient` 异步转发与客户端断连时取消上游任务（`request.is_disconnected()` 检查）；
- 响应头 `X-Accel-Buffering: no` 提示反代不要缓冲 SSE。

运行前准备（`pip install redis` 只安装 Python 客户端库，不等于安装了 Redis 服务端！）：

```bash
# 1. 启动真实 Redis 服务端（任选其一）
docker run -d --name p5-redis -p 6379:6379 redis:7-alpine
# 或在 Linux 本机直接 redis-server --daemonize yes

# 2. 安装网关依赖并启动（上游指向本地 vLLM/Ollama 的 OpenAI 兼容端口）
pip install fastapi uvicorn redis httpx
export UPSTREAM_BASE_URL=http://127.0.0.1:8000/v1
export UPSTREAM_API_KEY=local-dev-key
export REDIS_URL=redis://127.0.0.1:6379/0
export GATEWAY_API_KEYS=demo-key-001,demo-key-002
uvicorn extra_gateway:app --host 0.0.0.0 --port 8080
```

生产注意点：

- 原子性：令牌桶“读剩余 token → 扣减 → 写回”三步必须放进单段 Redis Lua 脚本（`EVAL`）或用 Redis Cell 模块一次原子执行；先 `GET` 再 `DECRBY` 的非原子写法在高并发下会超发令牌。多 key 集群模式下要保证所有相关 key 落在同一个 hash slot（如用 `{tenant_id}` hash tag）。
- Redis 自身故障时的策略（fail-open vs fail-close）：对非核心业务、内部低风险工具可 fail-open（Redis 超时时退回本地进程内内存令牌桶限流并告警），对高风险扣费/外部付费 API 代理应 fail-close 或退化为本地保守限额，避免因限流器故障放开全部流量打爆上游账单。
- Nginx / 网关前置代理：`proxy_buffering off;`（对应代码中的 `X-Accel-Buffering: no`）与 `proxy_read_timeout` 要按最长生成时长配置（长推理建议 ≥ 180s），同时开启 HTTP/1.1 keepalive 到上游。

## 4. 精确缓存与语义缓存边界对照表

| 缓存类型 | key 构成 | 命中条件（缓存命中口径） | 主要收益 | 核心风险与强制护栏 |
| --- | --- | --- | --- | --- |
| 精确响应缓存 | `sha256(规范化后的完整 prompt + model_version + temperature 参数 + tenant_id + 权限范围标识)` | 请求文本、模型版本、采样参数与租户权限完全一致 | 重复 FAQ、测试脚本重跑、表单固定项生成直接返回，延迟从秒级降到毫秒级，且不耗推理 GPU | 忘记拼入 `model_version` 或 prompt 模板版本导致升级后仍返回旧答案；未拼 `tenant_id`/权限导致跨用户串数据 |
| 精确前缀缓存（引擎层） | 引擎内部按 token 序列前缀块哈希（如 PagedAttention block hash / RadixAttention 树） | 从第 0 个 token 起前缀逐 token 完全相同（中间差一个字、一个空格或 system 消息位置不同都不命中） | 省掉重复长 system prompt / 长文档的 Prefill 计算，降低 TTFT 与 KV 重算 | 时间戳、请求 ID 等动态内容放在 system prompt 开头会导致所有请求前缀不命中——把静态指令放前面、动态变量放后面 |
| 语义缓存（应用层） | `embedding(query)` 向量检索 + 元数据过滤（`tenant_id`、权限标签、业务类目）+ 相似度阈值 | 向量余弦相似度高于阈值且元数据过滤通过 | 说法略有差异的相似 FAQ 也能复用（如“怎么开发票”与“发票在哪里申请”） | 语义相近但业务规则不同、时效不同、用户上下文与权限不同会导致给错答案或泄露隐私；只用于稳定 FAQ、强制 TTL 与主动失效、高阈值并留人工兜底 |

补充防坑要点：

- 负缓存（Negative Caching）：对“查无此单据 / 该 SKU 不存在”等结果也设一个很短 TTL（如 5～30 秒）的缓存，或用布隆过滤器拦截不存在的 key，防止恶意或 bug 客户端用随机 ID 高频穿透缓存打到数据库。
- 缓存击穿 / 惊群（Stampede）：热点 key 到期瞬间几百个并发同时回源。用 singleflight（同一 key 只放行一个协程回源，其余协程等待共享其结果）或 XFetch 概率提前刷新算法（在 TTL 到期前，按剩余时间与值大小概率触发异步刷新：`if (now - delta * beta * log(random())) >= expires_at: 异步刷新`）。
- Embedding 模型升级陷阱：语义缓存必须记录产生向量的 embedding 模型版本号并纳入检索过滤条件；升级 embedding 模型后旧向量空间与新向量不再可比，必须失效旧缓存或重建索引，不能直接混查。

## 5. 金丝雀放量、A/B 实验与 Kill Switch 状态管理

- 金丝雀分析的指标卡控：脚本中同时卡 `max_error_rate_pct = 1.0`、`max_p99_ms = 1500`、`max_task_fail_rate_pct = 5.0` 三个阈值（演示口径），比单看 HTTP 200 错误率严格得多——大模型服务最常见的退化不是 HTTP 500，而是 HTTP 200 但答非所问、格式崩坏、任务失败率上升（原书 23.4 强调技术、成本、业务质量三类信号一起看）。
- 分桶一致性：用 `hash(user_id + experiment_salt) % 10000` 做稳定分桶，保证同一用户在灰度期内始终落在同一个桶，不要每请求随机一次（否则同一用户一会儿新 prompt 一会儿旧 prompt，上下文体验割裂，且指标对比被污染）。注意调整放量比例（1%→5%）时新划入桶的用户切换版本是可接受的，但已在桶内的老用户不应来回跳。
- Kill Switch（功能停用开关）：与“回退模型版本”不同，kill switch 只关某个高风险能力（如自动执行退款工具、自动发送邮件工具），模型照常回答、查询与草稿能力保留。开关读取路径要极致可靠：配置中心 / Redis pub-sub 推送 + 进程内本地缓存 + 本地磁盘兜底快照（配置中心短暂故障时仍能按最后已知状态工作，且支持“紧急强制关闭文件”本地一键生效）。
- 回滚后的数据一致性核对：模型版本切回旧版不等于一切归零——灰度期间新 prompt 已写入的用户偏好、新版本生成的缓存条目、向量库新增索引，都可能让旧版本读出问题。回滚后必须清理或隔离带新版本标签的缓存，确认数据库 schema / 向量索引维度与旧代码兼容。

## 6. 脚本实测输出（固定种子可复现）
## 复跑环境与口径声明

- 复跑机器：Intel(R) Core(TM) Ultra 9 185H（22 逻辑处理器），Windows 11 x64，无 NVIDIA GPU（本机 Python 未安装 torch / transformers / peft / trl / httpx）。
- Python 版本：3.12.14（MSC v.1944 64 bit）；数值计算仅用标准库（部分演示在装有 numpy 的环境同样可跑）。
- 本文所有“本次实测”区块均为上方环境实际执行输出原样摘录（退出码均为 0）；GPU 相关脚本验证 `python -m py_compile` 通过，并在缺依赖时按设计打印提示并以退出码 0 优雅退出。
- 价格、显卡规格、量化格式支持与框架参数属于随时间变化的工程信息：即使标注了核对日期，部署前仍须核对目标显卡实际可用显存（标称 GB 换算 GiB 后更少）与所用框架对应版本文档。

### 6.1 限流 + 熔断 + 降级模拟：`ch23/extra_rate_limit_backoff.py`

运行命令：

```bash
python -X utf8 ch23/extra_rate_limit_backoff.py
```

参数口径：模拟 120 秒、泊松到达率 5 req/s（共 600 请求）、单用户令牌桶速率 2 个/秒桶容量 8、最大在途槽位 4、队列上限 6；第 20～55 秒注入下游主模型故障窗口；开启指数退避重试、熔断器与备用模型/检索模板降级。退出码为 0，实测输出如下（2026-12-29）：

```text
{
  "params": {
    "duration_s": 120.0,
    "token_bucket_rate_per_s": 2.0,
    "bucket_capacity": 8,
    "max_in_flight_slots": 4,
    "queue_limit": 6,
    "arrival_rate_per_s": 5.0,
    "downstream_failure_window_s": [
      20.0,
      55.0
    ],
    "seed": 7
  },
  "stats": {
    "arrived_total": 600,
    "primary_success": 158,
    "transient_retries_with_backoff": 17,
    "queue_waited_count": 10,
    "queue_total_wait_s": 3.0,
    "primary_failed": 31,
    "fallback_backup_success": 68,
    "rate_limited_429": 353,
    "fallback_template_answer": 21,
    "circuit_tripped_count": 2,
    "circuit_open_rejected_to_fallback": 58,
    "requests_admitted_to_slots": 189,
    "queue_max_observed": 2
  },
  "sample_events": [
    "t=  2.40s 单用户令牌桶耗尽 -> HTTP 429 限流",
    "t=  2.80s 单用户令牌桶耗尽 -> HTTP 429 限流",
    "t=  3.20s 单用户令牌桶耗尽 -> HTTP 429 限流",
    "t=  3.40s 单用户令牌桶耗尽 -> HTTP 429 限流",
    "t=  3.80s 单用户令牌桶耗尽 -> HTTP 429 限流",
    "t=  4.20s 单用户令牌桶耗尽 -> HTTP 429 限流",
    "t= 20.00s 主模型不可用 -> 切换备用模型生成成功（已标记备用模型回答）",
    "t= 22.00s 主模型与备用模型均繁忙 -> 返回检索原文与模板兜底（明确提示服务繁忙）",
    "t= 22.60s 主模型与备用模型均繁忙 -> 返回检索原文与模板兜底（明确提示服务繁忙）",
    "t= 23.00s 主模型与备用模型均繁忙 -> 返回检索原文与模板兜底（明确提示服务繁忙）",
    "t= 23.60s 主模型与备用模型均繁忙 -> 返回检索原文与模板兜底（明确提示服务繁忙）",
    "t= 24.00s 主模型与备用模型均繁忙 -> 返回检索原文与模板兜底（明确提示服务繁忙）",
    "t= 24.60s 窗口失败率超阈值 -> 熔断器跳闸 15s，请求转入降级",
    "t= 24.60s 主模型与备用模型均繁忙 -> 返回检索原文与模板兜底（明确提示服务繁忙）",
    "t= 25.00s 主模型与备用模型均繁忙 -> 返回检索原文与模板兜底（明确提示服务繁忙）",
    "t= 25.60s 主模型与备用模型均繁忙 -> 返回检索原文与模板兜底（明确提示服务繁忙）"
  ]
}
```

### 6.2 灰度分桶、自动回滚、A/B 与 Kill Switch：`ch23/extra_canary_router.py`

运行命令：

```bash
python -X utf8 ch23/extra_canary_router.py
```

模拟说明：设定第 5% 流量金丝雀阶段注入劣化（使错误率与任务失败率突破阈值），验证发布控制器是否在该梯度停止放量并在模拟时钟 60 秒 SLA 内切回旧版本；随后 20% 与 100% 阶段被正确跳过。另含 10 万用户 A/B 稳定分桶转化对比与“自动执行退款工具”误调用超阈后的 kill switch 演示。退出码 0，实测输出如下（2026-12-29）：

```text
{
  "user_hash_consistency_check": true,
  "canary_rollout_simulation": {
    "thresholds": {
      "max_error_rate_pct": 1.0,
      "max_p99_ms": 1500.0,
      "max_task_fail_rate_pct": 5.0
    },
    "stages": [
      {
        "stage": "内部自测",
        "traffic_pct": 0.0,
        "sample_n": 600,
        "error_rate_pct": 0.17,
        "task_fail_rate_pct": 2.33,
        "p50_ms": 820.4,
        "p99_ms": 1155.9,
        "threshold_breached": false,
        "action": "指标达标，观察期结束后进入下一梯度"
      },
      {
        "stage": "金丝雀 1%",
        "traffic_pct": 1.0,
        "sample_n": 2025,
        "error_rate_pct": 0.59,
        "task_fail_rate_pct": 2.52,
        "p50_ms": 821.8,
        "p99_ms": 1142.0,
        "threshold_breached": false,
        "action": "指标达标，观察期结束后进入下一梯度"
      },
      {
        "stage": "金丝雀 5%",
        "traffic_pct": 5.0,
        "sample_n": 9973,
        "error_rate_pct": 5.83,
        "task_fail_rate_pct": 13.8,
        "p50_ms": 1848.3,
        "p99_ms": 2822.3,
        "threshold_breached": true,
        "action": "停止放量并一键切回旧版本",
        "rollback_time_s_simulated": 2.35,
        "meets_60s_rollback_sla": true,
        "effective_canary_pct_after_rollback": 0.0
      },
      {
        "stage": "金丝雀 20%",
        "skipped": true,
        "reason": "前序梯度已回滚，不继续放量"
      },
      {
        "stage": "全量 100%",
        "skipped": true,
        "reason": "前序梯度已回滚，不继续放量"
      }
    ]
  },
  "ab_and_kill_switch": {
    "ab_test": {
      "purpose": "对比效果而非控发布风险，固定分桶不随单批指标自动跳变",
      "group_A_size": 99965,
      "group_A_conversion_pct": 32.14,
      "group_B_size": 100035,
      "group_B_conversion_pct": 35.9
    },
    "kill_switch": {
      "feature": "自动执行退款工具",
      "trigger": "抽检发现该工具误调用率升至 1.8%（超过 0.5% 安全阈值）",
      "kill_switch_action": "立即把 feature_flag.auto_refund 置 false，只保留查询与草稿能力",
      "propagation_s_simulated": 0.42,
      "model_version_changed": false
    }
  }
}
```

### 6.3 网关脚本缺依赖优雅退出实测：`ch23/extra_gateway.py`

本机未安装 fastapi / httpx 与 Redis，运行 `python -X utf8 ch23/extra_gateway.py --help`（同样覆盖脚本依赖自检路径），退出码为 **0**，输出如下（符合任务书缺依赖优雅退出规范）：

```text
[缺少依赖] No module named 'httpx'
请先执行：pip install fastapi uvicorn redis httpx，并确认本机 Redis 服务已启动。
```
