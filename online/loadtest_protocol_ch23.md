# 第 23 章配套：推理服务压测协议、环境口径与实测记录

- 对应章节：第 23 章（23.1 性能指标与压测口径、23.4 灰度放量前基线验证；兼供第 22 章量化与引擎对比使用）
- 来源：《AI：从认知到创造》part5 正文外移资料；配套脚本 `extra_llm_stress.py（ch22 与 ch23 目录各有一份同源脚本）、ch22/extra_vram_budget.py`（位于随书仓库代码目录 `chNN/` 下）
- 核对日期：2026-12-29
- 下次复核：2027-06-30
- 时效说明：压测客户端、SSE 解析开销、Python 协程调度和网络栈行为随客户端机器与版本变化；本次 `--self-test` 仅证明压测客户端指标采集与统计逻辑正确，其 sleep 耗时绝不代表真实 GPU 推理速度。下次复核日 2027-06-30。

## 1. 为什么必须写清压测协议

脱离负载分布和环境谈“引擎 A 比引擎 B 吞吐高 40%”通常没有意义。推理服务的吞吐与延迟由输入长度（Prefill 计算量）、输出长度（Decode 步数与 KV 占用时长）、并发路数（排队与批处理收益）、KV 缓存命中率、限流与排队策略共同决定。正文只保留同口径比较原则，完整执行协议如下。

## 2. 标准压测环境记录模板（每次压测报告必须附带）

| 项目 | 必须记录的内容 | 常见失真原因 |
| --- | --- | --- |
| GPU 与显存 | 型号、数量、单卡标称容量、实际拓扑（NVLink / PCIe 代际与宽度）、是否独占（排除其他容器/进程共享 GPU） | 同型号卡但 PCIe 降速到 x4，TP 通信耗时翻倍 |
| CPU / 内存 / 网络 | 宿主机 CPU 型号与核数、内存容量、网卡带宽（云内跨机或跨 AZ）；客户端与服务端同机还是跨机 | 跨公网压测把公网抖动计进 TTFT；跨 AZ 流量费与延迟被忽略 |
| 软件栈版本 | 操作系统、CUDA、驱动、推理引擎精确版本号或 git commit、量化方案（FP16/FP8/AWQ 等）、启动参数（如 `max_model_len`、`gpu_memory_utilization`、`max_num_batched_tokens`、TP 数） | 引擎默认开启的 prefix caching、chunked prefill 在两次测试间一开一关 |
| 客户端机器 | 独立于被测服务端（或预留充足核数给客户端与压测工具）、压测进程数、连接池上限、文件描述符限制 `ulimit -n` | 客户端 CPU 跑满 100%，客户端本身成为瓶颈，把吞吐封顶在客户端能力上 |
| 预热与稳态 | 预热请求数或预热时长（建议至少 2～5 分钟或 200～500 请求），正式统计窗口时长 | 冷启动权重分页、JIT/CUDA Graph 捕获、首次编译 kernel 混进正式统计 |
| 限流与重试配置 | 网关令牌桶速率/桶容量/每用户并发槽位、排队队列长度上限、单请求超时、重试次数与退避上限 | 不固定重试策略，把“失败立刻秒回”和“排队等成功”混在一起算平均延迟 |

## 3. 负载与并发生成规范

1. 输入输出长度分布：不要只用固定一句话刷分。至少按业务真实分桶抽样，例如短输入（128 token 入 / 64 token 出）、中输入（512 / 256）、长输入（2048 / 512）三档，报告每档占比并固定随机种子；若用合成随机字符构造输入，应注意避免触发模型异常提前输出 EOS 导致实际输出长度与设定严重不符（最好核对服务端返回的 `usage.completion_tokens` 实际均值）。
2. 开环（open-loop）与闭环（closed-loop）并发：
   - 闭环并发（本脚本采用）：固定 N 个并发 worker，每个 worker 完成一个请求再发下一个。到达率随服务变慢自动下降，适合测“固定并发槽位下的稳态表现”，但存在协同遗漏（coordinated omission）风险——服务卡顿时没有新请求进来，超长排队时间被低估。
   - 开环压测（生产流量回放或 Poisson/真实时间戳到达）：按目标 QPS 定时注入请求，服务处理不过来时队列真实堆积，才能测出“流量超过处理能力后多久触发雪崩、队列上限和 429 比例是多少”。上线验收建议两种都做。
3. 客户端连接池与协程：Python 客户端应使用异步客户端（`asyncio` + `httpx.AsyncClient` 或 `aiohttp`）并显式把连接池上限设为目标最大并发数以上（例如最大并发 100 时连接池至少 200，避免请求卡在客户端连接池等待队列里被误算为 TTFT）；禁用代理环境变量干扰内网地址；客户端与负载生成器 CPU 占用建议控制在 60% 以下。
4. 限流条件下的两类统计口径：
   - 口径 A（服务端准入视角）：仅统计被接受进入推理的请求延迟分布，同时单列 `HTTP 429 限流率`、`5xx 错误率`、`超时率`、`实际输出 token 数均值`。适用场景：判断引擎本身处理能力。
   - 口径 B（终端用户视角）：把 429、超时、失败重试、降级到备用模型或模板答案全部计入用户端到端耗时和失败率。适用场景：判断上线 SLO 是否达标。
   - 铁律：报告吞吐时必须写明“429 拒绝的请求是否计入了请求成功数、其耗时是否被剔除”。把 429（几毫秒就返回）算作高吞吐并剔除失败，是最常见的造假日径。

## 4. 指标计算定义（保证团队口径一致）

- TTFT：从客户端发出请求时间戳到收到 SSE 第一个非空内容 chunk 时间戳（若首 chunk 只有 role 字段不算有效内容 token，应取首个含文本的 chunk；全链路对比时则统一固定取首包或首文本，不能两边不一致）。对非流式请求无法单独测 TTFT，只能测端到端。
- TPOT / ITL：`(总端到端时间 − TTFT) ÷ max(输出 token 数 − 1, 1)`。注意逐 chunk 到达间隔可能因网络合包（Nagle、代理缓冲）出现一个 chunk 含多 token 的情况，用总时间摊到 token 数比只看相邻包间隔更稳，且应使用服务端 `usage` 的真实 token 数而非客户端字符数除以 4 估算。
- 分位数 P50 / P95 / P99：每个并发阶梯独立计算（不要把并发 1 和并发 100 的所有请求混在一起求 P99）。样本量建议每个阶梯至少 200～1000 个成功请求；如果算 P99，样本只有 30 个时第 99 百分位基本就是最大单点噪声，不具备统计意义。
- 聚合吞吐 Tokens/s：统计窗口内所有请求真实输出的 token 总数除以墙钟窗口时间（而非单路 decode 速度 × 并发数简单相乘——请求有快有慢时直接相乘会高估）。

## 5. 脚本自测实测记录（验证指标采集与统计逻辑，非 GPU 实测）

- 说明：`ch22/extra_llm_stress.py` 与 `ch23/extra_llm_stress.py` 内容相同，`--self-test` 会在本机临时端口启动一个模拟 SSE 服务（按预设 sleep 模拟首 token 延迟与 token 间隔），再按 `--concurrencies` 发起真实 HTTP 请求检验压测客户端。下面的耗时反映的是模拟服务的 sleep 参数与本机线程调度开销。

## 复跑环境与口径声明

- 复跑机器：Intel(R) Core(TM) Ultra 9 185H（22 逻辑处理器），Windows 11 x64，无 NVIDIA GPU（本机 Python 未安装 torch / transformers / peft / trl / httpx）。
- Python 版本：3.12.14（MSC v.1944 64 bit）；数值计算仅用标准库（部分演示在装有 numpy 的环境同样可跑）。
- 本文所有“本次实测”区块均为上方环境实际执行输出原样摘录（退出码均为 0）；GPU 相关脚本验证 `python -m py_compile` 通过，并在缺依赖时按设计打印提示并以退出码 0 优雅退出。
- 价格、显卡规格、量化格式支持与框架参数属于随时间变化的工程信息：即使标注了核对日期，部署前仍须核对目标显卡实际可用显存（标称 GB 换算 GiB 后更少）与所用框架对应版本文档。

### 运行命令

```bash
python -X utf8 ch22/extra_llm_stress.py --self-test
python -X utf8 ch23/extra_llm_stress.py --self-test
```

### 实测输出 1：`ch22/extra_llm_stress.py --self-test`（退出码 0）

```text
[自测] 已启动本地模拟 SSE 服务 http://127.0.0.1:65041/v1（注意：以下耗时反映模拟服务的固定 sleep 参数与线程调度，非真实 GPU 推理速度）
{"concurrency": 1, "requests": 24, "success": 24, "errors": 0, "wall_s": 6.45, "aggregate_output_tokens_per_s": 119.07, "avg_single_stream_decode_tokens_per_s": 146.47, "ttft": {"mean_ms": 49.01, "p50_ms": 47.75, "p95_ms": 59.9, "p99_ms": 63.08}, "tpot": {"mean_ms": 6.83, "p50_ms": 6.82, "p95_ms": 7.0, "p99_ms": 7.09}, "e2e": {"mean_ms": 267.44, "p50_ms": 265.86, "p95_ms": 276.36, "p99_ms": 283.21}, "sample_errors": []}
{"concurrency": 4, "requests": 24, "success": 24, "errors": 0, "wall_s": 1.629, "aggregate_output_tokens_per_s": 471.5, "avg_single_stream_decode_tokens_per_s": 146.48, "ttft": {"mean_ms": 50.09, "p50_ms": 49.16, "p95_ms": 52.26, "p99_ms": 66.54}, "tpot": {"mean_ms": 6.83, "p50_ms": 6.84, "p95_ms": 6.92, "p99_ms": 6.93}, "e2e": {"mean_ms": 268.37, "p50_ms": 267.5, "p95_ms": 271.55, "p99_ms": 282.75}, "sample_errors": []}
{"concurrency": 8, "requests": 24, "success": 24, "errors": 0, "wall_s": 0.798, "aggregate_output_tokens_per_s": 962.0, "avg_single_stream_decode_tokens_per_s": 150.86, "ttft": {"mean_ms": 48.96, "p50_ms": 48.51, "p95_ms": 52.27, "p99_ms": 54.13}, "tpot": {"mean_ms": 6.63, "p50_ms": 6.63, "p95_ms": 6.68, "p99_ms": 6.71}, "e2e": {"mean_ms": 261.4, "p50_ms": 260.66, "p95_ms": 265.34, "p99_ms": 265.94}, "sample_errors": []}
```

### 实测输出 2：`ch23/extra_llm_stress.py --self-test`（退出码 0）

```text
[自测] 已启动本地模拟 SSE 服务 http://127.0.0.1:53209/v1（注意：以下耗时反映模拟服务的固定 sleep 参数与线程调度，非真实 GPU 推理速度）
{"concurrency": 1, "requests": 24, "success": 24, "errors": 0, "wall_s": 6.502, "aggregate_output_tokens_per_s": 118.11, "avg_single_stream_decode_tokens_per_s": 145.95, "ttft": {"mean_ms": 50.92, "p50_ms": 47.57, "p95_ms": 66.13, "p99_ms": 70.69}, "tpot": {"mean_ms": 6.85, "p50_ms": 6.85, "p95_ms": 7.03, "p99_ms": 7.13}, "e2e": {"mean_ms": 270.09, "p50_ms": 268.12, "p95_ms": 285.39, "p99_ms": 291.87}, "sample_errors": []}
{"concurrency": 4, "requests": 24, "success": 24, "errors": 0, "wall_s": 1.589, "aggregate_output_tokens_per_s": 483.28, "avg_single_stream_decode_tokens_per_s": 149.39, "ttft": {"mean_ms": 48.85, "p50_ms": 47.65, "p95_ms": 51.47, "p99_ms": 58.03}, "tpot": {"mean_ms": 6.69, "p50_ms": 6.69, "p95_ms": 6.79, "p99_ms": 6.8}, "e2e": {"mean_ms": 263.07, "p50_ms": 262.2, "p95_ms": 267.97, "p99_ms": 273.91}, "sample_errors": []}
{"concurrency": 8, "requests": 24, "success": 24, "errors": 0, "wall_s": 0.801, "aggregate_output_tokens_per_s": 958.59, "avg_single_stream_decode_tokens_per_s": 150.43, "ttft": {"mean_ms": 50.11, "p50_ms": 49.35, "p95_ms": 53.38, "p99_ms": 57.84}, "tpot": {"mean_ms": 6.65, "p50_ms": 6.64, "p95_ms": 6.73, "p99_ms": 6.78}, "e2e": {"mean_ms": 263.27, "p50_ms": 263.1, "p95_ms": 267.66, "p99_ms": 270.96}, "sample_errors": []}
```
