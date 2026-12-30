# 第19章 幂等、重试边界、熔断与断点恢复离线实测记录

- 对应章节：第 19 章（19.2 Webhook 安全入口、19.3 幂等与失败恢复、19.4 上线治理）
- 配套脚本：代码仓库 `ch19/extra_webhook_server.py` 与 `ch19/extra_workflow_engine.py`（GitHub: https://github.com/ZZH-2004723/general-ai-guide-code-examples ）
- 核对日期：2026-12-29
- 下次复核：2027-06-30
- 运行环境：Windows x64，Python 3.12.14（MSC v.1944 64 bit，dsh-primary-runtime），仅用 Python 标准库（SQLite、threading/concurrent.futures、hmac、json），测试数据全部落在临时目录并在结束后自动删除。

## 1. Webhook HMAC 验签、防重放与 30 路并发幂等

命令：`python -X utf8 ch19/extra_webhook_server.py`（退出码 0）

```text
=== 1. Webhook HMAC 签名校验与防重放测试 ===
  合法签名: (True, 'ok')
  篡改报文: (False, 'HMAC 签名不匹配')
  过期重放(10分钟前): (False, '时间戳超出允许窗口（疑似重放）')

=== 2. 并发幂等实测：30 个并发请求带同一 event_id='evt-001' ===
  30 个并发请求中：首次真正执行副作用 = 1 次，幂等去重拦截 = 29 次
  外部副作用实际发生总次数 = 1（预期 1，绝不重复扣费/发信）
离线自检通过。
```

脚本同时验证 `--serve` 的安全启动条件：当未设 `WEBHOOK_SECRET`（或使用默认值）时打印“拒绝启动：请通过环境变量设置强随机 WEBHOOK_SECRET（不能留空或用默认值）”并以退出码 0 退出；当设了强密钥但未设 API Key 时打印未检测到密钥说明并以退出码 0 退出。本机未安装 Flask/openai 包，真实 Flask 监听服务未在此环境启动，但所有签名校验与数据库并发幂等逻辑均已在纯标准库离线测试中实跑通过。

## 2. 工作流可靠性四场景演示

命令：`python -X utf8 ch19/extra_workflow_engine.py`（退出码 0）

```text
=== 场景1：崩溃断点恢复 + 外部发信幂等（副作用绝不重发）===
  第一次运行崩溃：模拟进程在副作用完成后、checkpoint 落盘前被强杀（checkpoint 里 next_node 仍指向 send_external_email）
  第二次断点恢复完成：节点实际执行次数统计 = {'trigger_check': 1, 'retrieve_evidence': 1, 'prepare_notice': 1, 'send_external_email': 2}（前三个节点没有重跑）
  恢复时是否命中幂等缓存未重发邮件：hit_idem_cache=True，message_id=mail-R20261229

=== 场景2：人工接管门禁（超时默认拒绝，不默认放行）===
  审批人点击拒绝: gate=rejected_manual -> 外部副作用执行次数=0
  审批超时未处理(None): gate=rejected_timeout_default_reject -> 外部副作用执行次数=0
  审批人点击同意: gate=approved -> 外部副作用执行次数=1

=== 场景3：重试边界（400不重试 vs 503重试）与死信队列 DLQ ===
  400 参数错误：实际调用 1 次（不重试），已写入 dlq.jsonl
  503 网络抖动：共尝试 3 次后成功，结果={'order_id': 'OK-7788'}
  退避记录：[{'attempt': 1, 'ok': False, 'code': 503, 'retryable': True, 'elapsed_ms': 0.6, 'sleep_s': 0.0513}, {'attempt': 2, 'ok': False, 'code': 503, 'retryable': True, 'elapsed_ms': 0.8, 'sleep_s': 0.1096}, {'attempt': 3, 'ok': True, 'elapsed_ms': 0.6}]

=== 场景4：熔断器（连续失败打开后不再放大下游压力）===
  第 1 次请求：抛 code=503 (下游持续 503)，当前熔断器 state=closed，下游累计被调用 1 次
  第 2 次请求：抛 code=503 (下游持续 503)，当前熔断器 state=closed，下游累计被调用 2 次
  第 3 次请求：抛 code=503 (下游持续 503)，当前熔断器 state=open，下游累计被调用 3 次
  第 4 次请求：抛 code=499 (熔断器处于 OPEN 状态，拒绝调用下游)，当前熔断器 state=open，下游累计被调用 3 次
  第 5 次请求：抛 code=499 (熔断器处于 OPEN 状态，拒绝调用下游)，当前熔断器 state=open，下游累计被调用 3 次

全部工作流可靠性场景演示完毕（临时目录已自动清理）。
```

解读要点：
- 场景 1 精确复现了最难防的“外部动作已发出、流程 checkpoint 未更新”崩溃窗口：恢复后前三个成功节点执行次数仍为 1，而重跑的 `send_external_email` 节点命中幂等回执表（`hit_idem_cache=True`），邮件没有重复发送（`message_id` 相同）。脚本统计里 `send_external_email` 节点函数体被执行了 2 次，但其中一次是被幂等层拦截、未触达外部邮件网关，这正是“节点级重入安全”的含义。
- 场景 3 中 `sleep_s` 的 `0.0513` 秒、`0.1096` 秒来自脚本把课堂演示基准延迟设为 `base_delay=0.05` 秒（真实生产建议 base_delay=1.0 秒），指数增长关系 `0.05` → `0.10`（外加不超过 0.01 秒的随机抖动）清晰可见。
- 场景 4 中第 4、5 次请求抛出的 `code=499` 是脚本自定义的内部熔断拦截状态码（非标准 HTTP 状态码），含义是“尚未触达下游就被熔断器拒绝”，下游被调用总次数始终停在 3 次。
