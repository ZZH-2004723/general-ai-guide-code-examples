核对日期：2026-12-29　｜　下次复核：2027-06-30
运行环境：Windows 11 x64；Python（dsh-primary-runtime，标准库，无第三方依赖）；离线本地运行。
GitHub: https://github.com/ZZH-2004723/general-ai-guide-code-examples

对应第15章 15.4 节（API 超时、重试、限流、结构化校验与会话护栏），完整脚本：ch15/extra_api_reliable.py。

## 1. 本地离线自测（--self-test，退出码 0）

``text
=== 1. 指数退避重试自测（503 -> 429 -> 200，注入虚拟 sleep 不真的等待）===
[重试 1/4] ApiHttpError: HTTP 503: upstream temporarily unavailable -> 1.0722s 后重试
[重试 2/4] ApiHttpError: HTTP 429: rate limit -> 2.2404s 后重试
结果: {'answer': 'ok'}, 总尝试 3 次, 退避等待秒数 [1.0722, 2.2404]

=== 2. 4xx 参数错误不重试自测（400 直接失败）===
捕获: HTTP 400: invalid model parameter, 实际发送次数 1（1 次即停，未做无谓重试）

=== 3. JSON Mode 字段校验与失败轮次隔离自测 ===
本次请求消息条数=2（失败轮次只进局部 turn，不污染正式 history）
[第 1 次校验未通过] 缺少必填字段 'answer'
本次请求消息条数=4（失败轮次只进局部 turn，不污染正式 history）
校验结果 ok=True, 第 2 次通过, 正式 history 条数=3

=== 4. finish_reason=length 截断识别自测 ===
[第 1 次校验未通过] 输出被 max_tokens 截断（finish_reason=length）
[第 2 次校验未通过] 输出被 max_tokens 截断（finish_reason=length）
截断恢复后 ok=True, 第 3 次成功

=== 5. SSE 流式增量与断流检测自测 ===
你好，世界
流式拼接完整文本: '你好，世界'（长度为 5）
你好
断流按预期判失败: SSE 流提前断开（未收到 data: [DONE]），半截内容不能当完整结果入库

全部本地自测通过（未发起任何网络请求）。
``

## 2. 未配置 API Key 时的优雅退出（不带参数直接运行，退出码 0）

``text
未检测到环境变量 OPENAI_API_KEY，跳过真实 API 调用（退出码 0）。
运行方法：先设置 OPENAI_API_KEY，可选 OPENAI_BASE_URL、OPENAI_MODEL；
也可先执行 python extra_api_reliable.py --self-test 做纯本地护栏自测。
``n
