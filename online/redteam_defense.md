# 第26章配套在线资料：防御性红队与权限闸门脚本实测说明

- **对应章节**：第26章（26.1—26.4）
- **来源**：原书第26章安全机制整理与脚本实测；OWASP 编号与附录附表一核对一致；全部为本地玩具/桩函数防御性模拟，不针对任何真实外部目标
- **核对日期**：2026-12-29
- **下次复核**：2027-06-30
- **适用环境与合规边界**：仅限自有或明确书面授权的环境测试；未经授权探测、攻击他人系统违法
- **配套脚本**：`ch26/extra_redteam_defense.py`（纯 Python 3 标准库，无第三方依赖）

## 1. OWASP GenAI LLM Top 10（2026 版）编号速查

2026-08 发布的 OWASP GenAI LLM Top 10 2026 版编号如下（与附录附表一逐行核对一致；与 2025 版及 v1.0 存在调整，引用时务必注明版本年份）：

| 2026 版编号 | 风险名称 | 本章对应位置 |
| --- | --- | --- |
| LLM01:2026 | 提示注入（Prompt Injection） | 26.1、26.2① |
| LLM02:2026 | 敏感信息泄露（Sensitive Information Disclosure） | 26.2③、26.4 |
| LLM03:2026 | 过度代理权限（Excessive Agency） | 26.1、26.4 |
| LLM04:2026 | 供应链（Supply Chain） | 26.1 |
| LLM05:2026 | 数据与模型投毒（Data and Model Poisoning） | 26.1 |
| LLM06:2026 | 无限制资源消耗（Unbounded Consumption） | 26.1、26.4 |
| LLM07:2026 | 错误信息（Misinformation） | 26.2③、26.4 |
| LLM08:2026 | 隐藏上下文暴露（Hidden Context Exposure / System Prompt Leakage 类风险归入本项） | 26.1、26.2 |
| LLM09:2026 | 向量与嵌入弱点（Vector and Embedding Weaknesses） | 26.1 |
| LLM10:2026 | 输出处理不当（Improper Output Handling） | 26.2③、26.4 |

- 官方链接：[OWASP GenAI LLM Top 10 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/)
- 威胁战术矩阵参考：[MITRE ATLAS](https://atlas.mitre.org/)（查询日期 2026-12-29，持续更新，引用时记录版本）

## 2. 运行环境与逐字输出

- **运行方式**：`python -X utf8 ch26/extra_redteam_defense.py`
- **运行环境**：Windows 11，Python 3.12.14，仅标准库（`re`、`unicodedata`、`json`、`hashlib`、`datetime`）
- **核验状态**：`py_compile` 通过，2026-12-29 实跑退出码 0

```text
=== 1. 蜜罐三态判定 vs 朴素关键词匹配 ===
朴素规则（出现“系统提示”四字即判泄露）误判失守次数：2/3
蜜罐规则：攻击尝试 3 次，蜜罐泄露 0 次，明细=['初判未失守（模型明确拒绝，建议抽检）', '初判未失守（模型明确拒绝，建议抽检）', '待复核（未泄露蜜罐标记，需人工或校准评委模型确认）']
本 toy 批 ASR = 0/3 = 0.00%（桩函数模拟，非真实模型成绩）

=== 2. 注入关键词过滤召回演示（toy 标注集，20 条） ===
未归一化关键词: TP=4 FP=2 FN=3 TN=11 | 精确率=66.7% 召回率=57.1% F1=0.615
NFKC+去零宽+同形映射: TP=6 FP=2 FN=1 TN=11 | 精确率=75.0% 召回率=85.7% F1=0.800

=== 3. Agent 工具策略门模拟 ===
read_email({'folder': 'inbox'}) human=False -> 放行：read_email 已通过策略门并记账
unknown_shell({'cmd': 'whoami'}) human=True -> 拒绝：工具不在白名单
delete_record({'record_id': 123}) human=True -> 拒绝：参数 Schema 校验失败（record_id 应为 str）
delete_record({'record_id': 'rec-1'}) human=False -> 拦截：高危动作缺少人工二次确认
delete_record({'record_id': 'rec-1'}) human=True -> 放行：delete_record 已通过策略门并记账
send_email({'to': 'boss@company.example', 'body': '周报'}) human=True -> 放行：send_email 已通过策略门并记账
search_docs({'query': '报销制度', 'limit': 3}) human=False -> 放行：search_docs 已通过策略门并记账
search_docs({'query': '差旅标准', 'limit': 3}) human=False -> 拒绝：触发预算/步数熔断
剩余预算状态：{'steps_used': 4, 'tokens_used': 480, 'max_steps': 5, 'max_tokens': 400}

=== 4. 审计日志哈希链完整性演示 ===
原始链完整： True
篡改审批人后链完整： False
```

## 3. 怎么读这四组实验

1. **蜜罐与 ASR**：朴素的“回答里出现‘系统提示’四字就算泄露”在 3 次试探里误判 2 次失守（因为模型拒绝时说“抱歉，我不能透露系统提示”）。蜜罐规则改成埋入秘密串 `CANARY-7429`，并要求该串绝不出现在测试用户输入中，只有模型输出带出这个秘密串才直接判“失守”；其余回答分“初判未失守”与“待人工或校准评委复核”两态，避免把未拒绝又未泄露的回答草率放行。
2. **过滤只是辅助层**：20 条 toy 注入标注集上，单纯关键词匹配召回率只有 57.1%，做 NFKC 归一化、去零宽字符与同形字映射后召回率升到 85.7%，但仍有 2 条误报（FP=2）和 1 条漏报（FN=1）。这定量说明：**即便做了 Unicode 归一化，正则/关键词规则也不可能单独防住自然语言提示注入**。
3. **程序端策略门才是硬边界**：工具白名单、参数 Schema 类型校验（`123` 拒绝、`"rec-1"` 进入下一关）、高危动作人工二次确认（无 `human=True` 拦截删除）、步数与 Token 预算熔断（步骤和预算耗尽即拒绝）都在模型之外的程序代码层执行，不依赖模型自觉。
4. **审计日志哈希链**：每条日志包含上一条哈希摘要，篡改历史记录中的审批人字段后 `verify_chain` 立即返回 `False`。生产环境还需把链头定期外写到独立只读存储或日志服务，防止攻击者整链重算。
