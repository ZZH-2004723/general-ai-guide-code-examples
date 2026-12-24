# CHANGELOG

## 2026-12-24：以用户 Word 定稿为准的全仓同步

- 以用户 2026-12-24 05:03 保存的 `AI：从认知到创造_图书版.docx` 为唯一真源反向同步全部格式与本仓库；书稿 DOCX 一字未改（同步前后 SHA256 一致）。本次共 68 个归档文件（其中 33 个 Python 脚本），另有贯穿案例 `case_study/`；删除的 5 个旧模板为第5章 prompt_01、第17章 config_01/prompt_01、第20章 example_01/script_01，新增第16章 script_01.sh 与 script_02.sh。
- 按修订后正文为有代码与模板示例的章建立对应 `chXX/` 目录（无代码的章不留空目录），共导出 33 个 Python 脚本及配套模板/命令/配置文件；让 `ch15`、`ch16` 与正文明确引用的 `example_02`～`example_07` 文件名一一对应，其余章 Python 文件从 `example_01.py` 连续编号。
- 同步书内核心代码修正：Function Calling 完整工具循环（`tool_calls` 遍历、`tool_call_id` 配对、最大步数熔断）、Flask Webhook 密钥鉴权与超时限制、Responses API `max_output_tokens` 区分、微调真实输入三元组与 `apply_chat_template`、FastAPI 按用户分桶限流、多标签 Cohen's kappa、MoE 共享层激活估算等。
- 重新标注真实核验状态：A 已实跑 12 个、B 语法/上下文核对 34 个、C 需外部条件未实跑 22 个；`case_study/run_case.py` 离线核验：A 已实跑离线模式（2026-12-24 Python 3.12.14）。
- 更新 `代码索引.md`、`运行状态汇总.md` 与 `README.md`。

## 2026-12-23：全书结构重排后的全仓同步

- 按修订后正文为有代码与模板示例的章建立对应 `chXX/` 目录（无代码的章不留空目录），共导出 34 个 Python 脚本及配套模板/命令/配置文件；让 `ch15`、`ch16` 与正文明确引用的 `example_02`～`example_07` 文件名一一对应，其余章 Python 文件从 `example_01.py` 连续编号。
- 同步书内核心代码修正：Function Calling 完整工具循环（`tool_calls` 遍历、`tool_call_id` 配对、最大步数熔断）、Flask Webhook 密钥鉴权与超时限制、Responses API `max_output_tokens` 区分、微调真实输入三元组与 `apply_chat_template`、FastAPI 按用户分桶限流、多标签 Cohen's kappa、MoE 共享层激活估算等。
- 重新标注真实核验状态：A 已实跑 12 个、B 语法/上下文核对 38 个、C 需外部条件未实跑 21 个；`case_study/run_case.py` 离线核验：A 已实跑离线模式（2026-12-23 Python 3.12.14）。
- 更新 `代码索引.md`、`运行状态汇总.md` 与 `README.md`。

## 2026-12-23：全书结构重排后的全仓同步

- 按修订后 30 章正文同步 `ch01/`～`ch30/` 全部代码与提示词示例，共 35 个 Python 脚本（修正原仓库 `ch15`/`ch16` 编号断层，并让 `ch15`、`ch16` 与正文明确引用的 `example_02`～`example_06` 文件名一一对应）。
- 同步书内核心代码修正：Function Calling 完整工具循环（`tool_calls` 遍历、`tool_call_id` 配对、最大步数熔断）、Flask Webhook 密钥鉴权与超时限制、Responses API `max_output_tokens` 区分、微调真实输入三元组与 `apply_chat_template`、FastAPI 按用户分桶限流、多标签 Cohen's kappa、MoE 共享层激活估算等。
- 重新标注真实核验状态：A 已实跑 11 个、B 语法/上下文核对 39 个、C 需外部条件未实跑 22 个；`case_study/run_case.py` 离线核验：A 已实跑离线模式（2026-12-23 Python 3.12.14）。
- 更新 `代码索引.md`、`运行状态汇总.md` 与 `README.md`。

## 配套代码仓库变更日志

记录规则：每条包含日期、章、文件、变更内容、来源；模型名／API ID 变化要单独记，不与「升级依赖」合并。

| 日期 | 章 | 文件／范围 | 变更 | 来源 |
| --- | --- | --- | --- | --- |
| 2026-12-21 | 全部 | `ch01/`–`ch30/`、代码索引 | 仓库初始化：从主稿 `AI：从认知到创造_完整正文.md` 抽取 41 个代码块，按章编号，补注释头与状态标记；另补 `ch15/example_05.py`、`example_06.py` 两个完整示例，共 43 个文件 | 主稿代码块＋`代码规范.md` |
| 2026-12-21 | 15 | `ch15/example_02.py`–`example_06.py` | 正文仓库引用统一改为数字文件名；28 个 Python 文件通过 `py_compile` 语法检查（0 失败），未做付费 API 实跑 | 语法检查脚本（2026-12-21） |
| 2026-12-21 | 15 | `ch15/example_01.py`–`example_05.py` | 第15章按 Responses API 主线重排后同步抽取；旧 `gpt-4.1-mini`／`gpt-4o-mini`／`claude-sonnet-4-6` 标为 D（历史示例） | 用户评审 P0-2＋重写后的 `part4.md` |
| 2026-12-21 | 全部 | `README.md`／`代码规范.md`／`requirements.lock.txt` | 建立示例四类状态标记、注释头强制项、依赖参考锁定版本 | 用户评审 P0-2 |
| 2026-12-21 | 6 | （跨仓库引用） | 明确「展示名称／版本档位／API ID」三列分离，示例默认值旁注明当期名见第6章附表 | 用户评审 P0-1 |
| 2026-12-23 | 全部 | `README.md`、`运行状态汇总.md`、`case_study/`、`ch*/` | 同步书名《AI：从认知到创造》、10 个 B/C 类复核结果（A 增至 20）与第15—19章贯穿案例；仓库共 57 个文件 | 2026-12-22 核查＋GitHub 同步 |

## 待办（下一轮）

- 为标为 C 的示例补充真实运行记录：在配置好密钥的机器上跑通后，把状态改为 A 并写明日期与环境。
- 按厂商当期文档逐个核对 API ID，回填第 6 章附表后同步示例默认值。
