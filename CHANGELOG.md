# CHANGELOG

## 2026-12-29 · v2.1 电子书与附带文件同步修订（按作者审读意见）

- **自测题移除**：四种格式（MD / Word / PDF / HTML / EPUB）删除全部新加入的自测题（6 章 30 题），只保留各章原有『本章常见问答』，且常见问答不以列点呈现；`quizzes.json` 清空为 `status: removed_by_author_request`。
- **导入导出移除**：HTML 阅读器删除“导出学习记录”“导出清单与成绩 CSV”“导入学习记录”按钮及对应脚本逻辑；`progress_spec.json` 与 `interactive_manifest.json` 同步标注移除。
- **Word 版式恢复与统一**：公式居中加粗（黑色粗体）；30 章全部带琥珀黄橙色 `B5651D`「本章导读」；节内小板块题（含静态算例标题）仅保留加粗文字，无底纹、无边框、无标题样式；安全提示恢复橙色底 `FDF3E7`，仅内容补充蓝底 `EAF1F8`，普通引用不加底纹。
- **内容回退与融合**：序言保留原稿 5 段并与新增阅读约定有机融合，标题恢复原版「序言：如何读懂这本指南」；结语与原稿逐字一致；原稿非列点的段落恢复为普通段落（原书原有的清单与参考文献除外）。
- **正文去日期标注**：正文中不再出现“核对日期 / 下次复核 / 复核日期”字样；时效日期仅保留在 `online/` 在线资料文档内部及本仓库说明中（在线资料核对日期：2026-12-29，下次复核日期：2027-06-30）。
- **HTML 排版对齐 Word**：正文改为 Times New Roman + 宋体（10.5pt 对应 14px、常规 400 字重），消除正文多余加粗；右侧导航栏与正文拉开间距并重构为篇—章—小节三级层次目录；公式居中加粗；小板块题纯加粗。
- **数据同步**：`interactive_data/` 10 份 JSON、`snippets/` 与书内 37 个代码块一一对应（`examples.json` 的 `code_examples` 精确为 37 项）。

## 2026-12-29：同步电子书增强版配套（长代码外移、简便方法脚本、时效资料与交互数据）

- 新增 `chXX/extra_*.py` 共 **50** 个 Python 脚本，承接电子书中外移的长代码与现有简便方法可运行实现（如 TRL/PEFT SFT 与 DPO 配置脚本、FAISS/向量检索、离线 RAG 评测、网关重试与限流、合规与红队自检、评测统计 Bootstrap/kappa 等）。50 个全部通过 `py_compile`；在 Python 3.12.14 隔离临时目录实测：**A 实跑通过 34 个、B 部分核对 1 个、C 需外部依赖/密钥/GPU/长时压测 15 个**，文件头 `# 实跑状态` 与 `运行状态汇总.md` 第四节一一对应（核心逻辑因缺依赖/密钥跳过的脚本均如实标 C）。
- 新增 `online/` **28** 份 Markdown 资料，承接电子书中移出的时效信息（单价、硬件价格、模型目录与实测输出、平台教程、产业与前沿快照），每份均标明核对日期 `2026-12-29` 与下次复核日期 `2027-06-30`。
- 新增 `snippets/` **35** 个正文片段原样文件与 `snippets/README.md` 索引，使电子书中每一个代码框都有真实存在且逐行包含该片段内容的仓库文件链接（Python 片段 `24/24` 通过 `py_compile`）。
- 新增 `interactive_data/` **10** 份 JSON（电子书交互数据（v2.1 同步版，自测题与导入导出已按作者要求移除）：`quizzes.json`（已按作者要求清空停用：新加自测题从四格式全部移除，只保留各章常见问答）、`checklists.json` 6 组清单、`calculators.json` 4 项计算器、`glossary.json` 55 英文缩写+189 分类词条、`routes.json` A–D 四条路线、`examples.json`、logits/注意力演示与进度/挂载清单），已通过 71 项结构与公式一致性校验（PASS 71 / FAIL 0）。
- 原有 70 个归档文件（35 py + 35 非 py）与 `case_study/` 内容未改动，沿用 2026-12-25 核验记录；同步更新 `README.md`、`代码索引.md`、`运行状态汇总.md`。


## 2026-12-25：随最新 Word 定稿同步目录、代码字体与交叉引用口径

- 以 `AI：从认知到创造_图书版.docx`（20:23 后恢复目录并统一版式）为准同步全部派生格式与只读备份；正文代码运行内容未变。
- 同步 3 处代码/模板注释中的交叉引用口径：`ch10/example_01.py`（详见第 10.3 节）、`ch11/example_01.py`（详见第 10.1 节）、`ch18/prompt_02.md`（沿用第 15.6 节锚点）。

## 2026-12-25：对照全书审读报告同步修订代码与贯穿案例

- 与书稿审读核查同步修改代码（对应书稿修改清单条目编号）：
  - `ch12/` NER 示例：书稿代码明确说明 CLUENER 模型真实标签为 `name`/`address`/`organization` 等（非 `PER`/`LOC`），仓库对应脚本同步更新。
  - `ch13/transfer_resnet_cpu.py`（新增）：冻结 ResNet18 主干、只训二分类头的迁移学习对照脚本（预训练 vs 随机初始化），已在 CPU（Python 3.12.14）实跑通过（约 7 秒，A 组准确率 100%、B 组 50%）。
  - `ch14/example_03.py`：OCR 依赖与代码从已停更的 `rapidocr_onnxruntime` 更新为官方现行 `rapidocr`（3.x）API。
  - `ch15/example_06.py`：补上缺失的 `import os`（原样运行会 `NameError`）。
  - `ch15/example_07.py`：`parse_result` 增加 `answer` 字段存在性与类型校验、按异常类型有限重试、网络异常不重试、多轮历史正确切片不重复；Mock 客户端实测通过。
  - `ch16/example_02.py`：新增 `format_docs`（带 `[序号]（来源：…）` 与提示词编号要求）和 `ask_with_sources()` 由程序回填 `sources` 列表，已用真实 `PromptTemplate` + LCEL 管道离线 Mock 实测通过。
  - `ch21/example_01.py`：DPO 数据从纯字符串改为 `messages` 对话列表（触发 TRL 自动套用模型 chat template），并设 `tokenizer.padding_side="left"`。
  - `ch23/example_01.py`：网关改为 `async def` + `httpx.AsyncClient` 异步流式转发，Pydantic `Body` 接收 JSON `prompt`，返回 `StreamingResponse` 前先检查上游状态码（失败抛真实非 200 状态码）；已用 `FastAPI TestClient` 离线 Mock 通过 6 项测试。
  - `ch23/gateway.py`（新增）：与 `example_01.py` 内容一致，对应书稿 `uvicorn gateway:app --port 9000` 命令。
  - `ch23/script_02.sh`：`UPSTREAM_MODEL` 改为 `${MODEL:-Qwen/Qwen2.5-7B-Instruct}` 判空回退，避免跨终端 `$MODEL` 未定义导出空串导致上游 404。
  - `ch26/example_01.py`：蜜罐探针不再把 `CANARY` 拼进用户输入，消除回显假阳性，并补充安全口径说明。
  - `ch30/example_01.py`：MoE 共享层参数按配置正向估算（约 1.6B）、明确“单个专家”指跨全部 32 层的完整 FFN 模块集合（约 5.6B），代码注释实测输出同步为约 12.9B。
- 贯穿案例 `case_study/` 升级：
  - `common.py`：块对象统一为嵌套 `metadata`（`source`/`owner`/`updated_at`），`retrieve` 支持 `filter` 元数据过滤，`format_sources` 只返回纯文件路径，新增 `format_source_chunks` 返回块号。
  - `profile/notes.md`：`#1` 改为交付规范（验收清单要求），`#2` 写任务名与时限，让验收题②真正需要两段信息。
  - `run_case.py`：第 19 章 `stage19_workflow` 真实串联 `retrieve`/`stage17_vector`、`stage16_rag`、`stage18_agent` 与人工确认闸门，实现真实 `retries` 状态字段、查询改写回环（上限 2 次后拒答退出）与真实 `max_steps` 工具预算熔断；`--debug` 新增回环成功与重查 2 次拒答两个实测演示。
  - `profile_agent_api.py`（新增）：封装 `search_profile`/`get_calendar`/`create_todo` 三个工具的 `TOOLS_SCHEMA` 与真实模型循环（含审批闸门拦截），支持命令行单题运行与 `--confirm`。
- 全部 `ch*/` Python 脚本重新通过 `py_compile`；更新 `README.md`、`代码索引.md`、`运行状态汇总.md`。
- 同步后 `ch*/` 归档文件共 **70** 个（Python 脚本 **35** 个），Python 脚本状态统计 A=14、B=7、C=14（另有 35 个非 Python 归档文件按结构核对标 B）；贯穿案例离线实跑通过。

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
