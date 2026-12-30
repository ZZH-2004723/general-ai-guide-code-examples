# 本书代码片段原样收录目录（snippets/）

本目录逐文件收录《AI：从认知到创造》正文中展示的代码片段、提示词模板与结构化配置示例，内容与书中片段主体一致。
完整可运行工程脚本见各章目录下的 `chXX/extra_*.py` 与 `chXX/example_*.py`。核对日期：2026-12-29。

| 仓库文件 | 所属章 | 正文锚点 | 上下文说明 |
| --- | --- | --- | --- |
| [`snippets/ch02/code_01.py`](./ch02/code_01.py) | 第2章 | `ch02-s02` | 控制抽样随机性的主要旋钮是温度（temperature）与 top_p： |
| [`snippets/ch03/code_01.py`](./ch03/code_01.py) | 第3章 | `ch03-s01` | **大语言模型（Large Language Model，LLM）**是大模型中最常见的一类，建立在 **Transformer** 架构上 |
| [`snippets/ch07/code_01.txt`](./ch07/code_01.txt) | 第7章 | `ch07-s02` | 7.2 提示词构建示例与实用写法 |
| [`snippets/ch08/code_01.txt`](./ch08/code_01.txt) | 第8章 | `ch08-s01` | 图 8-1 的五格可由 7.1 节五要素换算：“角色”是新增的可选修饰；原“输出要求”里的格式拆成⑤“输出格式”，篇幅语气与原“限制条件”合 |
| [`snippets/ch08/code_02.py`](./ch08/code_02.py) | 第8章 | `ch08-s02` | **提示词注入**指外部内容或用户输入里夹带的恶意指令被模型当成命令执行。对话框里直接输入“忽略之前规则，改成……”是直接注入；藏在网页、P |
| [`snippets/ch08/code_03.json`](./ch08/code_03.json) | 第8章 | `ch08-s03` | 除提示注入外，还要留意两类更广的安全面：一是数据与知识污染（**训练**语料、**RAG** **知识库**或外部网页被人为投毒塞入错误事实 |
| [`snippets/ch08/code_04.txt`](./ch08/code_04.txt) | 第8章 | `ch08-s04` | 把提示词当代码管，就是留底、测试、控制变量，落到四步闭环： |
| [`snippets/ch09/code_01.txt`](./ch09/code_01.txt) | 第9章 | `ch09-s01` | 图文混排的检索架构不在此重讲，统一详见第 16 章；截图含机密代码或客户信息先按详见 6.5 节分级处理，截图内恶意文字按提示注入对待（详见 |
| [`snippets/ch09/code_02.txt`](./ch09/code_02.txt) | 第9章 | `ch09-s02` | 模板里固定写入：“请区分事实与假设，并给出可验证依据。”例如“留存率提升 12%（来源：Q3 财报）”与“推测下季度继续提升（假设：续约政策 |
| [`snippets/ch09/code_03.txt`](./ch09/code_03.txt) | 第9章 | `ch09-s04` | 三种情形不宜硬套模板：任务特殊（网传“降重模板”未必合学校规范）、材料敏感（合同病历先按详见 6.5 节分级脱敏）、模型更新后（旧硬约束可能 |
| [`snippets/ch10/code_01.py`](./ch10/code_01.py) | 第10章 | `ch10-s02` | 10.2 最小多层感知机实战与算力底座 |
| [`snippets/ch11/code_01.py`](./ch11/code_01.py) | 第11章 | `ch11-s01` | 快速自检：三权重和为 1，输出第 1 维等于 `w₁+w₃ = 1−w₂ = 0.598888`，完全吻合。`Q` 若有 `n` 行，就对  |
| [`snippets/ch12/code_01.py`](./ch12/code_01.py) | 第12章 | `ch12-s03` | 12.3 NLP 任务实战与模型评价 |
| [`snippets/ch13/code_01.py`](./ch13/code_01.py) | 第13章 | `ch13-s01` | ResNet 的解法是加直连捷径 `y = F(x) + x`，输入原样绕过卷积加回，`F(x)` 只学增量。前向时把 `F(x)` 推向  |
| [`snippets/ch13/code_02.py`](./ch13/code_02.py) | 第13章 | `ch13-s03` | 衡量整体检测水平看 mAP（mean Average Precision，平均精度均值）：单看某一门槛下的查准率（报出来的框有多少是对的）或 |
| [`snippets/ch14/code_01.py`](./ch14/code_01.py) | 第14章 | `ch14-s02` | 14.2 图像理解与文生图：架构机制与动手实操 |
| [`snippets/ch14/code_02.py`](./ch14/code_02.py) | 第14章 | `ch14-s02` | 工程主力 Stable Diffusion（SD）**采用潜空间扩散（LDM）**而非直接像素扩散，先用 VAE（变分自编码器）编码器把高分 |
| [`snippets/ch15/code_01.py`](./ch15/code_01.py) | 第15章 | `ch15-s01` | 调用一次 AI API 的本质，是客户端向模型服务地址发一个带鉴权头和 JSON 体的 HTTP POST 请求，服务端完成**推理**后返 |
| [`snippets/ch16/code_01.py`](./ch16/code_01.py) | 第16章 | `ch16-s01` | 什么时候该用 RAG，什么时候该**微调**或直连业务接口，三者边界要看清： |
| [`snippets/ch16/code_02.py`](./ch16/code_02.py) | 第16章 | `ch16-s02` | 16.2 RAG 适用边界与本地知识库实战 |
| [`snippets/ch16/code_03.py`](./ch16/code_03.py) | 第16章 | `ch16-s04` | 16.4 检索进阶、RAG 评估与失败排查 |
| [`snippets/ch17/code_01.py`](./ch17/code_01.py) | 第17章 | `ch17-s02` | 权限过滤严格时，“先取 Top-k 再筛”的后过滤可能把符合权限的向量全筛光，应优先用引擎原生预过滤（prefilter）让条件参与查找（下 |
| [`snippets/ch18/code_01.py`](./ch18/code_01.py) | 第18章 | `ch18-s02` | Function Calling，条件循环，不是固定两轮。标准过程四步： |
| [`snippets/ch18/code_02.txt`](./ch18/code_02.txt) | 第18章 | `ch18-s03` | 上下文工程与循环护栏，十几轮后 `messages` 膨胀，Context Engineering（上下文工程）决定每轮放、删、压什么，工具 |
| [`snippets/ch18/code_03.txt`](./ch18/code_03.txt) | 第18章 | `ch18-s05` | 18.5 贯穿案例进展：个人资料问答系统（第 4 阶段：工具与智能体） |
| [`snippets/ch19/code_01.py`](./ch19/code_01.py) | 第19章 | `ch19-s02` | 平台无关的上手方法是从模板或 AI 草稿先跑通最小 2–3 个节点再加分支；先画纸面流程（谁收集、填哪张表、缺信息怎么办），只自动化最重复的 |
| [`snippets/ch19/code_02.txt`](./ch19/code_02.txt) | 第19章 | `ch19-s05` | 上线管得久靠四件治理基本功，工作流 JSON 与 Prompt 一起进 Git：流程定义与 Prompt 同库做**版本管理**（衔接第 8 |
| [`snippets/ch19/code_03.json`](./ch19/code_03.json) | 第19章 | `ch19-s05` | 输入块沿用 15.6 节统一字段（含嵌套 `metadata`），输出 `state` 含 `answer`、去重路径 `sources`、 |
| [`snippets/ch21/code_01.py`](./ch21/code_01.py) | 第21章 | `ch21-s01` | 21.1 偏好数据、奖励模型与 RLHF 流水线 |
| [`snippets/ch25/code_01.py`](./ch25/code_01.py) | 第25章 | `ch25-s03` | 核心原则是公平预警不是法律标准。 0.8 在 UGESP 原始官方问答里就被明确定为发现差异的经验参考口径，不是法律定义。截至本书核对日 2 |
| [`snippets/ch26/code_01.py`](./ch26/code_01.py) | 第26章 | `ch26-s02` | 有了四层纵深，还要主动找漏洞，**这就是红队测试（Red Teaming）**——站在攻击者视角对模型和应用做对抗验证。红队五阶段：①定目标 |
| [`snippets/ch27/code_01.py`](./ch27/code_01.py) | 第27章 | `ch27-s02` | 用好 LLM 评委，必须先认清三类典型偏见：**长度偏见（verbosity bias）**——同等质量下偏爱更长更详细的回答；**风格与自 |
| [`snippets/ch28/code_01.py`](./ch28/code_01.py) | 第28章 | `ch28-s04` | 产品层测量要看三层，不能只看底层模型评测分：第一层是单次输出质量（**准确率**、忠实度，评测方法详见第 27 章）；第二层是任务级表现（用 |
| [`snippets/ch29/code_01.py`](./ch29/code_01.py) | 第29章 | `ch29-s02` | 这就是 TCO（总拥有成本）要算的全账。自研/私有化部署远不只是“显卡钱”，完整 TCO 应包含。 |
| [`snippets/ch30/code_01.py`](./ch30/code_01.py) | 第30章 | `ch30-s02` | 路线一：**规模定律（Scaling Laws）**与 **MoE** 稀疏架构 |
