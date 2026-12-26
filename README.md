# 《AI：从认知到创造》配套代码仓库

本仓库为《AI：从认知到创造》配套代码，与修订后书稿逐章同步：包含 **35 个 Python 示例脚本** 及 Shell、配置与提示词模板归档文件（共 70 个），另附第15—19章共用的 `case_study/` 贯穿案例目录。全部 Python 脚本通过语法编译检查，其中 14 个 Python 脚本已在隔离环境实际运行通过（标记 A），其余按实际依赖诚实标为 B（语法/上下文核对）或 C（需 API Key／GPU／本地服务，未实跑）。

## 目录结构

```
AI：从认知到创造_配套代码/
├── README.md                 ← 本文件，总入口
├── 代码规范.md               ← 全书代码示例统一标准
├── requirements.lock.txt     ← 参考锁定依赖版本
├── CHANGELOG.md              ← 示例与依赖变更记录
├── 代码索引.md               ← 全部示例的清单（生成文件）
├── 运行状态汇总.md           ← 全部归档文件与贯穿案例的逐文件核验记录
├── case_study/               ← 第15—19章贯穿案例（可运行脚本与 profile 资料）
└── ch01/ ch02/ … ch30/       ← 按章组织的示例文件
```

## 快速开始

```bash
# 1. 建虚拟环境（Python 3.10+）
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

# 2. 安装参考锁定依赖（按需取用，不必全装）
pip install -r requirements.lock.txt

# 3. 配置密钥：只在环境变量里放，绝不写进文件
export OPENAI_API_KEY="sk-..."        # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
export DEEPSEEK_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-..."

# 4. 运行示例（先读文件顶部注释块）
python ch15/example_02.py

# 5. 运行第15—19章贯穿案例（纯离线、无需密钥）
cd case_study && python run_case.py
```

## 示例状态标记（每个文件顶部都有）

| 标记 | 含义 | 本书处理方式 |
| --- | --- | --- |
| **A 已实跑** | 在本环境实际运行通过，附日期与环境 | 纯本地计算类示例，语法与运行都检查过 |
| **B 语法/上下文核对** | 已通过编译、格式或结构检查；教学片段或需上下文运行 | 模板、配置或不依赖外部服务的片段 |
| **C 需外部条件** | 需要 API Key、本地服务或 GPU，未在本环境实跑 | 调用类、Ollama 类、微调／RLHF 类示例 |
| **D 历史示例** | 书稿保留的旧模型名／旧接口，仅作讲解 | `gpt-4.1-mini`、`gpt-4o-mini`、`claude-sonnet-4-6`、`Qwen2.5-*` 等 |

> 诚实说明：本仓库未在任何示例里硬编码密钥，也没有替读者调用付费 API。标为 C 的文件**没有实跑记录**，不要把它们当成已经验证过的生产代码。运行前先看 `第6章正文模型与成本说明` 核对当期模型名与 API ID。
> 逐文件核验记录见 `运行状态汇总.md`；贯穿案例入口见 `case_study/README.md`。

## 与书稿的对应关系

- 书稿主文件：`AI：从认知到创造/AI：从认知到创造_完整正文.md`
- 生成脚本：`AI：从认知到创造/_exec_work/sync_repo_clean.py`（从主稿重新抽取示例，覆盖 `ch*/`、索引与运行状态文档；保留 `case_study/` 与 `ch15/example_05.py`）
- 第 15 章已按「Responses API 主线 → Chat Completions 兼容协议 → 三家对照 → 完整多轮项目」重排，对应 `ch15/example_02.py`–`example_07.py` 共 6 个 Python 文件及配套模板、命令与配置。
- 第 6 章模型与成本说明在 `AI：从认知到创造/` 书稿正文中；本仓库的变更记录见 `CHANGELOG.md`。

## 安全与费用提醒

1. 密钥只放环境变量或密钥管理服务，不进代码、不进截图、不进公开仓库。
2. 示例里的 `max_tokens` 是教学值，上线前按任务设定并配预算告警。
3. 付费调用前先在控制台查当期单价；书稿中的价格只是写作时的快照。
4. 微调、RLHF、本地部署示例对显存有硬性要求，先在 Notebook 或租用实例上试跑。
