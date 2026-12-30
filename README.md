# 《AI：从认知到创造》配套代码仓库

本仓库为《AI：从认知到创造》配套代码，与书稿逐章同步：包含原有 **35 个 Python 示例脚本** 及 Shell、配置与提示词模板归档文件（共 70 个）与 `case_study/` 贯穿案例目录；2026-12-29 起同步电子书增强版新增配套——**50 个 `chXX/extra_*.py` 完整与简便方法脚本**（替代繁琐手工步骤的可运行实现与扩展脚本，核验 A=34 / B=1 / C=15）、`snippets/` 书内片段原样收录（35 个文件）、`online/` 时效资料（28 份，均带核对与复核日期）与 `interactive_data/` 交互数据 JSON（10 份）。全部 Python 脚本通过语法编译检查，其中 14 个 Python 脚本已在隔离环境实际运行通过（标记 A），其余按实际依赖诚实标为 B（语法/上下文核对）或 C（需 API Key／GPU／本地服务，未实跑）。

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
├── online/                   ← 28 份时效资料与实测记录（核对日期 2026-12-29，复核 2027-06-30）
├── snippets/                 ← 电子书中展示的代码/提示词/JSON 片段原样收录及 README 映射表
├── interactive_data/         ← 电子书自测、清单、计算器、术语等交互数据 JSON（10 份）
└── ch01/ ch02/ … ch30/       ← 按章组织的示例文件（含外移长代码与简便方法的 extra_*.py）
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
- 电子书增强版对应：主稿 15.4—16.0 万汉字版本从正文移出的长代码与繁琐手工步骤完整实现，保存在各章 `chXX/extra_*.py`（正文中以 `chXX/extra_*.py` 路径与完整 GitHub URL 回指）；正文代码框片段原样文件保存在 `snippets/chXX/`；外移单价、硬件价格、平台操作、前沿快照等时效资料保存在 `online/`。注意 `extra_*.py` 为针对简便方法与完整流程人工编写并逐一核验的脚本，请勿使用旧的 `sync_repo_clean.py` 自动抽取脚本覆盖。
- 第 15 章已按「Responses API 主线 → Chat Completions 兼容协议 → 三家对照 → 完整多轮项目」重排，对应 `ch15/example_02.py`–`example_07.py` 共 6 个 Python 文件及配套模板、命令与配置。
- 第 6 章模型与成本说明在 `AI：从认知到创造/` 书稿正文中；本仓库的变更记录见 `CHANGELOG.md`。

## 安全与费用提醒

1. 密钥只放环境变量或密钥管理服务，不进代码、不进截图、不进公开仓库。
2. 示例里的 `max_tokens` 是教学值，上线前按任务设定并配预算告警。
3. 付费调用前先在控制台查当期单价；书稿中的价格只是写作时的快照。
4. 微调、RLHF、本地部署示例对显存有硬性要求，先在 Notebook 或租用实例上试跑。
