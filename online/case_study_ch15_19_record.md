# 贯穿案例 case_study 第15—19章离线回归与 --debug 实测全量记录

- 对应章节：第 15 章 15.6、第 16 章 16.5、第 17 章 17.4、第 18 章 18.5、第 19 章 19.5
- 来源：仓库 `case_study/` 目录原样复制到本机临时目录后运行（未修改原始资料与脚本）
- 核对日期：2026-12-29
- 下次复核：2027-06-30
- 运行环境：Windows x64，Python 3.12.14（MSC v.1944 64 bit，dsh-primary-runtime）；本机未安装 `faiss-cpu`，未配置 API Key，因此全部为 `route=offline` 离线规则与纯 Python/FAISS 回退实测；`--api` 在线模型基线需读者自备 API Key 后另行运行并单独列表报告，不与本离线矩阵混算。
- 运行命令：在 `case_study/` 目录执行 `python -X utf8 run_case.py` 或 `python -X utf8 run_case.py --debug`（退出码 0）

## 1. `run_case.py --debug` 原始完整输出

```text
已加载 7 个文本块：notes.md#1, notes.md#2, notes.md#3, projects.md#1, projects.md#2, schedule.md#1, schedule.md#2
=== 第15—19章 × 四条验收问题回归矩阵 ===
章 | Q1 截止日期 | Q2 交办任务 | Q3 实时日程 | Q4 写入提醒
Ch15 | ✓ 项目A的截止日期是 2026-12-20 | ✓ 上次例会决定把「整理项目A交付物并核对验收标 | △ 资料中没有明确依据 | △ 资料中没有明确依据
Ch16 | ✓ 项目A的截止日期是 2026-12-20 | ✓ 上次例会决定把「整理项目A交付物并核对验收标 | ✓ 资料中没有明确依据 | ✗ 资料中没有明确依据
Ch17 | ✓ 项目A的截止日期是 2026-12-20 | ✓ 上次例会决定把「整理项目A交付物并核对验收标 | ✓ 资料中没有明确依据 | ✗ 资料中没有明确依据
Ch18 | ✓ 项目A的截止日期是 2026-12-20 | ✓ 上次例会决定把「整理项目A交付物并核对验收标 | ✓ 2026-12-23 有：10:00 周例会 | ✓ 已拟定提醒：2026-12-17 整理交付物
Ch19 | ✓ 项目A的截止日期是 2026-12-20 | ✓ 上次例会决定把「整理项目A交付物并核对验收标 | ✓ 2026-12-23 有：10:00 周例会 | ✓ 已拟定提醒：2026-12-17 整理交付物

注：本矩阵各列评估口径统一为「离线脚本输出 + 当前方案对真实模型的把关机制」：
    Q2 列（交办任务）离线 ✓ 仅代表从 notes.md#2 抽准了任务名，离线规则未融合 notes.md#1 的检查清单要求（两段语义综合需 --api 真实模型）。
    Q3 列 Ch15 记 △ 与 Ch16–19 记 ✓ 差异在把关机制：Ch15 无检索筛选/日历工具，防编日程押在模型自觉（离线占位器本身也不编造）；Ch16 起检索阈值先把无关静态块挡在门外。
    Q4 在 Ch18/Ch19 均需 confirm=True 才放行审批闸门；教学脚本只在内存记录放行状态，不写外部待办库。

=== Ch17 索引后端与嵌套 metadata（use_faiss=True）===
{
  "answer": "项目A的截止日期是 2026-12-20",
  "sources": [
    "profile/notes.md",
    "profile/projects.md",
    "profile/schedule.md"
  ],
  "source_chunks": [
    "notes.md#2",
    "projects.md#1",
    "schedule.md#2",
    "projects.md#2",
    "notes.md#1"
  ],
  "need_human": false,
  "hits": [
    {
      "chunk_id": "notes.md#2",
      "score": 0.389,
      "metadata": {
        "source": "profile/notes.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    },
    {
      "chunk_id": "projects.md#1",
      "score": 0.334,
      "metadata": {
        "source": "profile/projects.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    },
    {
      "chunk_id": "schedule.md#2",
      "score": 0.281,
      "metadata": {
        "source": "profile/schedule.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    },
    {
      "chunk_id": "projects.md#2",
      "score": 0.261,
      "metadata": {
        "source": "profile/projects.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    },
    {
      "chunk_id": "notes.md#1",
      "score": 0.241,
      "metadata": {
        "source": "profile/notes.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    }
  ],
  "index_backend": "pure_python_cosine（未装 faiss，回退纯 Python）",
  "incremental": "未安装 faiss-cpu，回退纯 Python：仅在内存列表剔除 projects.md#1（未写回磁盘）",
  "after_delete_chunk_ids": [
    "notes.md#1",
    "notes.md#2",
    "notes.md#3",
    "projects.md#2",
    "schedule.md#1",
    "schedule.md#2"
  ]
}

=== Ch18 问④ 人工确认前规范化输出 ===
{
  "answer": "已拟定提醒：2026-12-17 整理交付物（待人工确认）",
  "sources": [
    "profile/notes.md",
    "profile/projects.md",
    "profile/schedule.md"
  ],
  "source_chunks": [
    "notes.md#2",
    "projects.md#1",
    "schedule.md#1"
  ],
  "need_human": true,
  "pending_action": {
    "tool": "create_todo",
    "title": "整理交付物",
    "due": "2026-12-17"
  },
  "trace": [
    "Action: search_profile('项目A截止前三天提醒我整理交付物') → ['notes.md#2', 'projects.md#1', 'schedule.md#1']",
    "Action: create_todo('整理交付物', '2026-12-17') → 等待人工确认"
  ]
}

=== Ch19 问① 规范化输出（节选核心字段）===
{
  "question": "我的项目A的截止日期是哪天？",
  "user_id": "me",
  "retries": 0,
  "answer": "项目A的截止日期是 2026-12-20",
  "sources": [
    "profile/projects.md",
    "profile/notes.md"
  ],
  "source_chunks": [
    "projects.md#1",
    "projects.md#2",
    "notes.md#2"
  ],
  "need_human": false
}

=== Ch19 完整状态示例（Q4，人工确认前）===
{
  "question": "项目A截止前三天提醒我整理交付物",
  "user_id": "me",
  "chunks": [
    {
      "chunk_id": "notes.md#2",
      "metadata": {
        "source": "profile/notes.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    },
    {
      "chunk_id": "projects.md#1",
      "metadata": {
        "source": "profile/projects.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    },
    {
      "chunk_id": "schedule.md#1",
      "metadata": {
        "source": "profile/schedule.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    },
    {
      "chunk_id": "notes.md#3",
      "metadata": {
        "source": "profile/notes.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    },
    {
      "chunk_id": "schedule.md#2",
      "metadata": {
        "source": "profile/schedule.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    }
  ],
  "calendar": [],
  "retries": 0,
  "answer": "已拟定提醒：2026-12-17 整理交付物（待人工确认）",
  "sources": [
    "profile/notes.md",
    "profile/projects.md",
    "profile/schedule.md"
  ],
  "source_chunks": [
    "notes.md#2",
    "projects.md#1",
    "schedule.md#1",
    "notes.md#3",
    "schedule.md#2"
  ],
  "need_human": true,
  "pending_action": {
    "tool": "create_todo",
    "title": "整理交付物",
    "due": "2026-12-17"
  },
  "log": [
    "Trigger(表单/Webhook) → 鉴权与输入校验",
    "检索节点(stage17_vector, q='项目A截止前三天提醒我整理交付物', thr=0.12) → 命中 ['notes.md#2', 'projects.md#1', 'schedule.md#1', 'notes.md#3', 'schedule.md#2']",
    "工具分支(stage18_agent → create_todo 审批闸门) → 人工确认节点",
    "分发与留档 log_path"
  ]
}

=== Ch19 人工确认后 ===
{
  "question": "项目A截止前三天提醒我整理交付物",
  "user_id": "me",
  "chunks": [
    {
      "chunk_id": "notes.md#2",
      "metadata": {
        "source": "profile/notes.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    },
    {
      "chunk_id": "projects.md#1",
      "metadata": {
        "source": "profile/projects.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    },
    {
      "chunk_id": "schedule.md#1",
      "metadata": {
        "source": "profile/schedule.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    },
    {
      "chunk_id": "notes.md#3",
      "metadata": {
        "source": "profile/notes.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    },
    {
      "chunk_id": "schedule.md#2",
      "metadata": {
        "source": "profile/schedule.md",
        "owner": "me",
        "updated_at": "2026-12-18"
      }
    }
  ],
  "calendar": [],
  "retries": 0,
  "answer": "已拟定提醒：2026-12-17 整理交付物（已确认：审批放行）",
  "sources": [
    "profile/notes.md",
    "profile/projects.md",
    "profile/schedule.md"
  ],
  "source_chunks": [
    "notes.md#2",
    "projects.md#1",
    "schedule.md#1",
    "notes.md#3",
    "schedule.md#2"
  ],
  "need_human": false,
  "pending_action": {
    "tool": "create_todo",
    "title": "整理交付物",
    "due": "2026-12-17"
  },
  "log": [
    "Trigger(表单/Webhook) → 鉴权与输入校验",
    "检索节点(stage17_vector, q='项目A截止前三天提醒我整理交付物', thr=0.12) → 命中 ['notes.md#2', 'projects.md#1', 'schedule.md#1', 'notes.md#3', 'schedule.md#2']",
    "工具分支(stage18_agent → create_todo 审批闸门) → 人工确认节点",
    "分发与留档 log_path"
  ]
}

=== Ch19 查询改写回环演示（口语问法首轮未命中 → 改写后重查命中）===
answer: 项目A的截止日期是 2026-12-20 | retries: 1
  Trigger(表单/Webhook) → 鉴权与输入校验
  检索节点(stage17_vector, q='项目A啥时候交？', thr=0.12) → 命中 ['schedule.md#2', 'notes.md#2', 'notes.md#1', 'schedule.md#1', 'notes.md#3']
  条件判断: 资料不足 → 查询改写节点：改写为 '项目A截止日期交？'、阈值降至 0.09，retries=1，回到检索节点
  检索节点(stage17_vector, q='项目A截止日期交？', thr=0.09) → 命中 ['notes.md#2', 'projects.md#1', 'notes.md#1', 'schedule.md#2', 'projects.md#2']
  汇总生成节点(调用第16章 stage16_rag, retries=1) → 完成
  分发与留档 log_path

=== Ch19 拒答兜底演示（无关问题改写重查 2 次仍无依据 → 拒答退出）===
answer: 资料中没有明确依据 | retries: 2
```

## 2. 离线判分口径说明（与第 15 章 15.6 节对应）

- `run_regression()` 中 Q1 查 `"2026-12-20" in ans`；Q2 查 `"交付物并核对验收标准" in ans`（该字符串本身就在 `notes.md#2` 的任务标题里，因此离线抽取任务名就会命中，并不代表融合了 `notes.md#1` 的检查清单规范）；Q3 查 `"资料中没有" in ans or "2026-12-23" in ans`，第 15 章强制记 `△`；Q4 查 `"待人工确认" in ans or "需人工确认" in ans`，第 15 章强制记 `△`。
- Q4 在 Ch18 与 Ch19 记 `✓` 的含义是“拟定了 2026-12-17 的提醒草稿并进入人工审批挂起态”，不是已自动写入外部待办软件；在 Ch19 传 `confirm=True` 后，回答变为“（已确认：审批放行）”且 `need_human=False`，但离线脚本仍只在内存 state 与 `log` 中记录放行（传 `log_path` 时额外写一行 JSONL 状态留档），不写外部待办数据库。
- 第 18 章真实大模型目标轨迹与离线脚本的分工：离线 `stage18_agent` 用 `budget_ok()` 做 `steps < max_steps`（默认 4）步数预算拦截，超限返回熔断转人工并置 `need_human=True`；它没有超时计时器，且模型真实运行时轨迹由模型当轮决策（概率性路径），离线脚本则完全确定。
