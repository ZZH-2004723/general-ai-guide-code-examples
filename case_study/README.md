# 第15—19章贯穿案例：个人资料问答系统

虚构占位材料：`profile/projects.md`、`profile/notes.md`、`profile/schedule.md`（更新时间 `2026-12-18`，项目A截止日期 `2026-12-20` 为虚构日期）。锚点日期 `REF_DATE = 2026-12-16` 仅用于让「下周三」可复现。

语料分工（2026-12-25 修订）：`notes.md#1` 记录交付规范（正式提交须随附逐项核对验收标准的检查清单），`notes.md#2` 写明具体任务名「整理项目A交付物并核对验收标准」与初稿时限（截止前三天）。要完整回答问题②需结合这两段；离线规则只抽取 #2 的任务名，多段语义综合需 `--api` 真实模型完成，回归矩阵与书稿 15.6/16.5 已统一按此口径说明。

## 运行

```bash
python run_case.py               # 离线确定性回归：五章阶段 + 四条验收问题矩阵
python run_case.py --debug       # 追加打印 Ch17 索引删除对照、Ch18 审批 JSON、Ch19 状态与查询改写回环/拒答演示
python run_case.py --api         # 15/16/18/19 阶段接入真实 OpenAI 兼容 API（需 OPENAI_API_KEY）
python profile_agent_api.py      # 单独运行第 18 章真实模型三工具智能体（需 OPENAI_API_KEY）
python profile_agent_api.py "上次例会决定把什么任务交给我？"
python profile_agent_api.py "项目A截止前三天提醒我整理交付物" --confirm   # 显式放行 create_todo 审批闸门
```

## 实跑状态（A/B/C/D）

| 文件 | 状态 | 说明 |
|---|---|---|
| `common.py` | A 已实跑 | 加载 7 个文本块、嵌套 `metadata`（source/owner/updated_at）、支持 `filter={"metadata.owner": ...}` 的权限预过滤检索、返回纯路径 `sources` 与独立 `source_chunks` |
| `run_case.py`（离线） | A 已实跑 | 五章与四条验收问题全链路回归通过；第 16 章 RAG 离线阶段已接入带真实 `retries` 计数与查询改写回环的第 19 章状态机；`stage17_vector` 调用真实 FAISS `IndexFlatIP`（`IndexFlatIP` 精确索引）与 `index.remove_ids` 增量删除；问 ③ 在 Ch15 记 △（模型端风险把关不足）、Ch16 起记 ✓（离线拒答且检索阈值把关） |
| `profile_agent_api.py` | B/C 部分实测 | 无密钥时报错提示与退出码已实测；Mock 模型验证了工具循环分发与 `max_steps` 预算熔断；真实模型轨迹需 `OPENAI_API_KEY` |
| `run_case.py --api` | C 需外部条件未实跑 | 需 `OPENAI_API_KEY`（可选 `OPENAI_BASE_URL` / `OPENAI_MODEL`） |
| `profile/*.md` | D 历史/虚构示例 | 虚构占位材料，不涉及真实来源 |

注意：`common.py` 的 `embed()` 是字符二元组哈希向量，仅用于离线可复现，不具备语义泛化能力；真实项目应替换为第16章的语义 Embedding 模型。写入工具 `create_todo` 默认需人工确认（`confirm=True` 才放行），且教学脚本只操作内存字典、不写外部数据库。
