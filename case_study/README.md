# 第15—19章贯穿案例：个人资料问答系统

虚构占位材料：`profile/projects.md`、`profile/notes.md`、`profile/schedule.md`（更新时间 `2026-12-18`，项目A截止日期 `2026-12-20` 为虚构日期）。锚点日期 `REF_DATE = 2026-12-16` 仅用于让「下周三」可复现。

## 运行

```bash
python run_case.py          # 离线确定性回归：五章阶段 + 四条验收问题矩阵
python run_case.py --debug  # 追加打印 Ch19 人工确认前后状态、Ch17 FAISS 后端
python run_case.py --api    # 真实 OpenAI 兼容 API 路径，需 OPENAI_API_KEY
```

## 实跑状态（A/B/C/D）

| 文件 | 状态 | 说明 |
|---|---|---|
| `common.py` | A 已实跑 | 加载 7 个文本块、字符二元组哈希向量、owner 过滤与余弦检索 |
| `run_case.py --offline` | A 已实跑 | 五章阶段与四条验收问题全链路回归通过；FAISS `IndexFlatIP` 后端已实跑 |
| `run_case.py --api` | C 需外部条件未实跑 | 需 `OPENAI_API_KEY`（可选 `OPENAI_BASE_URL` / `OPENAI_MODEL`） |
| `profile/*.md` | D 历史/虚构示例 | 虚构占位材料，不涉及真实来源 |

注意：`common.py` 的 `embed()` 是字符二元组哈希向量，仅用于离线可复现，不具备语义泛化能力；真实项目应替换为第16章的语义 Embedding 模型。写入工具 `create_todo` 默认需人工确认，确认前不落盘。
