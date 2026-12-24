状态 State = {"question": "", "user_id": "", "chunks": [], "calendar": [], "retries": 0,
              "answer": "", "sources": [], "source_chunks": [], "need_human": false, "log": []}
Trigger(表单/Webhook) → 鉴权与输入校验 → [检索节点 search_profile] → [条件判断：资料是否足够？]
    ├─ 足够 → [汇总生成：组织带来源答案] → [条件分支：涉及写入或低置信度？]
    │        ├─ 是 → [人工确认闸门 confirm=True 才写入] → [分发与留档 log_path] → 结束
    │        └─ 否 → [分发与留档 log_path] → 结束
    ├─ 需实时日程 → [工具分支：get_calendar] → [汇总生成] → [分发与留档] → 结束
    └─ 资料不足 且 retries < 2 → [查询改写节点]（State.retries += 1）──┐
        ↑                                                          │
        └────────────── 回到 [检索节点]（Loop 回环） ←──────────────┘
    资料不足 且 retries >= 2 → [拒答兜底：明确说明未查到依据，建议补充资料] → 结束
