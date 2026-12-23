# -*- coding: utf-8 -*-
# 第15—19章贯穿案例：个人资料问答系统（五章递进 + 四条验收回归）
# 依赖：Python 标准库；numpy / faiss 可选（第17章索引演示）
# 运行：python run_case.py            # 离线确定性回归，无需 API Key
#       python run_case.py --api      # 真实 OpenAI 兼容 API 路径（需 OPENAI_API_KEY）
# 实跑状态：A 已实跑（--offline 离线全链路与四条验收回归）；C 真实 API 调用需外部密钥未实跑
"""按第15—19章依次叠加能力，并对第15章的四条验收问题做逐章回归。"""
import argparse
import json
import os
import re
from datetime import date, timedelta
from pathlib import Path

from common import (ACCEPTANCE_QUESTIONS, PROFILE_DIR, cosine, embed,
                    format_sources, load_chunks, offline_answer, retrieve)

REF_DATE = date(2026, 12, 16)          # 虚构锚点日期，使「下周三」可复现
CALENDAR = {
    "2026-12-17": ["15:00 评审会"],
    "2026-12-23": ["10:00 周例会", "15:00 交付物复核"],
}


def llm(prompt, api=False):
    """离线返回确定性占位回答；--api 时走 OpenAI 兼容 Chat Completions。"""
    if not api:
        return offline_answer(prompt, [])
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"],
                    base_url=os.environ.get("OPENAI_BASE_URL"))
    return client.chat.completions.create(
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        timeout=20,
    ).choices[0].message.content


# 第15章：全文塞进 system 提示词
def stage15_naive(question, chunks, api=False):
    full_text = "\n\n".join(c["text"] for c in chunks)
    prompt = f"只依据以下个人资料回答，资料中没有就直说不知道。\n{full_text}\n\n问题：{question}"
    answer = llm(prompt, api) if api else offline_answer(question, chunks)
    return {"answer": answer, "sources": [], "note": "全文重发，无稳定出处"}


# 第16章：RAG 两阶段（切块 + 检索 + 带来源回答）
def stage16_rag(question, chunks, api=False):
    hits = retrieve(question, chunks, k=3)
    context = "\n\n".join(f'[{c["chunk_id"]}] {c["text"]}' for _, c in hits)
    prompt = ("只依据下面的资料回答并给出处；资料里没有就直说「资料中没有」。\n"
              f"资料：{context}\n问题：{question}")
    answer = llm(prompt, api) if api else offline_answer(question, hits)
    return {"answer": answer, "sources": format_sources(hits),
            "note": "按需取 Top-3 块，并从检索元数据回填 sources"}


# 第17章：独立向量底座（元数据过滤 + 增量删除重写）
def stage17_vector(question, chunks, user_id="me", k=5, use_faiss=False):
    allowed = [c for c in chunks if c["owner"] == user_id]
    if use_faiss:
        try:
            import faiss
            import numpy as np
            index = faiss.IndexFlatIP(len(allowed[0]["vector"]))
            index.add(np.array([c["vector"] for c in allowed], dtype="float32"))
            qv = np.array([embed(question)], dtype="float32")
            scores, idxs = index.search(qv, k)
            hits = [(float(scores[0][i]), allowed[idxs[0][i]])
                    for i in range(k) if scores[0][i] >= 0.12]
        except ImportError:
            hits = retrieve(question, chunks, k=k, owner=user_id)
            use_faiss = False
    else:
        hits = retrieve(question, chunks, k=k, owner=user_id)
    # 演示按 id 精确删除旧条目后增量重写（只改内存副本，不改磁盘文件）
    updated = [c for c in allowed if c["chunk_id"] != "projects.md#1"]
    return {"answer": offline_answer(question, hits),
            "sources": format_sources(hits),
            "hits": [{"chunk_id": c["chunk_id"], "score": round(s, 3),
                      "owner": c["owner"], "updated_at": c["updated_at"]}
                     for s, c in hits],
            "index_backend": "faiss.IndexFlatIP" if use_faiss else "numpy",
            "incremental": f"已按 id 删除 projects.md#1，剩余 {len(updated)} 块待重写"}


# 第18章：工具调用与 ReAct 循环（写入需人工确认）
def stage18_agent(question, chunks, user_id="me", confirm=None, max_steps=4):
    trace = []

    def search_profile(query):
        hits = retrieve(query, chunks, k=3, owner=user_id)
        trace.append(f"Action: search_profile({query!r}) → {format_sources(hits)}")
        return hits

    def get_calendar(day):
        trace.append(f"Action: get_calendar({day!r})")
        return CALENDAR.get(day, [])

    def create_todo(title, due):
        if confirm is not True:
            trace.append(f"Action: create_todo({title!r}, {due!r}) → 等待人工确认")
            return {"need_human": True, "pending": {"title": title, "due": due}}
        trace.append(f"Action: create_todo({title!r}, {due!r}) → 已确认写入")
        return {"need_human": False, "created": {"title": title, "due": due}}

    hits = search_profile(question)
    need_human = False
    todo = None
    answer = "资料中没有"
    if "截止日期" in question:
        answer = offline_answer(question, hits)
    elif "例会" in question:
        answer = offline_answer(question, hits)
    elif "有空" in question:
        day = (REF_DATE + timedelta(days=7)).isoformat()   # 下周三
        busy = get_calendar(day)
        answer = f"{day} 有：{'、'.join(busy)}" if busy else f"{day} 暂无安排"
    elif "提醒" in question and hits:
        m = re.search(r"截止日期[：:]\s*(\d{4}-\d{2}-\d{2})",
                      "\n".join(c["text"] for _, c in hits))
        if m:
            due = (date.fromisoformat(m.group(1)) - timedelta(days=3)).isoformat()
            todo = create_todo("整理交付物", due)
            need_human = todo["need_human"]
            answer = f"已拟定提醒：{due} 整理交付物" + ("（待人工确认）" if need_human else "（已写入）")
    return {"answer": answer, "sources": format_sources(hits),
            "need_human": need_human, "todo": todo, "trace": trace[:max_steps]}


# 第19章：Graph / State / Loop 工作流
def stage19_workflow(question, chunks, user_id="me", confirm=None, log_path=None):
    state = {"question": question, "user_id": user_id, "chunks": [], "calendar": [],
             "answer": "", "sources": [], "need_human": False, "log": []}
    state["log"].append("Trigger(表单/Webhook) → 鉴权与输入校验")
    assert user_id and len(question) <= 500, "输入校验失败"
    allowed = [c for c in chunks if c["owner"] == user_id]
    state["chunks"] = [{k: c[k] for k in ("chunk_id", "source", "owner", "updated_at")}
                       for c in allowed]
    hits = retrieve(question, allowed, k=5, owner=user_id)
    state["sources"] = format_sources(hits)
    state["log"].append("检索节点(第17章向量库) → 条件分支")

    if "有空" in question:
        day = (REF_DATE + timedelta(days=7)).isoformat()
        state["calendar"] = CALENDAR.get(day, [])
        state["answer"] = f"{day} 有：{'、'.join(state['calendar'])}" if state["calendar"] else f"{day} 暂无安排"
        state["log"].append(f"工具节点(get_calendar) → 汇总生成（sources={state['sources']}）")
    elif "提醒" in question and hits:
        m = re.search(r"截止日期[：:]\s*(\d{4}-\d{2}-\d{2})",
                      "\n".join(c["text"] for _, c in hits))
        due = (date.fromisoformat(m.group(1)) - timedelta(days=3)).isoformat() if m else "待确认"
        state["need_human"] = confirm is not True
        state["answer"] = (f"拟创建待办：{due} 整理交付物"
                           + ("（需人工确认后写入）" if state["need_human"] else "（已确认写入）"))
        state["log"].append("工具节点(create_todo) → 人工确认 → 分发与留档")
    else:
        state["answer"] = offline_answer(question, hits)
        state["log"].append("汇总生成(答案 + 来源) → 分发与留档")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({k: v for k, v in state.items() if k != "log"}, ensure_ascii=False) + "\n")
    return state


def run_regression(chunks, api=False):
    print("=== 第15—19章 × 四条验收问题回归矩阵 ===")
    print("章 | Q1 截止日期 | Q2 分散两段 | Q3 实时日程 | Q4 写入提醒")
    for ch, fn in [
        (15, lambda q: stage15_naive(q, chunks, api)),
        (16, lambda q: stage16_rag(q, chunks, api)),
        (17, lambda q: stage17_vector(q, chunks)),
        (18, lambda q: stage18_agent(q, chunks)),
        (19, lambda q: stage19_workflow(q, chunks)),
    ]:
        cells = []
        for _, q in ACCEPTANCE_QUESTIONS:
            r = fn(q)
            ans = r["answer"]
            ok = ("2026-12-20" in ans if q.startswith("我的项目A的截止日期")
                  else "交付物并核对验收标准" in ans if q.startswith("上次例会")
                  else "资料中没有" in ans or "2026-12-23" in ans if q.startswith("我下周三")
                  else "待人工确认" in ans or "需人工确认" in ans)
            if q.startswith("我下周三") and ch == 15:
                mark = "△"          # 离线占位回答器不编造，真实大模型仍可能编造
            elif "提醒" in q and ch == 15:
                mark = "△"          # 无工具执行能力
            else:
                mark = "✓" if ok else "✗"
            cells.append(f"{mark} {ans[:22]}")
        print(f"Ch{ch} | " + " | ".join(cells))
    print("\n注：Ch15 离线占位回答器不会编造，故 Q3 记 △；真实大模型直接塞全文时仍可能顺口编造。")
    print("    Q4 在 Ch18/Ch19 均需人工确认，确认后 create_todo 才真正写入。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", action="store_true", help="调用真实 OpenAI 兼容 API（需 OPENAI_API_KEY）")
    ap.add_argument("--debug", action="store_true", help="打印逐步执行细节")
    args = ap.parse_args()
    chunks = load_chunks(PROFILE_DIR)
    print(f"已加载 {len(chunks)} 个文本块：{', '.join(c['chunk_id'] for c in chunks)}")
    run_regression(chunks, args.api)
    if args.debug:
        print("\n=== Ch19 完整状态示例（Q4，人工确认前）===")
        print(json.dumps(stage19_workflow(ACCEPTANCE_QUESTIONS[3][1], chunks),
                         ensure_ascii=False, indent=2))
        print("\n=== Ch19 人工确认后 ===")
        print(json.dumps(stage19_workflow(ACCEPTANCE_QUESTIONS[3][1], chunks, confirm=True),
                         ensure_ascii=False, indent=2))
        print("\n=== Ch17 索引后端与元数据 ===")
        print(json.dumps(stage17_vector("项目A的截止日期", chunks, use_faiss=True),
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
