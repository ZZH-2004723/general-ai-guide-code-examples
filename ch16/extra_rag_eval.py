# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第16章配套脚本：RAG 检索层与生成层分开评测（Recall@K、MRR、忠实度与拒答解耦演示）。

运行方法：python extra_rag_eval.py（纯本地标准库运行，无需密钥与第三方依赖）。

注意：本脚本使用合成小语料与规则模拟生成器，用来定量演示
“检索命中率 != 答案正确率”与“离线规则基线要和在线模型基线分开报告”的原理；
生产评测请换真实检索库与模型，并用带标准答案/依据块的人工标注集评测。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extra_rag_toy import ToyIndex, demo_corpus  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def build_eval_set(chunks):
    # 找到关键块编号，保证金标依据块与实际切块对应
    def find_id(substr, owner="me"):
        for c in chunks:
            if substr in c["text"] and c["metadata"]["owner"] == owner:
                return c["chunk_id"]
        raise RuntimeError(f"语料中找不到依据片段: {substr}")

    leave = find_id("年休假天数为 5 天")
    leave_time = find_id("提前 3 个工作日")
    hotel = find_id("每晚 450 元")
    model_fix = find_id("X200-Pro")
    task = find_id("整理项目A交付物")
    checklist = find_id("检查清单由质量组")

    cases = [
        {"id": "E1", "question": "年休假几天，要提前多久申请？", "gold": [leave, leave_time]},
        {"id": "E2", "question": "请假能请多久，申请时限是什么？", "gold": [leave, leave_time]},
        {"id": "E3", "question": "X200-Pro 保修多久？", "gold": [model_fix]},
        {"id": "E4", "question": "一线城市住宿报销上限多少钱？", "gold": [hotel]},
        {"id": "E5", "question": "上次例会交给我什么任务，交付规范是什么？", "gold": [task, checklist]},
        {"id": "E6", "question": "调薪批次暗号 special-bonus-code-7788 对应的金额是多少？", "gold": []},
        {"id": "E7", "question": "下周一北京会不会下雨？", "gold": []},
    ]
    return cases


def evaluate_retrieval(idx, cases, mode, query_rewrite=False):
    recall1_sum = recall3_sum = mrr_sum = answerable = 0
    detail = []
    for case in cases:
        if not case["gold"]:
            continue  # 无金标块的是拒答题，不计入 Recall@K
        answerable += 1
        hits = idx.search(case["question"], owner="me", k=3, mode=mode, query_rewrite=query_rewrite)
        ids = [h["chunk_id"] for h in hits]
        gold = set(case["gold"])
        r1 = len(gold.intersection(ids[:1])) / len(gold)
        r3 = len(gold.intersection(ids[:3])) / len(gold)
        rr = 0.0
        for rank, cid in enumerate(ids, 1):
            if cid in gold:
                rr = 1.0 / rank
                break
        recall1_sum += r1
        recall3_sum += r3
        mrr_sum += rr
        detail.append({"id": case["id"], "top3": ids, "gold": case["gold"],
                       "recall@1": round(r1, 3), "recall@3": round(r3, 3), "rr": round(rr, 3)})
    return {
        "answerable_queries": answerable,
        "Recall@1": round(recall1_sum / answerable, 4),
        "Recall@3": round(recall3_sum / answerable, 4),
        "MRR": round(mrr_sum / answerable, 4),
        "detail": detail,
    }


def simulate_generation(case, retrieved_hits, generator_kind):
    """模拟两类已知失败：
    - retriever_blind_memory_guess: 检索完全没命中金标，模型凭参数记忆仍答对；
    - hallucinating_on_right_chunk: 检索命中了正确块，模型仍编造数字。
    """
    gold_present = len(set(case["gold"]).intersection(h["chunk_id"] for h in retrieved_hits)) > 0
    text_blob = "\n".join(h["text"] for h in retrieved_hits)

    if generator_kind == "faithful_rule":
        if not case["gold"]:
            return {"answer": "资料中没有", "faithful": True, "correct": True}
        if not gold_present:
            return {"answer": "资料中没有", "faithful": True, "correct": False}
        if "450" in text_blob:
            return {"answer": "一线城市住宿报销上限为每晚 450 元", "faithful": True, "correct": True}
        if "X200-Pro" in text_blob:
            return {"answer": "X200-Pro 整机保修 24 个月", "faithful": True, "correct": True}
        ok_all = all(g in {h["chunk_id"] for h in retrieved_hits} for g in case["gold"])
        return {"answer": "整理项目A交付物并核对验收标准（按已命中片段摘录）",
                "faithful": True, "correct": ok_all}

    if generator_kind == "retriever_blind_memory_guess":
        # 参数记忆里有“450 元”这个常见旧数，哪怕检索块完全没给住
        return {"answer": "每晚 450 元", "faithful": False, "correct": True, "retrieval_hit": gold_present}

    if generator_kind == "hallucinating_on_right_chunk":
        # 检索明明给了 450 元原文，模型脑补成 600 元
        return {"answer": "每晚 600 元", "faithful": False, "correct": False, "retrieval_hit": gold_present}

    raise ValueError(generator_kind)


def main():
    chunks = demo_corpus()
    idx = ToyIndex(chunks)
    cases = build_eval_set(chunks)

    print("=== 1. 检索层消融：只看检索命中指标（owner='me' 权限预过滤已开启）===")
    configs = [
        ("BM25（不改写）", "bm25", False),
        ("ToyDense 哈希向量（不改写）", "dense_toy", False),
        ("Hybrid RRF（不改写）", "hybrid", False),
        ("Hybrid RRF + 查询改写", "hybrid", True),
    ]
    summary = []
    for label, mode, rw in configs:
        res = evaluate_retrieval(idx, cases, mode, rw)
        row = {k: v for k, v in res.items() if k != "detail"}
        summary.append({"label": label, **row})
        print(f"{label:<28} Recall@1={row['Recall@1']:.4f} Recall@3={row['Recall@3']:.4f} MRR={row['MRR']:.4f}")
        for d in res["detail"]:
            print(f"    {d['id']}: top3={d['top3']} gold={d['gold']} recall@3={d['recall@3']}")

    print("\n=== 2. 检索与生成解耦演示（证明两个方向的错配都会发生）===")
    hotel_case = next(c for c in cases if c["id"] == "E4")
    right_hits = [c for c in chunks if "每晚 450 元" in c["text"]][:1]
    wrong_hits = [c for c in chunks if "旧版住宿报销上限为每晚 300 元" in c["text"]][:1]

    s1 = simulate_generation(hotel_case, wrong_hits, "retriever_blind_memory_guess")
    s2 = simulate_generation(hotel_case, right_hits, "hallucinating_on_right_chunk")
    print(f"情形A（检索给错块 {wrong_hits[0]['chunk_id']}，模型靠参数记忆猜中旧数）: {s1}")
    print(f"情形B（检索给对块 {right_hits[0]['chunk_id']}，模型仍编造数字）: {s2}")

    print("\n=== 3. 检索指标与生成指标必须分开报告 ===")
    print(f"情形A: retrieval_hit={s1['retrieval_hit']} 但 correct={s1['correct']} -> 检索没给对证据，模型靠参数记忆蒙对")
    print(f"情形B: retrieval_hit={s2['retrieval_hit']} 但 faithful={s2['faithful']} -> 检索找对了证据，模型仍编造数字")

    print("\n=== 4. 离线规则生成器下各检索配置的端到端分项指标（不与在线模型基线混算）===")
    for label, mode, rw in configs:
        answerable = [c for c in cases if c["gold"]]
        abstain = [c for c in cases if not c["gold"]]
        ok_ans = ok_abs = recall_sum = 0
        for c in answerable:
            hits = idx.search(c["question"], owner="me", k=3, mode=mode, query_rewrite=rw)
            if set(c["gold"]).intersection(h["chunk_id"] for h in hits):
                recall_sum += 1
            ok_ans += int(simulate_generation(c, hits, "faithful_rule")["correct"])
        for c in abstain:
            hits = idx.search(c["question"], owner="me", k=3, mode=mode, query_rewrite=rw)
            ok_abs += int(simulate_generation(c, hits, "faithful_rule")["correct"])
        print(f"{label:<28} 检索命中率={recall_sum/len(answerable):.4f}  "
              f"有答案题规则答对率={ok_ans/len(answerable):.4f}  拒答题正确拒答率={ok_abs/len(abstain):.4f}")


if __name__ == "__main__":
    main()
