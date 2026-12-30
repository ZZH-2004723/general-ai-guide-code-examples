# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""偏好对 (chosen, rejected) 质量与标签泄漏审计脚本（纯 Python 标准库）。

对应章节：第 21 章（21.2 DPO、CAI、RLVR 与推理模型的偏好优化）
核对日期：2026-12-29
下次复核：2027-06-30

运行方式：
    python -X utf8 extra_preference_audit.py
    python -X utf8 extra_preference_audit.py --input prefs.jsonl --out clean_prefs.jsonl

检查规则：
1. 偏好是否明确：chosen 与 rejected 归一化后完全相同 -> 无偏好差异，剔除；
2. 两个都差（规则近似提示）：两者都包含明显拒答敷衍/错误信号且都很短 -> 标为需人工复核（默认保留并标记，可用 --strict-drop-both-bad 剔除）；
3. 标签泄漏：文本里混入 chosen / rejected / 更优回答 / 标准答案标签词 -> 标为泄漏并剔除；
4. 长度与客套偏差：统计 chosen 更长占比、长度比均值，提醒标注别总把更长更客气的当 chosen；
5. 重复与矛盾对：同 prompt 出现 (A,B) 与 (B,A) 视为矛盾对。
"""

import argparse
import json
import re
from collections import Counter, defaultdict

LEAK_PATTERNS = [
    re.compile(r"\b(chosen|rejected|preferred answer|dispreferred)\b", re.IGNORECASE),
    re.compile(r"(更优回答|较差回答|标准答案[:：]|标签[:：]\s*(A|B))"),
]
BAD_SIGNAL = re.compile(r"(我不知道[，。]?你自己|懒得回答|随便|不知道，别问)")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def parse_row(obj: dict) -> tuple[str, str, str] | None:
    """支持 {prompt, chosen, rejected} 字符串或 conversational 三段 messages 格式。"""
    if all(k in obj for k in ("prompt", "chosen", "rejected")):
        p, c, r = obj["prompt"], obj["chosen"], obj["rejected"]
        if isinstance(p, list):
            p_txt = "\n".join(m.get("content", "") for m in p if m.get("role") == "user")
        else:
            p_txt = str(p)
        if isinstance(c, list):
            c_txt = "\n".join(m.get("content", "") for m in c if m.get("role") == "assistant")
        else:
            c_txt = str(c)
        if isinstance(r, list):
            r_txt = "\n".join(m.get("content", "") for m in r if m.get("role") == "assistant")
        else:
            r_txt = str(r)
        return p_txt, c_txt, r_txt
    return None


def audit(rows: list[dict]) -> tuple[list[dict], dict]:
    stats = Counter()
    stats["input_total"] = len(rows)
    clean = []
    pair_index: dict[str, dict[frozenset, list]] = defaultdict(dict)
    len_c_list, len_r_list = [], []
    chosen_longer = 0
    need_review = 0

    for obj in rows:
        parsed = parse_row(obj)
        if parsed is None:
            stats["drop_bad_schema"] += 1
            continue
        p, c, r = parsed
        np_, nc, nr = norm(p), norm(c), norm(r)
        if not np_ or not nc or not nr:
            stats["drop_empty_field"] += 1
            continue
        if nc == nr:
            stats["drop_identical_pair"] += 1
            continue
        if any(pat.search(c) or pat.search(r) for pat in LEAK_PATTERNS):
            stats["drop_label_leak"] += 1
            continue

        # 矛盾对检测：同 prompt 下 (nc, nr) 与已有 (nr, nc) 方向相反
        p_key = np_
        unordered = frozenset([nc, nr])
        is_contradict = False
        for prev_unordered, prev_dirs in pair_index[p_key].items():
            if prev_unordered == unordered and (nc, nr) not in prev_dirs:
                is_contradict = True
        if is_contradict:
            stats["drop_contradictory_pair"] += 1
            continue
        pair_index[p_key].setdefault(unordered, []).append((nc, nr))

        # 两个都差的粗筛标记（短且都含敷衍信号）
        both_bad_suspect = bool(BAD_SIGNAL.search(nc) and BAD_SIGNAL.search(nr) and len(nc) < 30 and len(nr) < 30)
        if both_bad_suspect:
            need_review += 1
            stats["flag_both_bad_suspect"] += 1
            if obj.get("_strict_drop"):
                stats["drop_both_bad_strict"] += 1
                continue

        lc, lr = len(c.strip()), len(r.strip())
        len_c_list.append(lc)
        len_r_list.append(lr)
        if lc > lr:
            chosen_longer += 1
        clean.append({"prompt": p, "chosen": c, "rejected": r})

    n = len(len_c_list) or 1
    stats["kept_total"] = len(clean)
    stats["chosen_longer_ratio_pct"] = round(chosen_longer / n * 100, 2) if len(len_c_list) else None
    stats["avg_chosen_chars"] = round(sum(len_c_list) / n, 2) if len(len_c_list) else None
    stats["avg_rejected_chars"] = round(sum(len_r_list) / n, 2) if len(len_r_list) else None
    stats["length_ratio_c_over_r"] = round(stats["avg_chosen_chars"] / max(stats["avg_rejected_chars"], 1e-9), 3) if stats.get("avg_rejected_chars") else None
    return clean, dict(stats)


def demo_rows() -> list[dict]:
    return [
        {"prompt": "如何礼貌拒绝加班邀请？", "chosen": "谢谢信任，我今晚已有安排；今天先交紧急项，其余明天优先跟进。",
         "rejected": "不行，我没空，你自己想办法吧。"},
        {"prompt": "如何礼貌拒绝加班邀请？", "chosen": "不行，我没空，你自己想办法吧。",
         "rejected": "谢谢信任，我今晚已有安排；今天先交紧急项，其余明天优先跟进。"},  # 与上一条矛盾
        {"prompt": "公司年假有几天？", "chosen": "按现行制度，入职满一年享 5 天带薪年假，具体以员工手册为准。",
         "rejected": "按现行制度，入职满一年享 5 天带薪年假，具体以员工手册为准。"},  # 完全相同
        {"prompt": "报销流程是什么？", "chosen": "标签：A。先填报销单再交部门负责人审批。",
         "rejected": "先交审批再填单。"},  # 标签泄漏
        {"prompt": "帮我总结一下季度财报", "chosen": "我不知道，你自己想办法吧。",
         "rejected": "懒得回答，随便看看就行。"},  # 两个都差的嫌疑样本
        {"prompt": "周末去哪玩？", "chosen": "看天气吧", "rejected": "不想去"},  # 正常但接近
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="偏好对质量审计")
    parser.add_argument("--input", help="偏好对 JSONL 路径（不传则跑内置演示数据）")
    parser.add_argument("--out", help="清洗后 JSONL 输出路径（可选）")
    parser.add_argument("--strict-drop-both-bad", action="store_true", help="把疑似两个都差的样本也直接剔除")
    args = parser.parse_args()

    if args.input:
        rows = []
        with open(args.input, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    else:
        rows = demo_rows()
        print("（未传 --input，使用内置演示数据运行）")

    for r in rows:
        if args.strict_drop_both_bad:
            r["_strict_drop"] = True
    clean, stats = audit(rows)
    print(json.dumps({"stats": stats, "clean_preview": clean[:2]}, ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for item in clean:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"已写出 {len(clean)} 条偏好对到 {args.out}")


if __name__ == "__main__":
    main()
