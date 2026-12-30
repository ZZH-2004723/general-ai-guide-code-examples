# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""SFT 数据清洗、隐私脱敏、去污染与格式校验脚本（纯 Python 标准库）。

对应章节：第 20 章（20.2 微调数据：格式、来源与质量）
核对日期：2026-12-29
下次复核：2027-06-30

运行方式（不带参数时跑内置样例自检并输出统计）：
    python -X utf8 extra_sft_data_clean.py
    python -X utf8 extra_sft_data_clean.py --input raw.jsonl --eval eval.jsonl --out clean.jsonl --report report.json

功能：
1. 兼容 Alpaca 三字段（instruction/input/output）与 messages 角色对话格式；
2. 正则脱敏：手机号、身份证号、邮箱、16~19 位银行卡号（数据分级与敏感数据出域规则见 6.5 节）；
3. 归一化精确去重 + 与验题集/留出验证集的字符 3-gram Jaccard 去污染（防评测泄漏）；
4. 质量过滤：空回答、答案照抄问题（prompt 复述）、长度异常、冲突标签提示。
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict

PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ID_CARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
BANK_CARD_RE = re.compile(r"(?<!\d)\d{16,19}(?!\d)")


def mask_pii(text: str) -> tuple[str, int]:
    count = 0

    def repl(match: re.Match) -> str:
        nonlocal count
        count += 1
        return "[已脱敏]"

    # 先身份证号再手机号/银行卡，避免子串被替换干扰
    for pat in (ID_CARD_RE, PHONE_RE, EMAIL_RE, BANK_CARD_RE):
        text = pat.sub(repl, text)
    return text, count


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def char_ngrams(text: str, n: int = 3) -> set[str]:
    s = re.sub(r"\s+", "", text)
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def extract_fields(obj: dict) -> tuple[str, str, str] | None:
    """统一抽取为 (instruction_with_input, prompt_only, output)；无法识别返回 None。"""
    if "messages" in obj and isinstance(obj["messages"], list):
        msgs = obj["messages"]
        roles = [m.get("role") for m in msgs]
        if roles and roles[-1] == "assistant" and "user" in roles:
            out = msgs[-1].get("content", "")
            user_turns = [m.get("content", "") for m in msgs if m.get("role") == "user"]
            prompt_text = "\n".join(user_turns)
            return prompt_text, prompt_text, str(out)
        return None
    ins = obj.get("instruction")
    out = obj.get("output")
    if isinstance(ins, str) and isinstance(out, str):
        inp = obj.get("input") or ""
        full_prompt = ins if not inp else f"{ins}\n{inp}"
        return full_prompt, full_prompt, out
    return None


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path} 第 {lineno} 行不是合法 JSON: {e}") from e
    return rows


def clean_dataset(rows: list[dict], eval_prompts: list[str], ngram_threshold: float = 0.75) -> tuple[list[dict], dict]:
    stats = Counter()
    stats["input_total"] = len(rows)
    kept: list[dict] = []
    seen_hashes: set[str] = set()
    prompt_answers: dict[str, str] = defaultdict(list)
    eval_norm_set = {normalize(p) for p in eval_prompts if p.strip()}
    eval_grams = [char_ngrams(p, 3) for p in eval_prompts if p.strip()]

    for idx, raw in enumerate(rows):
        fields = extract_fields(raw)
        if fields is None:
            stats["drop_bad_schema"] += 1
            continue
        full_prompt, prompt_only, output = fields
        if not output.strip():
            stats["drop_empty_output"] += 1
            continue
        # 隐私脱敏（若材料带身份证/手机号等先替换）
        full_prompt, p_cnt = mask_pii(full_prompt)
        output, o_cnt = mask_pii(output)
        stats["pii_masked_items"] += (1 if (p_cnt + o_cnt) > 0 else 0)
        stats["pii_masked_occurrences"] += (p_cnt + o_cnt)

        norm_q, norm_a = normalize(full_prompt), normalize(output)
        if norm_a == norm_q or (len(norm_a) >= 20 and norm_a in norm_q):
            stats["drop_prompt_echo"] += 1
            continue

        digest = hashlib.sha256((norm_q + "\n" + norm_a).encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            stats["drop_exact_duplicate"] += 1
            continue

        # 去污染：与验证/测试题做精确与 n-gram 近重复检测
        q_grams = char_ngrams(full_prompt, 3)
        contaminated = norm_q in eval_norm_set or any(jaccard(q_grams, eg) >= ngram_threshold for eg in eval_grams)
        if contaminated:
            stats["drop_eval_contamination"] += 1
            continue

        seen_hashes.add(digest)
        prompt_answers[norm_q].append((idx, norm_a))
        kept.append({"instruction_input": full_prompt, "output": output, "_norm_q": norm_q, "_norm_a": norm_a})

    # 冲突标签：同一归一化问题对应多个不同输出，仅保留首条并记入统计（正式数据应由人工裁定标准答案）
    filtered_kept = []
    emitted_prompts: set[str] = set()
    for item in kept:
        nq = item["_norm_q"]
        if len(set(a for _, a in prompt_answers[nq])) > 1:
            stats["conflict_variant_entries"] += 1
            if nq in emitted_prompts:
                stats["drop_conflicting_duplicate_prompt"] += 1
                continue
        emitted_prompts.add(nq)
        filtered_kept.append({"instruction_input": item["instruction_input"], "output": item["output"]})

    conflict_unique_prompts = sum(1 for nq, vals in prompt_answers.items() if len({a for _, a in vals}) > 1)
    stats["conflict_unique_prompts"] = conflict_unique_prompts
    stats["kept_total"] = len(filtered_kept)
    return filtered_kept, dict(stats)


def demo_data() -> tuple[list[dict], list[str]]:
    rows = [
        {"instruction": "提取发票中的金额与日期", "input": "发票：开票日期 2026-03-12，价税合计 ¥1280.00。",
         "output": "金额：1280 元；日期：2026-03-12。"},
        {"instruction": "提取发票中的金额与日期", "input": "电子发票：日期 2026-03-15，含税金额 ¥560.00。",
         "output": "金额：560 元；日期：2026-03-15。"},
        # 重复样本
        {"instruction": "提取发票中的金额与日期  ", "input": "发票：开票日期 2026-03-12，价税合计 ¥1280.00",
         "output": "金额：1280 元；日期：2026-03-12。"},
        # 含手机号与身份证号的敏感样本
        {"instruction": "整理客户联系记录", "input": "联系人张三，电话 13812345678，身份证 110101199003078899，邮箱 zhangsan@example.com",
         "output": "客户张三，电话 13812345678，已通过身份核验。"},
        # 答案复述 prompt 的坏样本
        {"instruction": "总结这段话", "input": "公司季度营收同比增长百分之十五，主要来自企业服务业务。",
         "output": "总结这段话\n公司季度营收同比增长百分之十五，主要来自企业服务业务。"},
        # 空输出
        {"instruction": "写摘要", "input": "一段会议记录", "output": "   "},
        # 格式不识别
        {"bad_field": "test"},
        # 与验题集高度重合的污染样本（只差末尾语气词）
        {"instruction": "公司差旅住宿报销上限是多少元一晚", "input": "", "output": "一线城市 500 元一晚，二线城市 350 元一晚。"},
        # 冲突标签样本两条
        {"instruction": "售后保修期多久", "input": "型号 X200", "output": "整机保修一年。"},
        {"instruction": "售后保修期多久", "input": "型号 X200", "output": "整机保修三年，部件两年。"},
    ]
    eval_prompts = ["公司差旅住宿报销上限是多少元一晚呢"]
    return rows, eval_prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT 数据脱敏、去重、去污染与质量过滤")
    parser.add_argument("--input", help="输入 JSONL 文件路径（不传则使用内置演示数据）")
    parser.add_argument("--eval", help="验题集/留出集 JSONL 路径（含 instruction 或 messages）")
    parser.add_argument("--out", help="清洗后 JSONL 输出路径（可选）")
    parser.add_argument("--report", help="统计报告 JSON 输出路径（可选）")
    parser.add_argument("--threshold", type=float, default=0.75, help="3-gram Jaccard 污染判定阈值，默认 0.75")
    args = parser.parse_args()

    if args.input:
        rows = load_jsonl(args.input)
        eval_prompts = []
        if args.eval:
            for item in load_jsonl(args.eval):
                f = extract_fields(item)
                if f:
                    eval_prompts.append(f[0])
    else:
        rows, eval_prompts = demo_data()
        print("（未传 --input，使用内置演示数据运行）")

    kept, stats = clean_dataset(rows, eval_prompts, args.threshold)
    report = {"stats": stats, "sample_kept": kept[:3]}
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for item in kept:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"已写出 {len(kept)} 条清洗样本到 {args.out}")
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
