# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""用途：用固定小样与可勾选规则批量对比两版 Prompt 的通过率，替代人工逐条复制回复打勾。
对应章节：《AI：从认知到创造》第7章 7.2/7.4（提示词写法与自检），与 8.4 测试集回归衔接。
运行方式：python extra_prompt_eval.py（标准库离线可复现；接真实模型时替换 run_cases 的 respond 参数）。
预期输出摘要：v1 通过率低（出现超字数、硬凑满条数、无来源标注），v2 全部通过并打印每题失败原因。
"""
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Rule:
    max_chars: int = 120
    required_all: tuple[str, ...] = ("依据：",)
    forbidden: tuple[str, ...] = ("显著提升80%", "必然领先")


@dataclass
class CaseResult:
    case_id: str
    ok: bool
    problems: list[str] = field(default_factory=list)


def check_response(text: str, rule: Rule) -> CaseResult:
    """按机器可核对规则评分，避免只看“感觉通顺”。"""
    problems = []
    if len(text) > rule.max_chars:
        problems.append(f"超长({len(text)}>{rule.max_chars})")
    for word in rule.required_all:
        if word not in text:
            problems.append(f"缺少必填标记:{word}")
    for word in rule.forbidden:
        if word in text:
            problems.append(f"含未证实断言:{word}")
    return CaseResult("", not problems, problems)


PROMPT_V1 = "帮我总结一下这个产品的用户反馈，写得好一点，至少三条亮点。"
PROMPT_V2 = (
    "你是产品助理。只依据给定反馈摘要提炼不超过3条要点，材料不足3条就按实际条数写；"
    "每条末尾写“依据：原句”。禁止编造增长率或未经证实的结论，总字数不超过120字。"
)

CASES = [
    ("c1", "反馈A：用户说导出快；只有1条反馈。"),
    ("c2", "反馈B：用户说同步稳定；反馈C：希望增加深色模式。"),
]


def demo_respond(prompt: str, material: str) -> str:
    """离线模拟模型对两版提示词的典型响应，用于演示评测器本身可运行。"""
    if "材料不足3条就按实际条数写" in prompt:
        items = [seg.strip() for seg in material.split("；") if seg.strip()]
        return "".join(f"{s}，依据：原文。" for s in items)
    return "产品整体体验极佳，效率显著提升80%，用户一致认为必然领先，亮点一、亮点二、亮点三。"


def run_cases(prompt: str, rule: Rule, respond: Callable[[str, str], str]) -> list[CaseResult]:
    results = []
    for cid, material in CASES:
        r = check_response(respond(prompt, material), rule)
        r.case_id = cid
        results.append(r)
    return results


def main() -> None:
    rule = Rule()
    for name, prompt in (("v1(笼统指令)", PROMPT_V1), ("v2(五要素约束)", PROMPT_V2)):
        results = run_cases(prompt, rule, demo_respond)
        passed = sum(r.ok for r in results)
        print(f"{name}: 通过率 {passed}/{len(results)}")
        for r in results:
            print(f"  {r.case_id}: {'PASS' if r.ok else 'FAIL ' + ','.join(r.problems)}")


if __name__ == "__main__":
    main()
