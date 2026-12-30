# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""用途：对个人提示词模板库做字段完整性、占位符、防凑数规则与版本记录的自动体检和变量替换。
对应章节：《AI：从认知到创造》第9章 9.2/9.4（个人模板库建设与团队规范）。
运行方式：python extra_template_lint.py（标准库离线运行）。
预期输出摘要：合格模板 0 个问题并成功渲染；问题模板报出缺迭代记录、硬凑条数、未填变量等具体问题。
"""
import re
from dataclasses import dataclass, field

PLACEHOLDER_RE = re.compile(r"<([^<>]+)>")


@dataclass
class TemplateSpec:
    name: str
    usage: str
    body: str
    examples: str = ""
    versions: list[dict] = field(default_factory=list)


def lint_template(spec: TemplateSpec) -> list[str]:
    issues = []
    for label, value in (("用途", spec.usage), ("正文", spec.body), ("示例", spec.examples)):
        if not value.strip():
            issues.append(f"缺少{label}字段")
    placeholders = set(PLACEHOLDER_RE.findall(spec.body))
    if not placeholders:
        issues.append("正文未声明任何占位符")
    if "必须给满" in spec.body or "至少凑满" in spec.body:
        issues.append("含硬凑条数表述，材料不足时易诱发编造")
    if not any(v.get("model") and v.get("date") and v.get("test_result") for v in spec.versions):
        issues.append("迭代记录缺少模型、日期或测试结果")
    return issues


def render_template(body: str, variables: dict[str, str]) -> tuple[str, list[str]]:
    text = body
    for key, value in variables.items():
        text = text.replace(f"<{key}>", value)
    missing = sorted(set(PLACEHOLDER_RE.findall(text)))
    return text, missing


GOOD = TemplateSpec(
    name="要点提取（运营岗）",
    usage="从活动复盘原文提取要点，材料不足按实列",
    body="只依据<原文材料>提取要点，最多<条数上限>条，不足按实际写并标依据：",
    examples="输入3条复盘记录，输出3条带来源的要点",
    versions=[{"v": "v1.1", "model": "demo-model", "date": "2026-12-29", "test_result": "10/10"}],
)
BAD = TemplateSpec(
    name="亮点提取旧稿",
    usage="提取产品亮点",
    body="把<原文材料>写出至少3条亮点，必须给满条数。",
)

if __name__ == "__main__":
    for spec in (GOOD, BAD):
        print(f"模板《{spec.name}》体检问题：{lint_template(spec)}")
    out, missing = render_template(GOOD.body, {"原文材料": "活动到场80人，满意度较高。"})
    print("部分填参后仍缺的变量：", missing)
    out, missing = render_template(GOOD.body, {"原文材料": "活动到场80人。", "条数上限": "5"})
    print("完整渲染结果：", out, "| 剩余未填：", missing)
