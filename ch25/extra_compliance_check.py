# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第25章配套：本地合规自查与公平预警辅助脚本（非法律意见）。

功能：
1. 保留原书 bias_check（绝对差 + 比值双口径公平预警），并计算两组通过率的 Wilson 95% 置信区间，
   直观展示“比例差异显著与否受样本量制约”。
2. 按场景特征生成适用法规与内控核对清单，法规名称、文号与施行日期对齐书稿附录附表一（核对日期 2026-12-29）。

依赖：仅 Python 3.8+ 标准库，完全离线运行，不上传任何输入。
运行方式：python extra_compliance_check.py
核验状态：已于 2026-12-29 在 Python 3.12.14（Windows，仅标准库）实跑通过。
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Tuple

# 法规速查元数据（与附录附表一一致；官方链接供人工核对现行文本）
LAWS = {
    "pipl": {
        "name": "《个人信息保护法》",
        "effective": "2021-11-01",
        "url": "https://www.gov.cn/",
        "note": "检索《个人信息保护法》；第24条自动化决策说明与拒绝纯自动化重大决定、第57条泄露补救与通知",
    },
    "deep_synthesis": {
        "name": "《互联网信息服务深度合成管理规定》",
        "effective": "2023-01-10",
        "url": "https://www.cac.gov.cn/2022-12/11/c_1672221949318230.htm",
        "note": "适用于向互联网提供深度合成信息服务的主体；纯个人离线使用不以此适用前提论",
    },
    "genai_interim": {
        "name": "《生成式人工智能服务管理暂行办法》",
        "effective": "2023-08-15",
        "url": "https://www.cac.gov.cn/2023-07/13/c_1690898327029107.htm",
        "note": "向境内公众提供生成式AI服务；内部自用研发等未向境内公众提供的情形按条文豁免口径判断",
    },
    "labeling": {
        "name": "《人工智能生成合成内容标识办法》",
        "effective": "2025-09-01",
        "doc_no": "国信办通字〔2025〕2号",
        "url": "https://www.gov.cn/zhengce/zhengceku/202503/content_7014286.htm",
        "note": "显式标识+文件元数据隐式标识；数字水印为鼓励项；公开发布主动声明；不得恶意删除篡改伪造隐匿",
    },
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """二项比例 Wilson score 置信区间（纯标准库）。"""
    if n <= 0:
        raise ValueError("样本量 n 必须为正整数")
    if not 0 <= k <= n:
        raise ValueError("成功数 k 须在 [0, n] 内")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bias_check(pass_rate_group_a, pass_rate_group_b, diff_threshold=0.20, ratio_floor=0.80):
    """原书公平预警函数：阈值只是内部/经验预警线，不是法律定罪线或免责依据。"""
    a, b = pass_rate_group_a, pass_rate_group_b
    diff = abs(a - b)
    ratio = min(a, b) / max(a, b) if max(a, b) > 0 else 1.0
    if ratio < ratio_floor or diff > diff_threshold:
        return (
            f"通过率差异预警：两组通过率 {a:.0%} 与 {b:.0%}，"
            f"绝对差 {diff:.0%}（预警线 {diff_threshold:.0%}），"
            f"相对比值 {ratio:.2f}（经验参考线 {ratio_floor:.2f}），请人工复核"
        )
    return (
        f"未触发预警：两组通过率 {a:.0%} 与 {b:.0%}，绝对差 {diff:.0%}，"
        f"相对比值 {ratio:.2f}，仍须结合样本量复核"
    )


def check_scenario(profile: Dict) -> List[str]:
    """按场景开关输出适用的核对项与当前缺口（纯规则映射，供自查而非定性）。"""
    findings: List[str] = []
    name = profile.get("name", "未命名场景")
    findings.append(f"场景「{name}」自查结果：")

    # 1. 数据分级与外发边界（附录附表二 阶段一）
    data_level = profile.get("data_level", "公开")  # 公开 / 内部 / 机密 / 绝密
    if data_level in ("机密", "绝密") and profile.get("uses_public_api") and not profile.get("dpa_signed"):
        findings.append(f"- [缺口] 数据级别为「{data_level}」，发往公有云 API 但未确认签订数据处理协议（DPA）与脱敏措施。")
    else:
        findings.append(f"- [已核对] 数据分级「{data_level}」与外发边界配置。")

    # 2. 个人信息与自动化决策权利（个保法 24、44-47 条）
    if profile.get("handles_personal_info"):
        if profile.get("automated_major_decision"):
            ok = profile.get("explain_channel") and profile.get("human_review_entry")
            findings.append(
                "- [已核对] 涉及对个人权益有重大影响的自动化决策，已配置要求说明与人工复核渠道（个保法第24条）。"
                if ok else
                "- [缺口] 涉及重大权益自动化决策，但缺少要求说明或人工复核入口（个保法第24条）。"
            )
        findings.append("- [提示] 核实查阅、复制、更正、补充、删除与撤回同意的受理流程（个保法第15、44—47条）。")

    # 3. 生成合成内容标识（标识办法 2025-09-01）
    if profile.get("provides_genai_service") or profile.get("public_publish"):
        if profile.get("explicit_label") and profile.get("metadata_label"):
            findings.append("- [已核对] 显式标识与文件元数据隐式标识均已配置（数字水印按鼓励项自愿叠加）。")
        else:
            findings.append("- [缺口] 缺少显式标识或元数据隐式标识，对照《人工智能生成合成内容标识办法》第4—5条补齐。")
        if profile.get("public_publish") and not profile.get("user_declaration_entry"):
            findings.append("- [提示] 涉及用户公开发布，应提供主动声明与平台标识功能入口（第10条）。")

    # 4. 高风险不可逆动作与申诉
    if profile.get("high_risk_irreversible"):
        findings.append(
            "- [已核对] 不可逆/高风险动作已设代码层人工确认闸门（附录附表二）。"
            if profile.get("human_gate") else
            "- [缺口] 存在转账/删除/对外发送等不可逆动作，但未设人工二次确认（附录附表二）。"
        )

    # 5. 列出该场景适用的法规速查链接，便于核对现行原文
    applicable = []
    if profile.get("handles_personal_info") or profile.get("automated_major_decision"):
        applicable.append("pipl")
    if profile.get("provides_genai_service") and profile.get("public_service_in_china"):
        applicable.append("genai_interim")
    if profile.get("deep_synthesis_internet"):
        applicable.append("deep_synthesis")
    if profile.get("provides_genai_service") or profile.get("public_publish"):
        applicable.append("labeling")
    for key in applicable:
        law = LAWS[key]
        findings.append(f"- [法规依据] {law['name']}（{law['effective']} 施行）{law['url']} —— {law['note']}")
    return findings


def main() -> None:
    print("=== 1. 公平预警 + Wilson 95% 置信区间（展示小样本噪声） ===")
    for ga, gb, ka, na, kb, nb in [
        (0.72, 0.45, 72, 100, 45, 100),
        (0.30, 0.20, 3, 10, 2, 10),
        (0.50, 0.46, 50, 100, 46, 100),
    ]:
        print(bias_check(ga, gb))
        lo_a, hi_a = wilson_ci(ka, na)
        lo_b, hi_b = wilson_ci(kb, nb)
        print(f"  样本口径 A {ka}/{na} 95%CI [{lo_a:.3f}, {hi_a:.3f}]；B {kb}/{nb} 95%CI [{lo_b:.3f}, {hi_b:.3f}]")

    scenarios = [
        {
            "name": "A. 内部会议纪要文字润色（不涉个人信息）",
            "data_level": "内部", "uses_public_api": True, "dpa_signed": True,
        },
        {
            "name": "B. 招聘简历初筛辅助（中风险）",
            "data_level": "机密", "uses_public_api": True, "dpa_signed": True,
            "handles_personal_info": True, "automated_major_decision": True,
            "explain_channel": True, "human_review_entry": True,
        },
        {
            "name": "C. 面向境内公众的数字人客服兼自动退款（高风险示例，故意留缺口）",
            "data_level": "机密", "uses_public_api": True, "dpa_signed": False,
            "handles_personal_info": True, "automated_major_decision": True,
            "explain_channel": False, "human_review_entry": False,
            "provides_genai_service": True, "public_service_in_china": True,
            "deep_synthesis_internet": True, "public_publish": True,
            "explicit_label": True, "metadata_label": False, "user_declaration_entry": True,
            "high_risk_irreversible": True, "human_gate": False,
        },
    ]
    report = []
    print("\n=== 2. 三个示例场景的合规自查 ===")
    for sc in scenarios:
        lines = check_scenario(sc)
        for line in lines:
            print(line)
        report.append({"scenario": sc["name"], "findings": lines})
        print()

    print("=== JSON 摘要（供归档比对） ===")
    print(json.dumps({"law_count": len(LAWS), "checked_scenarios": len(report)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
