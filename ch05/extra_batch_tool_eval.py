# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""AI 工具多任务批量试用评估（配合 5.2 三步试用法第二步）。

- 用途：把 2—3 个候选工具在 5—10 个代表任务上的多轮试用记录汇总为一次通过率、平均修改次数、含核对平均用时，并按能力、隐私、成本、可控性四维主观评分给出综合参考分。脚本不写死任何工具价格或榜单名次。
- 对应书章节：《AI：从认知到创造》第 5 章 5.2 节、5.3 节。
- 运行方式：
    python extra_batch_tool_eval.py
    python extra_batch_tool_eval.py --csv trial_records.csv
    （CSV 需 UTF-8 编码，表头为：tool,task_id,passed,edits,minutes,capability,privacy,cost,controllability
      其中 passed 取 1/0，edits 为修改次数，minutes 为含核对的总用时分钟数，后四项为 1—5 分。）
- 依赖：仅 Python 标准库（csv、argparse、collections、statistics）。
- 预期耗时：小于 1 秒。
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

# 选型四维参考权重（合计 1.0，可按个人对隐私/成本的敏感度调整）
DIM_WEIGHTS = {"capability": 0.35, "privacy": 0.25, "cost": 0.20, "controllability": 0.20}

DEMO_ROWS = [
    # 工具甲：便宜稳定但复杂任务需修改；工具乙：通过率高但成本评分较低；工具丙：上手慢、波动大
    {"tool": "工具甲", "task_id": "T1", "passed": 1, "edits": 1, "minutes": 12, "capability": 4, "privacy": 3, "cost": 5, "controllability": 4},
    {"tool": "工具甲", "task_id": "T2", "passed": 1, "edits": 2, "minutes": 18, "capability": 4, "privacy": 3, "cost": 5, "controllability": 4},
    {"tool": "工具甲", "task_id": "T3", "passed": 0, "edits": 4, "minutes": 28, "capability": 4, "privacy": 3, "cost": 5, "controllability": 4},
    {"tool": "工具乙", "task_id": "T1", "passed": 1, "edits": 0, "minutes": 9, "capability": 5, "privacy": 4, "cost": 2, "controllability": 4},
    {"tool": "工具乙", "task_id": "T2", "passed": 1, "edits": 1, "minutes": 13, "capability": 5, "privacy": 4, "cost": 2, "controllability": 4},
    {"tool": "工具乙", "task_id": "T3", "passed": 1, "edits": 2, "minutes": 21, "capability": 5, "privacy": 4, "cost": 2, "controllability": 4},
    {"tool": "工具丙", "task_id": "T1", "passed": 1, "edits": 2, "minutes": 15, "capability": 3, "privacy": 5, "cost": 4, "controllability": 2},
    {"tool": "工具丙", "task_id": "T2", "passed": 0, "edits": 5, "minutes": 35, "capability": 3, "privacy": 5, "cost": 4, "controllability": 2},
    {"tool": "工具丙", "task_id": "T3", "passed": 1, "edits": 3, "minutes": 24, "capability": 3, "privacy": 5, "cost": 4, "controllability": 2},
]


def load_rows(csv_path=None):
    if not csv_path:
        return DEMO_ROWS
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("passed", "edits", "minutes", "capability", "privacy", "cost", "controllability"):
            r[k] = float(r[k])
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["tool"]].append(r)
    results = []
    for tool, rs in groups.items():
        n = len(rs)
        pass_rate = sum(r["passed"] for r in rs) / n * 100
        avg_edits = sum(r["edits"] for r in rs) / n
        avg_min = sum(r["minutes"] for r in rs) / n
        dim_scores = {d: sum(r[d] for r in rs) / n for d in DIM_WEIGHTS}
        weighted = sum(dim_scores[d] * w for d, w in DIM_WEIGHTS.items())
        # 若含核对用时反而比手动预期更长或通过率过低，仅作提醒，不替代人工判断
        results.append((weighted, tool, n, pass_rate, avg_edits, avg_min, dim_scores))
    return sorted(results, reverse=True)


def main():
    parser = argparse.ArgumentParser(description="AI 工具批量试用记录汇总")
    parser.add_argument("--csv", help="试用记录 CSV 路径（不填则使用内置演示数据）")
    args = parser.parse_args()

    results = summarize(load_rows(args.csv))
    print("汇总口径：一次通过率 / 平均修改次数 / 含核对平均用时 + 能力、隐私、成本、可控性四维均分\n")
    for rank, (weighted, tool, n, pass_rate, avg_edits, avg_min, dims) in enumerate(results, 1):
        print(f"第 {rank} 名：{tool}（样本 {n} 条） 综合参考 {weighted:.2f}/5")
        print(f"   一次通过率 {pass_rate:.0f}%，平均修改 {avg_edits:.1f} 次，平均总用时 {avg_min:.1f} 分钟")
        print(f"   四维均分：能力 {dims['capability']:.1f} / 隐私 {dims['privacy']:.1f} / 成本 {dims['cost']:.1f} / 可控性 {dims['controllability']:.1f}")

    print("\n提醒：演示数据仅说明计算方法。真实决策请跑 5—10 个代表任务至少 3 轮，并在官网核对当期价格、免费额度、数据训练开关与导出政策；提示注入与越狱防护见本书第 8 章。")


if __name__ == "__main__":
    main()
