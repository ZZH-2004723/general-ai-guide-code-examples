# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第 4 章 4.2 节配套：按原书四维公式给候选任务排试点优先级，并测算省时账与回本周期。

用途：
    优先级得分 = 频率 × 单次耗时 × 可验证程度 ÷ 风险（四维均取 1—5 分整数）。
    风险分越高代表出错代价越大、越难挽回，因此除在分母上会降低优先级。
    日常少量任务直接用电子表格公式 =A2*B2*C2/D2 即可，无需编程；本脚本供批量计算与记录省时账使用。

对应章节：第 4 章 4.2（四步筛选、统一打分与省时测算）
运行方式：
    python extra_task_priority_score.py
    python extra_task_priority_score.py --json my_tasks.json
    （my_tasks.json 为数组，每项含 name、freq、duration、verifiable、risk 五个字段）
依赖：仅 Python 标准库（Python 3.10+）。
预期耗时：运行时间小于 1 秒。

说明：省时数字均为教学假设算例，不是对所有任务的承诺。实际收益受模板稳定度、输入规范程度、
核对方式（抽检而非逐字重写）与首次学习成本影响。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

WEEKS_PER_YEAR = 52


@dataclass(frozen=True)
class Task:
    name: str
    freq: int
    duration: int
    verifiable: int
    risk: int
    manual_min: float = 60.0
    ai_total_min: float = 13.0
    setup_min: float = 60.0

    def __post_init__(self) -> None:
        for label, value in (
            ("频率 freq", self.freq),
            ("单次耗时 duration", self.duration),
            ("可验证程度 verifiable", self.verifiable),
            ("风险 risk", self.risk),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or not (1 <= value <= 5):
                raise ValueError(f"{self.name} 的{label}必须为 1—5 的整数，当前为 {value!r}")
        if self.manual_min <= 0 or self.ai_total_min < 0:
            raise ValueError(f"{self.name} 的耗时参数不合法（人工耗时须为正，AI 含核对耗时不能为负）")

    @property
    def score(self) -> float:
        return self.freq * self.duration * self.verifiable / self.risk

    @property
    def weekly_saved_min(self) -> float:
        return self.manual_min - self.ai_total_min

    @property
    def yearly_saved_hours(self) -> float:
        return self.weekly_saved_min * WEEKS_PER_YEAR / 60.0

    @property
    def payback_weeks(self) -> float | None:
        if self.weekly_saved_min <= 0:
            return None
        return self.setup_min / self.weekly_saved_min


DEMO_TASKS = [
    # 原书 4 个算例（括号内依次为：频率、单次耗时、可验证程度、风险）
    Task("写周报", 4, 3, 4, 2),
    Task("整理会议纪要", 4, 4, 5, 2),
    Task("回复含报价的客户邮件", 5, 3, 3, 5, manual_min=30.0, ai_total_min=28.0, setup_min=30.0),
    Task("给绝版老照片上色", 1, 2, 3, 1, manual_min=30.0, ai_total_min=15.0, setup_min=30.0),
]


def load_tasks(path: Path) -> list[Task]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("JSON 顶层必须是任务数组")
    return [
        Task(
            name=str(item["name"]),
            freq=int(item["freq"]),
            duration=int(item["duration"]),
            verifiable=int(item["verifiable"]),
            risk=int(item["risk"]),
            manual_min=float(item.get("manual_min", 60.0)),
            ai_total_min=float(item.get("ai_total_min", 13.0)),
            setup_min=float(item.get("setup_min", 60.0)),
        )
        for item in raw
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="原书四维优先级公式与省时账批量测算")
    parser.add_argument("--json", type=Path, help="自定义任务 JSON 文件路径（可选）")
    args = parser.parse_args()

    tasks = load_tasks(args.json) if args.json else DEMO_TASKS
    ranked = sorted(tasks, key=lambda t: t.score, reverse=True)

    print("公式：优先级得分 = 频率 × 单次耗时 × 可验证程度 ÷ 风险（四维均 1—5 分，分数越高越值得优先试点）")
    print()
    for rank, t in enumerate(ranked, 1):
        print(
            f"第 {rank} 名：{t.name}  得分 {t.score:.2f}"
            f"（频率 {t.freq} × 耗时 {t.duration} × 可验证 {t.verifiable} ÷ 风险 {t.risk}）"
        )
        print(
            f"   四维明细 freq/duration/verifiable/risk = {t.freq}/{t.duration}/{t.verifiable}/{t.risk}"
        )
        payback = f"约 {t.payback_weeks:.1f} 周收回模板搭建时间" if t.payback_weeks is not None else "当前含核对耗时未低于人工，暂不回本"
        print(
            f"   省时账（按每周 1 次假设）：人工 {t.manual_min:.0f} 分钟 vs AI 含核对 {t.ai_total_min:.0f} 分钟，"
            f"每周省 {t.weekly_saved_min:.0f} 分钟，52 周约省 {t.yearly_saved_hours:.1f} 小时；{payback}（搭建投入 {t.setup_min:.0f} 分钟）"
        )

    print()
    print("提醒：以上省时数字为教学假设算例，不是对所有任务的承诺。前提是模板稳定、输入规范、抽检复核而非逐字重写，且错误代价可控；首次搭模板的学习成本需另计。")


if __name__ == "__main__":
    main()
