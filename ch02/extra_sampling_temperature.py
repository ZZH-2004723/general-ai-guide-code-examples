# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""下一个 Token 采样随机性演示（贪心、温度 temperature、核采样 top_p）。

- 用途：用固定的候选词概率分布离线演示温度与 top_p 如何改变抽样结果，说明“两次回答不同”来自采样随机性，而不是模型知识在两次提问间发生了变化。
- 对应书章节：《AI：从认知到创造》第 2 章 2.2 节（生成流程、注意力与采样随机性）。
- 运行方式：python extra_sampling_temperature.py [--draws 200] [--seed 42]
- 依赖：仅 Python 标准库（math、random、argparse、collections），可完全离线运行。
- 预期耗时：小于 1 秒。
"""

import argparse
import math
import random
from collections import Counter

# 模拟“今天天气很”之后下一个 Token 的候选概率分布（教学构造数据，合计为 1）。
BASE_DIST = {
    "好": 0.42,
    "不错": 0.25,
    "热": 0.13,
    "舒服": 0.10,
    "冷": 0.06,
    "奇怪": 0.04,
}


def apply_temperature(dist, temperature):
    """按温度缩放 logits（这里由概率取对数还原）后重新归一化。temperature 必须大于 0。"""
    if temperature <= 0:
        raise ValueError("温度必须大于 0；完全确定性选择请使用 greedy_pick()")
    weights = {tok: math.exp(math.log(p) / temperature) for tok, p in dist.items()}
    total = sum(weights.values())
    return {tok: w / total for tok, w in weights.items()}


def apply_top_p(dist, top_p):
    """核采样：只保留按概率从高到低累计达到 top_p 的最小候选集合，并重新归一化。"""
    if not 0 < top_p <= 1:
        raise ValueError("top_p 必须在 (0, 1] 区间内")
    kept = {}
    cum = 0.0
    for tok, p in sorted(dist.items(), key=lambda kv: kv[1], reverse=True):
        kept[tok] = p
        cum += p
        if cum >= top_p:
            break
    total = sum(kept.values())
    return {tok: p / total for tok, p in kept.items()}


def greedy_pick(dist):
    """贪心选择：每次都取当前概率最高的 Token（近似温度为 0 的效果）。"""
    return max(dist.items(), key=lambda kv: kv[1])[0]


def sample_once(dist, rng):
    """按给定分布抽一个 Token。"""
    r = rng.random()
    cum = 0.0
    for tok, p in dist.items():
        cum += p
        if r <= cum:
            return tok
    return next(reversed(dist))


def run_trials(name, dist, draws, rng, greedy=False):
    if greedy:
        counts = Counter({greedy_pick(dist): draws})
    else:
        counts = Counter(sample_once(dist, rng) for _ in range(draws))
    print(f"\n[{name}]（抽样 {draws} 次）")
    for tok in BASE_DIST:
        share = counts.get(tok, 0) / draws * 100
        print(f"  候选 {tok:<4} 理论占比 {dist.get(tok, 0) * 100:5.1f}%  实测频率 {share:5.1f}%")
    demo = "".join(sample_once(dist, rng) for _ in range(3)) if not greedy else greedy_pick(dist) * 3
    print(f"  连续接龙示例：今天天气很 -> {demo}")


def main():
    parser = argparse.ArgumentParser(description="温度与 top_p 采样演示")
    parser.add_argument("--draws", type=int, default=200, help="每种设置抽样次数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（固定后本脚本结果可复现）")
    args = parser.parse_args()
    rng = random.Random(args.seed)

    run_trials("贪心采样（近似温度=0）", BASE_DIST, args.draws, rng, greedy=True)
    run_trials("低温 T=0.3", apply_temperature(BASE_DIST, 0.3), args.draws, rng)
    run_trials("原始分布 T=1.0", apply_temperature(BASE_DIST, 1.0), args.draws, rng)
    run_trials("高温 T=1.8", apply_temperature(BASE_DIST, 1.8), args.draws, rng)
    run_trials("核采样 top_p=0.6（低温 T=0.8）", apply_top_p(apply_temperature(BASE_DIST, 0.8), 0.6), args.draws, rng)

    print("\n提示：温度只改变挑词随机程度，不会把候选分布里没有的知识变成正确答案。")


if __name__ == "__main__":
    main()
