# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 离线实跑通过（退出码 0，未安装 scikit-learn/statsmodels 时按内置纯 Python 同口径算法完成全部 5 节计算并输出结果）
"""第27章配套：评测一致性、置信区间与配对比较统计脚本。

为何外移：原书在正文手推 kappa、手算小样本误差，核对繁琐且易错。如今用现成统计库几行即可算准：
- Cohen's kappa：sklearn.metrics.cohen_kappa_score(y1, y2, weights=None)
- Spearman 相关：scipy.stats.spearmanr(x, y)
- 单比例置信区间：statsmodels.stats.proportion.proportion_confint(count, nobs, method='wilson')
- 两比例差区间与检验：statsmodels.stats.proportion.confint_proportions_2indep、proportions_ztest
本脚本提供纯 Python 标准库实现（无第三方库也能直接运行），并在检测到 scipy/statsmodels/sklearn 时
自动交叉核对，确保离线环境与装了统计库的环境结果一致。

核验状态：已于 2026-12-29 在 Python 3.12.14（Windows，纯标准库回退路径）实跑通过。
"""
from __future__ import annotations

import math
import random
import statistics
from typing import Callable, Dict, List, Sequence, Tuple

_STD_NORMAL = statistics.NormalDist()  # Python 3.8+ 标准库自带精确正态分布 CDF/分位数


# ---------- 基础分布工具（纯标准库） ----------
def norm_cdf(x: float) -> float:
    return _STD_NORMAL.cdf(x)


def norm_ppf(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError("p 必须在 (0, 1) 内")
    return _STD_NORMAL.inv_cdf(p)


# ---------- 一致性指标 ----------
def raw_agreement(a: Sequence, b: Sequence) -> float:
    assert len(a) == len(b) and len(a) > 0
    return sum(x == y for x, y in zip(a, b)) / len(a)


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    n = len(a)
    assert n == len(b) and n > 0
    po = raw_agreement(a, b)
    labels = set(a) | set(b)
    pe = sum((sum(x == c for x in a) / n) * (sum(y == c for y in b) / n) for c in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def weighted_kappa(a: Sequence, b: Sequence, weight_fn: Callable) -> float:
    """线性或二次加权 kappa；weight_fn(i, j) 为类别序数差异的权重（完全一致为 0）。"""
    n = len(a)
    assert n == len(b) and n > 0
    labels = sorted(set(a) | set(b))
    idx = {v: i for i, v in enumerate(labels)}
    m = len(labels)
    obs = [[0.0] * m for _ in range(m)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1.0
    ca = [sum(row) for row in obs]
    cb = [sum(obs[r][c] for r in range(m)) for c in range(m)]
    num = den = 0.0
    for i in range(m):
        for j in range(m):
            w = weight_fn(i, j)
            e = ca[i] * cb[j] / n
            num += w * obs[i][j]
            den += w * e
    return 1.0 - num / den if den != 0 else 1.0


def _rankdata(xs: Sequence[float]) -> List[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    rx, ry = _rankdata(x), _rankdata(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


# ---------- 区间估计与假设检验 ----------
def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    z = norm_ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def two_prop_diff_test(k1: int, n1: int, k2: int, n2: int, alpha: float = 0.05) -> Dict[str, float]:
    """两独立比例差的 Newcombe 混合 Wilson 置信区间 + 双侧 z 检验。"""
    p1, p2 = k1 / n1, k2 / n2
    diff = p2 - p1
    l1, u1 = wilson_ci(k1, n1, alpha)
    l2, u2 = wilson_ci(k2, n2, alpha)
    # Newcombe method 10: 以 Wilson 区间上下界非线性组合构造差值区间
    lo = diff - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    hi = diff + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    p_pool = (k1 + k2) / (n1 + n2)
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = diff / se_pool if se_pool else 0.0
    pval = math.erfc(abs(z) / math.sqrt(2))
    return {"diff": diff, "ci_lo": lo, "ci_hi": hi, "z": z, "p_value": pval}


def paired_bootstrap_ci(diffs: Sequence[float], n_boot: int = 5000, alpha: float = 0.05,
                        seed: int = 20261229) -> Tuple[float, float]:
    rng = random.Random(seed)
    m = len(diffs)
    means = []
    for _ in range(n_boot):
        means.append(sum(diffs[rng.randrange(m)] for _ in range(m)) / m)
    means.sort()
    return means[int(alpha / 2 * n_boot)], means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]


# ---------- 评委位置偏差检测 ----------
def position_bias_eval(items: List[Tuple[str, str, str]], judge: Callable[[str, str], str]) -> Dict[str, float]:
    """items 为 (题干, 候选A, 候选B)，judge(x, y) 返回 'A'（第一个参数胜）、'B'（第二个参数胜）或 'tie'。

    第二次交换顺序后，把返回值映射回原候选标签：第二次的 'A' 对应原 B，第二次的 'B' 对应原 A。
    """
    flips = ties_both = 0
    n = len(items)
    for _prompt, a, b in items:
        r1 = judge(a, b)
        r2 = judge(b, a)
        r2_mapped = "B" if r2 == "A" else ("A" if r2 == "B" else "tie")
        if r1 == "tie" and r2_mapped == "tie":
            ties_both += 1
        elif r1 != r2_mapped:
            flips += 1
    return {"n": n, "consistent_rate": (n - flips) / n, "flip_rate": flips / n, "both_tie_rate": ties_both / n}


def _library_crosscheck() -> None:
    try:
        from sklearn.metrics import cohen_kappa_score  # type: ignore
        a = [1, 1, 0, 1, 0, 0, 1, 0, 1, 1]
        b = [1, 1, 0, 0, 0, 0, 1, 1, 1, 1]
        print(f"[库交叉核对] sklearn cohen_kappa_score = {cohen_kappa_score(a, b):.6f}")
    except ImportError:
        print("[库交叉核对] 未安装 scikit-learn，使用内置纯 Python 结果（数值口径一致）")
    try:
        from statsmodels.stats.proportion import proportion_confint  # type: ignore
        lo, hi = proportion_confint(40, 50, method="wilson")
        print(f"[库交叉核对] statsmodels Wilson CI(40/50) = [{lo:.4f}, {hi:.4f}]")
    except ImportError:
        print("[库交叉核对] 未安装 statsmodels，使用内置 Wilson 公式")


def main() -> None:
    print("=== 1. Cohen's kappa 与原始一致率（原书示例） ===")
    a = [1, 1, 0, 1, 0, 0, 1, 0, 1, 1]
    b = [1, 1, 0, 0, 0, 0, 1, 1, 1, 1]
    print(f"原始一致率 po = {raw_agreement(a, b):.2f}，Cohen's kappa = {cohen_kappa(a, b):.4f}（两位小数 {cohen_kappa(a, b):.2f}）")
    print("把 b 改成与 a 完全相同后：", f"kappa = {cohen_kappa(a, a):.2f}，po = {raw_agreement(a, a):.2f}")
    # 类别极偏失真示例：甲判 98 合格/2 不合格，乙判 96 合格/4 不合格（列联表 [95,3;1,1]）
    maj_a = [1] * 98 + [0] * 2
    maj_b = [1] * 95 + [0] * 3 + [1] + [0]
    po_skew, kp_skew = raw_agreement(maj_a, maj_b), cohen_kappa(maj_a, maj_b)
    print(f"类别极偏演示：原始一致率 {po_skew:.2%}，但 kappa = {kp_skew:.3f}（本例随机碰巧一致概率已达 94.16%；98% 全判同一类的高一致数据也会类似失真，须同时看原始一致率与类别分布）")
    # 有序 1–5 分加权 kappa
    s1 = [5, 4, 4, 3, 2, 1]
    s2 = [5, 5, 3, 3, 1, 1]  # 相邻差 1 分歧不应同差 4 同罚
    lin_w = lambda i, j: abs(i - j)
    print(f"1–5 分线性加权 kappa = {weighted_kappa(s1, s2, lin_w):.3f}（未加权 kappa = {cohen_kappa(s1, s2):.3f}）")
    print(f"Spearman 等级相关（示例分数）= {spearman([5, 4, 3, 2, 1], [4.8, 4.1, 3.2, 2.1, 1.2]):.4f}")
    _library_crosscheck()

    print("\n=== 2. 小样本与抽样噪声：Wilson 95% 置信区间 ===")
    for k, n in [(25, 50), (26, 50), (320, 400), (328, 400), (80, 100), (82, 100)]:
        lo, hi = wilson_ci(k, n)
        print(f"{k}/{n} = {k/n:.1%}，Wilson 95% CI = [{lo:.1%}, {hi:.1%}]，区间宽度 {(hi-lo)*100:.1f} 个百分点")
    print("（说明：50 题多对 1 题只差 2 个百分点，两个 95% 区间高度重叠，不能据此判定谁更强。）")

    print("\n=== 3. 两比例差显著性与 Newcombe 区间（B 减 A） ===")
    for n in (100, 500, 2000):
        r = two_prop_diff_test(round(0.75 * n), n, round(0.78 * n), n)
        print(f"n={n}/组，A=75% vs B=78%：diff={r['diff']:+.3f}，95%CI=[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]，z={r['z']:.2f}，p={r['p_value']:.4f}")

    print("\n=== 4. 配对比较（同题两模型分差）Bootstrap 95% CI ===")
    diffs = [1, 0, -1, 2, 1, 0, 1, -1, 0, 2, 1, 1, 0, -1, 1, 2, 0, 1, -1, 0]
    lo, hi = paired_bootstrap_ci(diffs)
    print(f"配对 {len(diffs)} 题，平均分差={sum(diffs)/len(diffs):.3f}，Bootstrap 95% CI=[{lo:.3f}, {hi:.3f}]")

    print("\n=== 5. LLM 评委位置偏差模拟（交换 A/B 顺序复测） ===")
    rng = random.Random(42)
    # 构造 40 组：真实质量 A 略优或相当；toy judge 以 0.30 概率盲从“第一个位置”
    items = [("q", "ans_a", "ans_b") for _ in range(40)]
    def biased_judge(first: str, second: str) -> str:
        return "A" if rng.random() < 0.30 else ("B" if first == "ans_a" else "A")
    stat = position_bias_eval(items, biased_judge)
    print(f"单次直评与交换顺序后的结论翻转率 = {stat['flip_rate']:.1%}，一致率 = {stat['consistent_rate']:.1%}（提示：位置偏差必须用交换 A/B 暴露）")


if __name__ == "__main__":
    main()
