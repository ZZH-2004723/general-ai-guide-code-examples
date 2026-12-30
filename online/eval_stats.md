# 第27章配套在线资料：评测统计量含义、阈值口径与现成库计算

- **对应章节**：第27章（27.1—27.4）
- **来源**：原书第27章评测方法整理与 `ch27/extra_eval_stats.py` 实测；评委校准阈值保留原书口径
- **核对日期**：2026-12-29
- **下次复核**：2027-06-30
- **运行环境**：Windows 11，Python 3.12.14；脚本仅用标准库实跑通过（本机未装 scikit-learn / statsmodels，脚本已自动回退纯 Python 精确公式）；下文同时给出安装现成库后的几行写法
- **配套脚本**：`ch27/extra_eval_stats.py`

## 1. 指标含义、阈值口径与判读

### 1.1 原始一致率与 Cohen's kappa

- **原始一致率** $p_o$：两名标注者（或人工与 LLM 评委）给出相同标签的比例。直观，但不扣除“蒙也能蒙对”的部分。
- **随机碰巧一致率** $p_e$：按两人各自的标签边缘分布独立组合时碰巧一致的概率之和。
- **Cohen's kappa** $\kappa = (p_o - p_e)/(1 - p_e)$：扣除巧合后的净一致比例。只用于无序类别标签；1–5 分有序等级若要相邻分分歧罚得轻、差 4 分罚得重，用**线性或二次加权 kappa**。
- **原书阈值口径（保留）**：常用经验参考为 $\kappa > 0.8$ 视为几乎完全一致（**高风险标注常用 0.8 参考线**），$0.6 \sim 0.8$ 属较高一致性；具体上线门槛按任务风险由团队设定。原书示例 `po = 0.80, kappa = 0.58`（精确值 0.5833）属中等一致，**未达到高风险标注常用的 0.8 参考线**。
- **类别极偏失真**：当一类标签占绝大多数时，$p_e$ 逼近 1，哪怕原始一致率高达 96%，$\kappa$ 也可能只有 0.315。所以**必须同时报告原始一致率、$\kappa$ 与类别分布**，不能只看单个 $\kappa$。

### 1.2 LLM-as-Judge 校准流程（达标后才放大）

1. 抽样约 200 条覆盖真实分布与长尾的答案，人类专家在隐去模型名、打乱 A/B 顺序条件下盲评。
2. 成对比较（Pairwise）**交换 A/B 顺序各评一次**：两次结论翻转比例即位置偏差信号（toy 模拟翻转率达 35.0%）；翻转严重须修订提示或改成单条按 1–5 量规打分。
3. 单条连续质量分用 Spearman 等级相关（1–5 等级分亦可先折算或直接用 Spearman），离散合格标签算 $\kappa$ 与原始一致率。
4. 达标后才用评委放大评测；上线后定期抽检**人机分歧最大**的样本，若分歧集中于某类题型，说明评委对这类内容有偏。

### 1.3 Wilson 置信区间、两比例差与配对 Bootstrap

- **Wilson 95% 区间**：小样本或比例接近 0/1 时比正态近似“$p \pm 1.96\sqrt{p(1-p)/n}$”更稳。50 题里 25 题对（50%）的区间是 [36.6%, 63.4%]，26 题对（52%）是 [38.5%, 65.2%]——两组区间高度重叠，差 1.5～2 个百分点完全可能只是抽样噪声。
- **Newcombe 两比例差区间与 z 检验**：A=75% vs B=78%（B−A=+0.030），每组 n=100 时 95%CI=[-0.087, +0.146]、p=0.6169（远未显著）；n=500 时 p=0.2633；直到每组 n=2000 时 95%CI=[+0.004, +0.056]、p=0.0253 才在 0.05 水平显著。
- **配对 Bootstrap**：同一批题让两个模型各答一遍，对每题分差（1、0、-1 或连续分）有放回重抽样算平均差分的区间。20 题配对平均差 0.45 分，95%CI=[0.000, 0.850] 贴在下界 0，说明样本偏小时结论脆弱，需扩样再看。配对设计消除“这道题偏简单/偏难”的方差，比独立两组检验更灵敏。

## 2. 用现成统计库几行完成（简便方法）

标准库一行（无第三方依赖时最省事）：

```python
from statistics import NormalDist
z = NormalDist().inv_cdf(0.975)   # 95% 区间系数 1.959963984540054
p = NormalDist().cdf(1.96)        # 单侧标准正态 CDF ≈ 0.975002
```

安装 `numpy`、`scipy`、`scikit-learn`、`statsmodels` 后（例如 `pip install numpy scipy scikit-learn statsmodels`）：

```python
import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint, confint_proportions_2indep

# 1) Cohen's kappa（weights='linear' 即 1–5 分线性加权 kappa）
k = cohen_kappa_score(a, b, weights=None)

# 2) Spearman 等级相关（返回 statistic 与 pvalue）
rho, p_spearman = stats.spearmanr(judge_scores, human_scores)

# 3) 单组比例 Wilson 95% 区间（method='wilson'）
ci_low, ci_high = proportion_confint(25, 50, alpha=0.05, method="wilson")

# 4) 两独立比例差置信区间（method='newcombe'，compare='diff' 为 B-A 按参数顺序）
ci_low_d, ci_high_d = confint_proportions_2indep(156, 200, 150, 200, method="newcombe")

# 5) 两独立比例 z 检验（双侧）
from statsmodels.stats.proportion import proportions_ztest
z_stat, p_value = proportions_ztest([156, 150], [200, 200])

# 6) 配对差值 Bootstrap 95% 区间（numpy 几行）
rng = np.random.default_rng(42)
diffs = np.asarray(score_b) - np.asarray(score_a)
boot_means = diffs[rng.integers(0, len(diffs), size=(10000, len(diffs)))].mean(axis=1)
ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])

# 7) 配对比例（McNemar 检验：只看不一致的两格 b、c）
from statsmodels.stats.contingency_tables import mcnemar
# table = [[both_yes, yes_no], [no_yes, both_no]]
mcnemar([[80, 12], [5, 3]], exact=False, correction=True)
```

> 注：上面片段中的 `a, b, judge_scores, human_scores, score_a, score_b` 需替换为你的真实标注列表；本表片段为用法示意，`extra_eval_stats.py` 内部不依赖上述第三方库、已通过独立实跑与手算核对。

## 3. `extra_eval_stats.py` 逐字运行输出

```text
=== 1. Cohen's kappa 与原始一致率（原书示例） ===
原始一致率 po = 0.80，Cohen's kappa = 0.5833（两位小数 0.58）
把 b 改成与 a 完全相同后： kappa = 1.00，po = 1.00
类别极偏演示：原始一致率 96.00%，但 kappa = 0.315（本例随机碰巧一致概率已达 94.16%；98% 全判同一类的高一致数据也会类似失真，须同时看原始一致率与类别分布）
1–5 分线性加权 kappa = 0.710（未加权 kappa = 0.400）
Spearman 等级相关（示例分数）= 1.0000
[库交叉核对] 未安装 scikit-learn，使用内置纯 Python 结果（数值口径一致）
[库交叉核对] 未安装 statsmodels，使用内置 Wilson 公式

=== 2. 小样本与抽样噪声：Wilson 95% 置信区间 ===
25/50 = 50.0%，Wilson 95% CI = [36.6%, 63.4%]，区间宽度 26.7 个百分点
26/50 = 52.0%，Wilson 95% CI = [38.5%, 65.2%]，区间宽度 26.7 个百分点
320/400 = 80.0%，Wilson 95% CI = [75.8%, 83.6%]，区间宽度 7.8 个百分点
328/400 = 82.0%，Wilson 95% CI = [77.9%, 85.5%]，区间宽度 7.5 个百分点
80/100 = 80.0%，Wilson 95% CI = [71.1%, 86.7%]，区间宽度 15.5 个百分点
82/100 = 82.0%，Wilson 95% CI = [73.3%, 88.3%]，区间宽度 15.0 个百分点
（说明：50 题多对 1 题只差 2 个百分点，两个 95% 区间高度重叠，不能据此判定谁更强。）

=== 3. 两比例差显著性与 Newcombe 区间（B 减 A） ===
n=100/组，A=75% vs B=78%：diff=+0.030，95%CI=[-0.087, +0.146]，z=0.50，p=0.6169
n=500/组，A=75% vs B=78%：diff=+0.030，95%CI=[-0.023, +0.082]，z=1.12，p=0.2633
n=2000/组，A=75% vs B=78%：diff=+0.030，95%CI=[+0.004, +0.056]，z=2.24，p=0.0253

=== 4. 配对比较（同题两模型分差） Bootstrap 95% CI ===
配对 20 题，平均分差=0.450，Bootstrap 95% CI=[0.000, 0.850]

=== 5. LLM 评委位置偏差模拟（交换 A/B 顺序复测） ===
单次直评与交换顺序后的结论翻转率 = 35.0%，一致率 = 65.0%（提示：位置偏差必须用交换 A/B 暴露）
```
