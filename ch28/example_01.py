# 第28章 · 示例01 · 来源：主稿第3824行
# 功能：def ab_score(satisfaction, completion_rate, retry_ra…
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第28章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14，EXIT=0；版本A 0.775 / 版本B 0.829，B 更高）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
# A/B 测试综合评分：满意度 0.5 + 完成率 0.3 + (1 - 重试率) 0.2
def ab_score(satisfaction, completion_rate, retry_rate):
    return 0.5 * satisfaction + 0.3 * completion_rate + 0.2 * (1 - retry_rate)

# 示意片段：这只是单次汇总的计算示例，不能直接作为上线判据
version_a = ab_score(0.82, 0.75, 0.30)
version_b = ab_score(0.85, 0.78, 0.15)
print(f"版本A: {version_a:.3f} | 版本B: {version_b:.3f}")
print("版本B 分数更高，仍须做统计显著性与人工复核" if version_b > version_a else "版本A 分数更高，仍须做统计显著性与人工复核")
