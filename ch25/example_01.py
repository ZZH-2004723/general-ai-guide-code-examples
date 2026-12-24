# 第25章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：def bias_check(pass_rate_group_a, pass_rate_grou…
# 依赖：Python 标准库
# 运行：python example_01.py
# 预期输出：见书稿第25章对应段落（本次实跑摘要：⚠️ 通过率差异预警：两组通过率 72% 与 45%，绝对差 27%（预警线 20%），相对比值 0.62（经验参考线 0.80），请人工复核）
# 实跑状态：A｜在本环境隔离目录实跑通过（Python 3.12.14）（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 偏见初筛：差异阈值与比值线都只是内部经验预警线，并非法定标准
def bias_check(pass_rate_group_a, pass_rate_group_b, diff_threshold=0.20, ratio_floor=0.80):
    a, b = pass_rate_group_a, pass_rate_group_b
    diff = abs(a - b)
    ratio = min(a, b) / max(a, b) if max(a, b) > 0 else 1.0
    if ratio < ratio_floor or diff > diff_threshold:
        return (f"⚠️ 通过率差异预警：两组通过率 {a:.0%} 与 {b:.0%}，"
                f"绝对差 {diff:.0%}（预警线 {diff_threshold:.0%}），"
                f"相对比值 {ratio:.2f}（经验参考线 {ratio_floor:.2f}），请人工复核")
    return f"未触发预警：两组通过率 {a:.0%} 与 {b:.0%}，绝对差 {diff:.0%}，相对比值 {ratio:.2f}，仍须结合样本量复核"

print(bias_check(0.72, 0.45))
# 实际输出：⚠️ 通过率差异预警：两组通过率 72% 与 45%，绝对差 27%（预警线 20%），相对比值 0.62（经验参考线 0.80），请人工复核
