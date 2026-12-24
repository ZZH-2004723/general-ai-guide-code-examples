# 第28章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：def compare_ab(group_a, group_b):
# 依赖：Python 标准库
# 运行：python example_01.py
# 预期输出：见书稿第28章对应段落（本次实跑摘要：completion_rate: A=0.750 | B=0.780 | diff(B-A)=+0.030 | first_pass_rate: A=0.700 | B=0.750 | diff(B-A)=+0.050 ）
# 实跑状态：A｜在本环境隔离目录实跑通过（Python 3.12.14）（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# A/B 测试并列指标与护栏检查：核心指标分开看，不用量纲不明的加权总分拍板
# 比率均在 [0, 1]，time_saved_min 为每任务节省分钟数
def compare_ab(group_a, group_b):
    for key in ["completion_rate", "first_pass_rate", "time_saved_min", "return_rate"]:
        va, vb = group_a[key], group_b[key]
        print(f"{key}: A={va:.3f} | B={vb:.3f} | diff(B-A)={vb - va:+.3f}")
    # 护栏示例：P95延迟回退不超过5%，安全违规率不上升
    guard_ok = (group_b["p95_latency_s"] <= group_a["p95_latency_s"] * 1.05
                and group_b["safety_violation_rate"] <= group_a["safety_violation_rate"])
    print("护栏指标未明显变差" if guard_ok else "护栏指标变差，禁止直接放量")

group_a = {"completion_rate": 0.75, "first_pass_rate": 0.70, "time_saved_min": 18.0,
           "return_rate": 0.62, "p95_latency_s": 4.0, "safety_violation_rate": 0.01}
group_b = {"completion_rate": 0.78, "first_pass_rate": 0.75, "time_saved_min": 21.5,
           "return_rate": 0.64, "p95_latency_s": 4.3, "safety_violation_rate": 0.01}
compare_ab(group_a, group_b)
# 实际输出：completion_rate: A=0.750 | B=0.780 | diff(B-A)=+0.030
# 实际输出：first_pass_rate: A=0.700 | B=0.750 | diff(B-A)=+0.050
# 实际输出：time_saved_min: A=18.000 | B=21.500 | diff(B-A)=+3.500
# 实际输出：return_rate: A=0.620 | B=0.640 | diff(B-A)=+0.020
# 实际输出：护栏指标变差，禁止直接放量
