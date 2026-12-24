# 第29章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：def monthly_cost(cloud_per_1m_tokens, monthly_to…
# 依赖：Python 标准库
# 运行：python example_01.py
# 预期输出：见书稿第29章对应段落
# 实跑状态：B｜已通过 compile 语法检查；教学片段按上下文使用未独立整段运行（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 云端 vs 本地月度成本粗算（示例参数，实际单价以服务商当期报价为准）
def monthly_cost(cloud_per_1m_tokens, monthly_tokens, gpu_hourly, hours):
    # hours 是计费小时数：包月独占按包月折算小时（如整月24*30），按需付费按实际运行计费小时
    cloud = cloud_per_1m_tokens * (monthly_tokens / 1_000_000)
    local = gpu_hourly * hours
    return cloud, local

cloud, local = monthly_cost(cloud_per_1m_tokens=15, monthly_tokens=20_000_000,
                            gpu_hourly=0.8, hours=24*30)  # 示例按包月全月720小时计
print(f"按当前假设估算：云端API约 ${cloud:.0f}/月，本地GPU租用约 ${local:.0f}/月（未含运维人力、闲置空转、切换与学习成本，实际决策需另算隐性成本）")
# 实际输出：按当前假设估算：云端API约 $300/月，本地GPU租用约 $576/月（未含运维人力、闲置空转、切换与学习成本，实际决策需另算隐性成本）
