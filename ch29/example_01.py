# 第29章 · 示例01 · 来源：主稿第3922行
# 功能：def monthly_cost(cloud_per_1m_tokens, monthly_tokens…
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第29章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14，EXIT=0；云端 $300/月 vs 本地 $576/月，云端更划算）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
# 云端 vs 本地成本粗算（示例参数，实际以最新价格为准）
def monthly_cost(cloud_per_1m_tokens, monthly_tokens, gpu_hourly, hours):
    cloud = cloud_per_1m_tokens * (monthly_tokens / 1_000_000)
    local = gpu_hourly * hours
    return cloud, local

cloud, local = monthly_cost(cloud_per_1m_tokens=15, monthly_tokens=20_000_000,
                            gpu_hourly=0.8, hours=24*30)
print(f"云端: ${cloud:.0f}/月 | 本地: ${local:.0f}/月")
print("本地更划算" if local < cloud else "云端更划算")
