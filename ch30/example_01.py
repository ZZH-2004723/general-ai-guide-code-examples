# 第30章 · 示例01 · 来源：主稿第4035行
# 功能：def moe_active_params(total_params, num_experts, top…
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第30章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14，EXIT=0；Mixtral 8x7B 每 token 约激活 11.8B 参数）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
# MoE 激活参数粗估：8 个专家，每 token 选 2 个（top-2）
def moe_active_params(total_params, num_experts, top_k, shared_params=0):
    # 示意片段：仅按专家比例粗估，未计入共享层，官方口径约 13B
    active = (total_params - shared_params) * top_k / num_experts + shared_params
    return int(active)

print(f"Mixtral 8x7B 每 token 约激活 {moe_active_params(47e9, 8, 2)/1e9:.1f}B 参数（粗估，不含共享层细分）")
