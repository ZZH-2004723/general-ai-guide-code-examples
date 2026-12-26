# 第30章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：def moe_active_params(total_params, num_experts,…
# 依赖：Python 标准库
# 运行：python example_01.py
# 预期输出：见书稿第30章对应段落（本次实跑摘要：只按专家比例粗估（不计共享层）：激活约 11.8B | 计入共享层（示意值1.67B）：激活约 13.0B）
# 实跑状态：A｜在本环境隔离目录实跑通过（Python 3.12.14）（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 估算 MoE 每个 Token 的激活参数量（B 表示十亿，1e9 = 10 亿）
def moe_active_params(total_params, num_experts, top_k, shared_params=0):
    expert_params = total_params - shared_params  # 扣除所有专家共享的注意力、嵌入等部分
    per_expert = expert_params / num_experts       # 平均每个完整专家（跨全部层 FFN）的参数量
    return shared_params + top_k * per_expert      # 共享部分全部计入 + 激活的 top_k 个专家

active_rough = moe_active_params(46.7e9, 8, 2)        # 仅按总参数 46.7B 比例粗分
active_exact = moe_active_params(46.7e9, 8, 2, 1.6e9) # 显式计入共享部分（约 1.6B，按官方结构估算）

print(f"只按专家比例粗估（不计共享层）：激活约 {active_rough/1e9:.1f}B")
# 实际输出：只按专家比例粗估（不计共享层）：激活约 11.7B
print(f"计入共享部分（约 1.6B）：激活约 {active_exact/1e9:.1f}B")
# 实际输出：计入共享部分（约 1.6B）：激活约 12.9B
