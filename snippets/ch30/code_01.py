# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 30 章正文片段（小节锚点 ch30-s02）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
def moe_active_params(total_params, num_experts, top_k, shared_params=0):
    routed_pool = total_params - shared_params
    active = shared_params + (routed_pool * top_k / num_experts)
    return round(active, 2), round(total_params / num_experts * top_k, 2)
