# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 29 章正文片段（小节锚点 ch29-s02）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
def monthly_cost(cloud_price, m_tokens, gpu_hourly, hours):
    cloud = cloud_price * m_tokens
    self_host = gpu_hourly * hours
    return cloud, self_host, "self" if self_host < cloud else "cloud"
