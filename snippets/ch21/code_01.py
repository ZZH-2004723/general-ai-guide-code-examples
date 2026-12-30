# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 21 章正文片段（小节锚点 ch21-s01）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
def build_labels(input_ids, prompt_len, max_len):
    # prompt 段与补齐位一律置 -100，只对 assistant 段算 loss
    n = min(prompt_len, len(input_ids))
    labels = [-100] * n + list(input_ids[n:max_len])
    return labels + [-100] * max(0, max_len - len(labels))
