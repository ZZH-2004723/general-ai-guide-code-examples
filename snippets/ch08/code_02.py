# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 8 章正文片段（小节锚点 ch08-s02）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
ALLOWED_TOOLS = {"search_docs", "send_email", "transfer"}
MAX_TRANSFER = 5000.0

def check_call(tool, args, approved=False):
    if tool not in ALLOWED_TOOLS:
        return "BLOCK: 未授权工具"
    if tool == "send_email" and not str(args.get("to", "")).endswith("@corp.example"):
        return "BLOCK: 收件域不在白名单"
    if tool == "transfer" and not 0 < args.get("amount", 0) <= MAX_TRANSFER:
        return "BLOCK: 金额超限"
    if tool != "search_docs" and not approved:
        return "NEED_APPROVAL: 待人工审批"
    log_tool_call(tool, args, "EXECUTED")
    return "EXECUTE: 执行（模拟）"
