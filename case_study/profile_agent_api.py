# -*- coding: utf-8 -*-
# 第18章贯穿案例扩展脚本：带三个工具 JSON Schema 的真实模型 ReAct 轨迹复现
# 依赖：pip install openai，并设置环境变量 OPENAI_API_KEY（可选 OPENAI_BASE_URL / OPENAI_MODEL）
# 运行（在 case_study/ 目录下）：
#   python profile_agent_api.py
#   python profile_agent_api.py "我下周三有空吗？" --confirm
"""调用 run_case.py 中封装的 _stage18_api（18.2 工具循环骨架 + 三工具 Schema）跑通四条验收问题。"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ACCEPTANCE_QUESTIONS, PROFILE_DIR, load_chunks
from run_case import TOOLS_SCHEMA, stage18_agent  # noqa: F401  （导出 TOOLS_SCHEMA 方便读者查看三工具定义）


def main():
    ap = argparse.ArgumentParser(description="贯穿案例真实模型工具调用演示（18.5）")
    ap.add_argument("question", nargs="*", help="只测某一问时直接跟在命令后；不传则依次测四道验收题")
    ap.add_argument("--confirm", action="store_true", help="允许 create_todo 审批闸门放行（仅在内存标记）")
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("未检测到 OPENAI_API_KEY。请先在终端设置该环境变量（可选 OPENAI_BASE_URL、OPENAI_MODEL）后重跑。")

    chunks = load_chunks(PROFILE_DIR)
    questions = [" ".join(args.question)] if args.question else [q for _, q in ACCEPTANCE_QUESTIONS]
    for q in questions:
        print(f"\n=== 问题：{q} ===")
        res = stage18_agent(q, chunks, user_id="me", confirm=args.confirm, api=True)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
