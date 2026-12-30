# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 离线实跑通过（退出码 0，未安装 tiktoken 时按脚本内置离线估算算法完成全部演示并输出结果，脚本已注明估算口径）
"""上下文构成、Token 计数与调用费用估算工具。

- 用途：对比“只发一句问题”与“系统提示 + 历史对话 + 参考资料 + 问题一起发送”的输入 Token 差异，并演示按每百万 Token 单价估算输入/输出费用的方法。
- 对应书章节：《AI：从认知到创造》第 3 章 3.1 节、3.3 节及本章“动手试一试”。
- 运行方式：
    python extra_token_budget.py
    python extra_token_budget.py --price-in 2.0 --price-out 8.0 --out-tokens 300
    （--price-in / --price-out 单位为元/百万 Token，请自行查询服务商当期价格后填入，脚本不内置厂商价格）
- 依赖：标准库即可运行；如已执行 pip install tiktoken，会自动调用 cl100k_base 分词器精确计数；
  未安装 tiktoken 时退化为明确标注的“离线粗略估算”，不能用于对账或精确报价。
- 预期耗时：离线估算小于 1 秒；首次使用 tiktoken 需联网下载词表，耗时取决于网络。
"""

import argparse


def count_tokens_offline(text):
    """离线粗略估算：汉字按 1 Token 估，连续英文/数字约按 4 字符 1 Token 估。仅为教学近似。"""
    han = sum(1 for ch in text if "\u3400" <= ch <= "\u9fff")
    other = len(text) - han
    return han + max(1, round(other / 4)) if text else 0


def make_counter():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return "tiktoken cl100k_base（精确分词，非特定厂商最新模型专用词表）", lambda s: len(enc.encode(s))
    except ImportError:
        return "离线粗略估算（未安装 tiktoken，结果不可用于精算账单）", count_tokens_offline


def main():
    parser = argparse.ArgumentParser(description="上下文 Token 构成与费用估算")
    parser.add_argument("--price-in", type=float, default=2.0, help="输入单价（元/百万 Token），仅为演示默认值，请按官网改")
    parser.add_argument("--price-out", type=float, default=8.0, help="输出单价（元/百万 Token），仅为演示默认值，请按官网改")
    parser.add_argument("--out-tokens", type=int, default=300, help="假设本次生成的输出 Token 数")
    parser.add_argument("--cache-ratio", type=float, default=0.0, help="输入中命中缓存的比例（0—1）")
    parser.add_argument("--cache-discount", type=float, default=0.5, help="缓存命中部分单价折扣系数（如 0.5 表示五折，以厂商规则为准）")
    args = parser.parse_args()

    label, count = make_counter()
    print(f"计数方式：{label}\n")

    parts = {
        "系统提示": "你是一名严谨的行政助理，回答须给出依据，不确定时直接说明。",
        "历史对话": "用户：上周例会定了什么？\n助手：上周例会确定了下月展会分工与预算上限。\n" * 4,
        "参考资料": "公司差旅制度节选：高铁二等座据实报销，住宿需符合城市等级标准，报销须提供合规发票。" * 3,
        "本轮问题": "根据以上材料，帮我写一份本周出差报销自查清单。",
    }

    total_in = 0
    for name, text in parts.items():
        n = count(text)
        total_in += n
        print(f"{name:<6} 字符数 {len(text):>4} | Token 数 {n:>4} | 示例：{text[:24]}...")

    q_tokens = count(parts["本轮问题"])
    print(f"\n只发本轮问题：{q_tokens} Token；拼接全部上下文后输入合计：{total_in} Token（约为 {total_in / max(q_tokens, 1):.1f} 倍）")
    print("说明：真实 API 还会加上消息角色包装、工具 JSON Schema 等额外 Token，实际用量以接口返回的 usage 字段为准。")

    uncached = total_in * (1 - args.cache_ratio)
    cached = total_in * args.cache_ratio
    cost_in = (uncached * args.price_in + cached * args.price_in * args.cache_discount) / 1_000_000
    cost_out = args.out_tokens * args.price_out / 1_000_000
    print(f"\n费用估算（假设输入单价 {args.price_in}、输出单价 {args.price_out} 元/百万 Token，缓存比例 {args.cache_ratio:.0%}）：")
    print(f"  输入费用约 {cost_in:.5f} 元 + 输出费用约 {cost_out:.5f} 元 = 单次约 {cost_in + cost_out:.5f} 元")
    print("提示：价格与缓存折扣政策随时变动，请以服务商官网当期说明为准；开启深度思考时思考 Token 通常也按输出计费。")


if __name__ == "__main__":
    main()
