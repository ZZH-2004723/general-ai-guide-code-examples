# 第3章 · 示例01 · 来源：主稿第363行
# 功能：try:
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第3章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14，EXIT=0；tiktoken 未装，走字符数兜底分支，输出各文本 token 近似值）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
try:
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    count = lambda s: len(enc.encode(s))
except ImportError:
    # 没装 tiktoken 时，用字符数粗略近似（仅用于体会概念）
    count = lambda s: len(s)

for t in ["你好", "人工智能", "Artificial Intelligence", "AI改变世界"]:
    print(f"{t!r} -> {count(t)} tokens")
