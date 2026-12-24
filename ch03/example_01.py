# 第3章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：texts = [
# 依赖：tiktoken（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第3章对应段落
# 实跑状态：B｜已通过 compile 语法检查；教学片段按上下文使用未独立整段运行（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 先运行：pip install tiktoken
texts = [
    """人工智能正在改变我们整理资料和写作的方式。""",
    """Artificial intelligence is changing how we work with text and data.""",
    """把系统提示词、历史对话和参考资料拼在一起，看看输入总共有多少Token。""",
]

try:
    import tiktoken
except ImportError:
    print("警告：未安装 tiktoken，以下只是字符数估算，绝不能用来精算英文或 API 费用！")
    for s in texts:
        print(f"字符估算: {len(s)} 字符 -> {s[:20]}...")
else:
    enc = tiktoken.get_encoding("cl100k_base")
    for s in texts:
        n = len(enc.encode(s))
        print(f"字符数 {len(s):3d} | Token 数 {n:3d} | {s[:20]}...")
