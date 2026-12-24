# 第12章 · 示例 example_03 · 来源：新版完整正文对应小节
# 功能：from transformers import pipeline
# 依赖：transformers（参考版本见 ../requirements.lock.txt）
# 运行：python example_03.py
# 预期输出：见书稿第12章对应段落
# 实跑状态：C｜需 transformers 库与预训练权重，本环境未实跑（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 运行前：pip install transformers torch
from transformers import pipeline

clf = pipeline("text-classification",
               model="distilbert-base-uncased-finetuned-sst-2-english")

sentences = [
    "The movie was not good at all.",       # 英文负面基线，预期 NEGATIVE
    "物流很快，包装也很严实，下次还会再来。",   # 中文明确好评
    "质量太差了，用两天就坏了，非常失望。",     # 中文明确差评
    "物流很快但包装破了，总体来说一般。",       # 中文褒贬混合
    "价格不贵，凑合能用。"                    # 中文口语化评价
]
for s in sentences:
    print(s, "->", clf(s))
