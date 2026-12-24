# 第12章 · 示例 example_02 · 来源：新版完整正文对应小节
# 功能：from transformers import pipeline
# 依赖：transformers（参考版本见 ../requirements.lock.txt）
# 运行：python example_02.py
# 预期输出：见书稿第12章对应段落
# 实跑状态：C｜需 transformers 库与预训练权重，本环境未实跑（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 运行前：pip install transformers torch
from transformers import pipeline

clf = pipeline("text-classification",
               model="distilbert-base-uncased-finetuned-sst-2-english")
print(clf("This tutorial made transformers click for me."))
# 示意输出（数值随库版本略有差异）：[{'label': 'POSITIVE', 'score': 0.999...}]
