# 第12章 · 示例01 · 来源：主稿第1530行
# 功能：from transformers import pipeline
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第12章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14 + transformers 5.27.1，联网下载 distilbert 权重，EXIT=0；输出 [{'label': 'POSITIVE', 'score': 0.6461399793624878}]）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
from transformers import pipeline

clf = pipeline("text-classification",
               model="distilbert-base-uncased-finetuned-sst-2-english")
print(clf("This tutorial made transformers click for me."))
# [{'label': 'POSITIVE', 'score': 0.9998}]

# 少样本：只给几个例子，完全不更新模型权重
prompt = """判断情感：
"很好用" -> 正面
"太失望了" -> 负面
"效果超出预期" ->"""
# 把 prompt 交给你的 LLM API（见第15章），看它能否接出"正面"
