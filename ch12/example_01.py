# 第12章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：from transformers import pipeline
# 依赖：transformers（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第12章对应段落
# 实跑状态：C｜需 transformers 库与预训练权重，本环境未实跑（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 运行前安装依赖：pip install transformers torch（首次运行会自动下载模型权重）
from transformers import pipeline

ner = pipeline(
    "token-classification",
    model="uer/roberta-base-finetuned-cluener2020-chinese",
    aggregation_strategy="simple"  # 自动合并 B-XXX 与后续 I-XXX 为完整实体
)
print(ner("张三去北京参加人工智能大会"))
