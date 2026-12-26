# 第12章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：CLUENER 中文命名实体识别（标签为 name/address 等，非 PER/LOC）
# 依赖：transformers（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第12章对应段落
# 实跑状态：A｜已在本机离线实跑通过（transformers 5.27.1，本地缓存模型，实测输出 PER/name 与 LOC/address；核验日期 2026-12-25）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 运行前安装依赖：pip install transformers torch（首次运行会自动下载模型权重）
from transformers import pipeline

LABEL_MAP = {"name": "PER", "address": "LOC", "organization": "ORG", "company": "ORG"}  # CLUENER 标签映射到常见命名

ner = pipeline(
    "token-classification",
    model="uer/roberta-base-finetuned-cluener2020-chinese",
    aggregation_strategy="simple"  # 自动合并 B-XXX 与后续 I-XXX 为完整实体
)
raw = ner("张三去北京参加人工智能大会")
for ent in raw:
    print({"entity": LABEL_MAP.get(ent["entity_group"], ent["entity_group"]),
           "cluener_label": ent["entity_group"],
           "word": ent["word"].replace(" ", ""),  # 子词拼接可能夹带空格，去掉还原中文
           "start": ent["start"], "end": ent["end"], "score": round(float(ent["score"]), 2)})
