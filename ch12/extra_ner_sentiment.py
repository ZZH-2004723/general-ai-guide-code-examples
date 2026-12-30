# -*- coding: utf-8 -*-
# 实跑状态：C｜2026-12-29 未在离线隔离环境实跑通过（退出码 1）：ModuleNotFoundError: No module named 'transformers'；py_compile 通过
"""第12章 · 中文命名实体识别（NER）与英文/中文情感分类、少样本提示对照脚本（整理自原稿 12.3 与动手试一试）。

依赖：pip install transformers torch（首次运行自动联网下载数百 MB 模型权重，普通 CPU 可推理）
运行：
    python extra_ner_sentiment.py --task all
    python extra_ner_sentiment.py --task ner
    python extra_ner_sentiment.py --task sentiment
核验状态：通过 py_compile 语法检查；未在本机复跑（当前 Python 环境缺依赖包 torch、transformers 且离线无法下载权重）。
原稿曾在 transformers 5.27 记录过参考现象，详见 online/lab_results_ch10_14.md 的区分说明。
"""
import argparse

# CLUENER 原生标签映射为常见 PER/LOC/ORG 命名；这是本书映射，不是模型原生输出标签
LABEL_MAP = {"name": "PER", "address": "LOC", "organization": "ORG", "company": "ORG"}

ZERO_SHOT_PROMPT = "请判断下面这句话的情感倾向（正面/负面/中性），只回答一个词：“物流很快，包装也很严实，下次还会再来。”"

FEWSHOT_PROMPT = (
    "判断情感（只回答：正面 / 负面 / 中性）：\n"
    "“很好用” -> 正面\n"
    "“太失望了” -> 负面\n"
    "“效果超出预期” ->"
)

CLASSIFY_PROMPT = (
    "请把用户评论分成“好评 / 差评 / 中立”三类，只输出类别名。\n"
    "【示例 1】“很好用，会回购” -> 好评\n"
    "【示例 2】“太差了，根本不能用” -> 差评\n"
    "【示例 3】“一般般，不好也不坏” -> 中立\n"
    "请判断：“物流很快但包装破了，总体来说一般。”"
)


def run_ner():
    from transformers import pipeline

    ner = pipeline(
        "token-classification",
        model="uer/roberta-base-finetuned-cluener2020-chinese",
        aggregation_strategy="simple",  # 自动合并 B-XXX 与 I-XXX，输出字段为 entity_group
    )
    raw = ner("张三去北京参加人工智能大会")
    print("== NER（CLUENER 微调 RoBERTa）==")
    for ent in raw:
        print({
            "entity": LABEL_MAP.get(ent["entity_group"], ent["entity_group"]),
            "cluener_label": ent["entity_group"],
            "word": ent["word"].replace(" ", ""),  # 子词拼接可能夹带空格，入库前清理
            "start": ent["start"],
            "end": ent["end"],
            "score": round(float(ent["score"]), 2),
        })


def run_sentiment():
    from transformers import pipeline

    clf = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english")
    print("== 英文情感基线（SST-2 微调的 DistilBERT，只擅长英文影评）==")
    print("This tutorial made transformers click for me.", "->", clf("This tutorial made transformers click for me."))

    sentences = [
        "The movie was not good at all.",          # 英文负面基线，预期 NEGATIVE
        "物流很快，包装也很严实，下次还会再来。",      # 中文明确好评（分布外输入）
        "质量太差了，用两天就坏了，非常失望。",        # 中文明确差评
        "物流很快但包装破了，总体来说一般。",          # 中文褒贬混合
        "价格不贵，凑合能用。",                        # 中文口语化评价
    ]
    print("== 跨语言分布外对照（同一英文模型直接读中文）==")
    for s in sentences:
        print(s, "->", clf(s))

    print("== 提示词方案（复制到任意中文大模型聊天框，不改模型权重）==")
    print("[零样本]\n" + ZERO_SHOT_PROMPT)
    print("[少样本]\n" + FEWSHOT_PROMPT)
    print("[三分类少样本]\n" + CLASSIFY_PROMPT)
    print("提示：少样本版本删掉全部【示例】行即退化为零样本；请对比两种提示的分类正确句数与调用成本。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["all", "ner", "sentiment"], default="all")
    args = parser.parse_args()
    if args.task in ("all", "ner"):
        run_ner()
    if args.task in ("all", "sentiment"):
        run_sentiment()
