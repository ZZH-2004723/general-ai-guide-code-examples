# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 12 章正文片段（小节锚点 ch12-s03）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
from transformers import pipeline

ner = pipeline("token-classification",
               model="uer/roberta-base-finetuned-cluener2020-chinese",
               aggregation_strategy="simple")  # merge B- and I- spans
for ent in ner("张三去北京参加人工智能大会"):
    print(ent["entity_group"], ent["word"].replace(" ", ""), round(float(ent["score"]), 2))

clf = pipeline("text-classification",
               model="distilbert-base-uncased-finetuned-sst-2-english")
print(clf("The movie was not good at all."))
