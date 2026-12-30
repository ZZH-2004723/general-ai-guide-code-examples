# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 3 章正文片段（小节锚点 ch03-s01）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
# 安装依赖：pip install tiktoken
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
print(len(enc.encode("人工智能正在改变写作方式")))
