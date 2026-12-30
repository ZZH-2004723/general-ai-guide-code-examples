# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 14 章正文片段（小节锚点 ch14-s02）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
# 依赖：pip install torch transformers pillow；完整脚本见 ch14/extra_clip_retrieval.py
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
images = [Image.open(p).convert("RGB") for p in ["cat.jpg", "dog.jpg"]]
labels = ["a photo of a cat", "a photo of a dog"]
with torch.no_grad():
    im = model.get_image_features(**proc(images=images, return_tensors="pt"))
    tx = model.get_text_features(**proc(text=labels, return_tensors="pt"))
    im, tx = im / im.norm(dim=-1, keepdim=True), tx / tx.norm(dim=-1, keepdim=True)
probs = (100.0 * im @ tx.T).softmax(dim=-1)   # row i = probabilities over labels
