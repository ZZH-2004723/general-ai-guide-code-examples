# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 14 章正文片段（小节锚点 ch14-s02）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
# 依赖：pip install torch diffusers transformers accelerate pillow
# 完整脚本见 ch14/extra_sd_blip.py；纯 CPU 可跑但很慢
import torch
from PIL import Image
from diffusers import StableDiffusionPipeline
from transformers import BlipProcessor, BlipForConditionalGeneration

device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
steps = 30 if device != "cpu" else 10          # 20~50 步常见，CPU 演示降到 10 步
pipe("a cat reading a book, flat illustration", num_inference_steps=steps).images[0].save("cat.png")

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
inputs = processor(images=Image.open("cat.png").convert("RGB"), return_tensors="pt")
print(processor.decode(blip.generate(**inputs, max_new_tokens=30)[0], skip_special_tokens=True))
