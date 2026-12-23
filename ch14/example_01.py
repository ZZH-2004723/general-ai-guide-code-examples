# 第14章 · 示例01 · 来源：主稿第1796行
# 功能：from transformers import pipeline
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第14章对应段落
# 实跑状态：C 需外部条件未实跑（2026-12-22 复核：nvidia-smi 见 RTX 4060 Laptop 8GB / CUDA UMD 13.3，但本环境 torch 2.16.0+cpu 的 cuda_available=False、diffusers 未安装且缺少示例所需 photo.jpg；仅做 py_compile 语法检查，未下载 BLIP/SD 权重，未实跑）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
from transformers import pipeline

# ① 图生文：给一张图，让模型描述它（也能做简单 OCR / 图表理解）
captioner = pipeline("image-to-text",
                     model="Salesforce/blip-image-captioning-base")
print(captioner("photo.jpg")[0]["generated_text"])

# ② 文生图：扩散模型逐步去噪（本地需 GPU，首次会下载权重）
from diffusers import StableDiffusionPipeline
import torch
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16
).to("cuda")
image = pipe("a cat reading a book, flat illustration",
             num_inference_steps=30).images[0]   # 30 步去噪
image.save("cat.png")
