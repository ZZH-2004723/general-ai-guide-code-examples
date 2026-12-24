# 第14章 · 示例 example_02 · 来源：新版完整正文对应小节
# 功能：from PIL import Image
# 依赖：PIL、transformers（参考版本见 ../requirements.lock.txt）
# 运行：python example_02.py
# 预期输出：见书稿第14章对应段落
# 实跑状态：C｜需联网下载模型权重，本环境未实跑下载与推理（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# 图生文（英文图像描述）：给刚生成的 cat.png 写一句英文短句概括
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
img = Image.open("cat.png").convert("RGB")
inputs = processor(images=img, return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=30)
print("BLIP 描述：", processor.decode(out[0], skip_special_tokens=True))
