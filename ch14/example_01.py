# 第14章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：import torch
# 依赖：diffusers、torch（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第14章对应段落
# 实跑状态：C｜需联网下载模型权重，本环境未实跑下载与推理（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 安装依赖：pip install torch transformers diffusers accelerate（首次运行需联网下载数 GB 模型权重，请预留磁盘与时间）
import torch
from diffusers import StableDiffusionPipeline

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
dtype = torch.float16 if device == "cuda" else torch.float32
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=dtype
).to(device)

# 去噪步数：20～50 步常见；CPU 演示降到 10 步换等待时间
steps = 30 if device != "cpu" else 10
image = pipe("a cat reading a book, flat illustration", num_inference_steps=steps).images[0]
image.save("cat.png")
print("已保存生成图片：cat.png（当前运行设备：", device, "）")
