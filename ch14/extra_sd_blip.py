# -*- coding: utf-8 -*-
# 实跑状态：C｜2026-12-29 未在离线隔离环境实跑通过（退出码 1）：ModuleNotFoundError: No module named 'torch'；py_compile 通过
"""
第14章配套脚本：Stable Diffusion 文生图（原稿 14.2 代码块一）与 BLIP 图像描述（代码块二）。
完整保留原稿两段脚本的模型加载与推理逻辑，并合并为可命令行切换的单文件。

依赖：pip install torch diffusers transformers accelerate pillow
运行条件：首次运行自动从 Hugging Face 下载模型权重（Stable Diffusion v1-5 数 GB、BLIP-base 约 1GB），
需可访问模型仓库的网络；有 NVIDIA GPU（建议显存 >= 6GB）显著更快，纯 CPU 也可运行但每步很慢。
运行示例：
  python -X utf8 ch14/extra_sd_blip.py --task sd --prompt "a cat reading a book, flat illustration" --steps 20
  python -X utf8 ch14/extra_sd_blip.py --task blip --image cat.png
核验说明：本机未安装 torch / diffusers / transformers，未在本机复跑（脚本通过 py_compile 与逻辑审查）。
"""
import argparse

import torch
from PIL import Image


def pick_device() -> tuple[str, torch.dtype]:
    """自动选择 CUDA / Apple MPS / CPU 及对应浮点精度（CUDA 半精度省显存，其他保持 fp32 稳妥）。"""
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def run_stable_diffusion(prompt: str, steps: int, out: str, model_id: str) -> None:
    from diffusers import StableDiffusionPipeline

    device, dtype = pick_device()
    print(f"SD 推理设备: {device}, dtype: {dtype}, 模型: {model_id}, 步数: {steps}")
    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype).to(device)
    image = pipe(prompt, num_inference_steps=steps).images[0]
    image.save(out)
    print(f"已保存文生图结果: {out}")


def run_blip_caption(image_path: str, max_new_tokens: int, model_id: str) -> None:
    from transformers import BlipForConditionalGeneration, BlipProcessor

    processor = BlipProcessor.from_pretrained(model_id)
    model = BlipForConditionalGeneration.from_pretrained(model_id)
    model.eval()
    raw_image = Image.open(image_path).convert("RGB")
    inputs = processor(raw_image, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens)
    caption = processor.decode(out[0], skip_special_tokens=True)
    print(f"BLIP 描述结果（{image_path}）: {caption}")
    print("提醒：BLIP 只输出一句英文概况，不负责精确 OCR 或逐行表格结构还原。")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stable Diffusion 文生图与 BLIP 图像描述")
    parser.add_argument("--task", choices=["sd", "blip", "both"], default="sd")
    parser.add_argument("--prompt", default="a cat reading a book, flat illustration")
    parser.add_argument("--steps", type=int, default=20, help="扩散采样步数（正文常用 20~50）")
    parser.add_argument("--out", default="cat.png", help="SD 生成图片保存路径")
    parser.add_argument("--image", default="cat.png", help="BLIP 读取的图片路径（默认同上）")
    parser.add_argument("--sd-model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--blip-model", default="Salesforce/blip-image-captioning-base")
    args = parser.parse_args()

    if args.task in ("sd", "both"):
        run_stable_diffusion(args.prompt, args.steps, args.out, args.sd_model)
    if args.task in ("blip", "both"):
        run_blip_caption(args.image if args.task == "blip" else args.out, 30, args.blip_model)


if __name__ == "__main__":
    main()
