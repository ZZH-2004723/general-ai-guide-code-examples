# -*- coding: utf-8 -*-
# 实跑状态：C｜2026-12-29 未在离线隔离环境实跑通过（退出码 1）：ModuleNotFoundError: No module named 'torch'；py_compile 通过
"""
第14章配套脚本：CLIP 图文特征提取、零样本图像分类与以文搜图跨模态检索；附 BLIP 图文对照。
完整实现，无占位省略。对应正文 14.1、14.2（CLIP 对比学习共享向量空间与跨模态检索）。

依赖：pip install torch transformers pillow numpy
运行条件：首次运行从 Hugging Face 下载 openai/clip-vit-base-patch32（约 600MB）；
可自备若干本地图片路径，或使用 --synthetic 生成纯色/几何占位测试图验证形状与检索代码通路（注意：
合成纯色图没有真实物体语义，分类标签概率无物理意义，仅验证管线连通）。
运行示例：
  python -X utf8 ch14/extra_clip_retrieval.py --images cat.jpg dog.jpg --labels "一张猫的照片" "一张狗的照片"
  python -X utf8 ch14/extra_clip_retrieval.py --synthetic
核验说明：本机未安装 torch / transformers，未在本机复跑（脚本通过 py_compile 与逻辑审查）。
"""
import argparse

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"


def l2_normalize(feat: torch.Tensor) -> torch.Tensor:
    """行向量 L2 归一化：之后内积即余弦相似度。"""
    return feat / feat.norm(dim=-1, keepdim=True)


def build_synthetic_images() -> tuple[list[Image.Image], list[str]]:
    """生成两张几何测试图（非自然物体图，仅用于无外部图片时测试管线）。"""
    im1 = Image.new("RGB", (224, 224), (240, 240, 240))
    ImageDraw.Draw(im1).ellipse((50, 50, 170, 170), fill=(200, 40, 40))
    im2 = Image.new("RGB", (224, 224), (240, 240, 240))
    ImageDraw.Draw(im2).rectangle((50, 50, 170, 170), fill=(40, 40, 200))
    return [im1, im2], ["red circle", "blue rectangle"]


def main() -> None:
    parser = argparse.ArgumentParser(description="CLIP 特征提取与图文检索演示")
    parser.add_argument("--images", nargs="*", default=[], help="本地图片路径列表")
    parser.add_argument("--labels", nargs="*", default=["一张猫的照片", "一张狗的照片"],
                        help="零样本分类候选文本描述")
    parser.add_argument("--queries", nargs="*", default=["a cat", "a dog"],
                        help="以文搜图查询文本")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--synthetic", action="store_true", help="使用程序生成的几何图测试管线")
    args = parser.parse_args()

    if args.synthetic or not args.images:
        images, names = build_synthetic_images()
        names_label = ", ".join(names)
        print(f"使用合成测试图（{names_label}），仅验证管线形状与相似度计算。")
    else:
        images = [Image.open(p).convert("RGB") for p in args.images]
        print(f"载入 {len(images)} 张本地图片。")

    model = CLIPModel.from_pretrained(args.model)
    processor = CLIPProcessor.from_pretrained(args.model)
    model.eval()

    # 1. 图像特征提取：pixel_values -> image_embeds（基维投影后共享空间向量）
    with torch.no_grad():
        img_inputs = processor(images=images, return_tensors="pt")
        img_feat = l2_normalize(model.get_image_features(**img_inputs))

        # 2. 候选文本特征与零样本分类
        labels = args.labels if len(args.labels) >= 2 else ["一张猫的照片", "一张狗的照片"]
        txt_inputs = processor(text=labels, return_tensors="pt", padding=True)
        txt_feat = l2_normalize(model.get_text_features(**txt_inputs))
        # CLIP 自带 logit_scale 温度缩放参数（在对比学习中学习得到）
        logit_scale = model.logit_scale.exp().item()
        logits_per_image = logit_scale * (img_feat @ txt_feat.T)
        probs = logits_per_image.softmax(dim=-1).numpy()

    print(f"图像特征矩阵形状: {tuple(img_feat.shape)}，文本特征矩阵形状: {tuple(txt_feat.shape)}")
    for i in range(len(images)):
        best = int(probs[i].argmax())
        print(f"图片 {i} 零样本分类概率: {np.round(probs[i], 4).tolist()} -> 最匹配标签「{labels[best]}」")

    # 3. 以文搜图：查询向量与每张图向量算余弦相似度并排序（与 12.1 向量检索同原理，只是跨模态）
    queries = args.queries if args.queries else ["a cat"]
    with torch.no_grad():
        q_inputs = processor(text=queries, return_tensors="pt", padding=True)
        q_feat = l2_normalize(model.get_text_features(**q_inputs))
        sim = (q_feat @ img_feat.T).numpy()
    for qi, q in enumerate(queries):
        ranking = np.argsort(-sim[qi]).tolist()
        print(f"查询「{q}」的图文相似度排序: 图片序号={ranking}, 相似度={np.round(sim[qi][ranking], 4).tolist()}")
    print("说明：零样本分数是候选标签间的相对概率，受候选措辞影响，不等于校准后的真实正确率。")


if __name__ == "__main__":
    main()
