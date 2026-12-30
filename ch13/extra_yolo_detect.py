# -*- coding: utf-8 -*-
# 实跑状态：C｜2026-12-29 未在离线隔离环境实跑通过（退出码 1）：ModuleNotFoundError: No module named 'ultralytics'；py_compile 通过
"""第13章 · YOLO 目标检测与置信度门槛对照脚本（整理并增强自原稿动手试一试）。

相比原稿改动：默认保存标注图而非强制弹窗（无 GUI 的服务器环境也能跑），打印每类检出数量，
支持命令行传入本地图片路径与置信度阈值 conf，可一次跑两组 conf 对比误报与漏报变化。
依赖：pip install ultralytics（首次运行自动下载 yolov8n.pt 权重；默认示例图需联网，也可传本地照片路径）
运行：
    python extra_yolo_detect.py                                  # 默认官方 bus.jpg，conf=0.25
    python extra_yolo_detect.py --image your_street.jpg --compare-conf 0.6
核验状态：通过 py_compile 语法检查；未在本机复跑（当前 Python 环境缺依赖包 ultralytics，且未下载权重）。
"""
import argparse
from collections import Counter
from pathlib import Path

from ultralytics import YOLO


def run_once(model, image, conf, save_path):
    results = model(image, conf=conf)
    r = results[0]
    names = r.names
    counts = Counter()
    boxes_info = []
    for b in r.boxes:
        cls_id = int(b.cls.item())
        cname = names[cls_id]
        conf_val = float(b.conf.item())
        xyxy = [round(v, 1) for v in b.xyxy[0].tolist()]
        counts[cname] += 1
        boxes_info.append({"class": cname, "conf": round(conf_val, 3), "xyxy": xyxy})
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    r.save(filename=str(save_path))
    print(f"conf={conf} -> 共检出 {len(boxes_info)} 个框，分类统计={dict(counts)}，标注图已保存到 {save_path}")
    for item in boxes_info[:15]:
        print("  ", item)
    if len(boxes_info) > 15:
        print(f"  （其余 {len(boxes_info) - 15} 个框略去逐条打印，完整见保存图片与上面的分类计数）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="https://ultralytics.com/images/bus.jpg",
                        help="本地图片路径或图片 URL（默认 Ultralytics 官方 bus.jpg）")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--compare-conf", type=float, default=None, help="若指定，再跑一遍该阈值作对比")
    parser.add_argument("--save", default="result.jpg")
    args = parser.parse_args()

    model = YOLO("yolov8n.pt")
    run_once(model, args.image, args.conf, args.save)
    if args.compare_conf is not None:
        alt_save = str(Path(args.save).with_stem(Path(args.save).stem + f"_conf{args.compare_conf}"))
        run_once(model, args.image, args.compare_conf, alt_save)
