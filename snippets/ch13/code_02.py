# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 13 章正文片段（小节锚点 ch13-s03）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
# 依赖：pip install ultralytics；完整脚本见 ch13/extra_yolo_detect.py
from ultralytics import YOLO

model = YOLO("yolov8n.pt")                    # 自动下载轻量权重
for conf in (0.25, 0.6):
    r = model("https://ultralytics.com/images/bus.jpg", conf=conf)[0]
    r.save(f"bus_conf_{conf}.jpg")            # 无窗口环境存盘查看
    print(conf, len(r.boxes), [round(float(b.conf), 2) for b in r.boxes])
