# -*- coding: utf-8 -*-
# 实跑状态：C｜2026-12-29 未在离线隔离环境实跑通过（退出码 1）：ModuleNotFoundError: No module named 'rapidocr'；py_compile 通过
"""
第14章配套脚本：用现代 rapidocr 包对表格截图做传统 OCR，输出文字框坐标、识别文本与置信度，
作为与多模态大模型“整页读表”对照的基线。对应正文 14.4 与「动手试一试」。

安装依赖（注意新版包名与旧版的区别）：
  pip install rapidocr onnxruntime pillow
说明：旧包 rapidocr_onnxruntime 已停止更新（停留在 1.4.4 且不支持 Python 3.12+），
新包名是 rapidocr（本脚本使用新 API：result.txts / result.boxes / result.scores）。
运行：
  python -X utf8 ch14/extra_rapidocr_check.py --image demo.png --row-tol 15 --json out_ocr.json
核验说明：本机未安装 rapidocr / onnxruntime，未在本机复跑（脚本通过 py_compile 与逻辑审查）。
"""
import argparse
import json

from PIL import Image
from rapidocr import RapidOCR


def group_rows(boxes, txts, scores, row_tol: float):
    """按文字框中心 y 坐标聚成行（y 差不超过 row_tol 像素归一行），每行内按中心 x 从左到右排序。"""
    items = []
    for box, txt, sc in zip(boxes, txts, scores):
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        items.append({
            "cx": sum(xs) / len(xs),
            "cy": sum(ys) / len(ys),
            "text": str(txt),
            "score": round(float(sc), 4),
            "box": [[round(float(x), 1), round(float(y), 1)] for x, y in box],
        })
    items.sort(key=lambda it: (it["cy"], it["cx"]))
    rows = []
    for it in items:
        if rows and abs(it["cy"] - rows[-1]["cy_mean"]) <= row_tol:
            rows[-1]["items"].append(it)
            r = rows[-1]["items"]
            rows[-1]["cy_mean"] = sum(x["cy"] for x in r) / len(r)
        else:
            rows.append({"cy_mean": it["cy"], "items": [it]})
    for r in rows:
        r["items"].sort(key=lambda x: x["cx"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="RapidOCR 表格文字定位与识别基线")
    parser.add_argument("--image", default="demo.png", help="待识别表格截图路径（建议先遮住隐私字段）")
    parser.add_argument("--row-tol", type=float, default=15.0, help="判定同一行的 y 中心容差（像素）")
    parser.add_argument("--json", default="", help="可选：把结构化结果额外保存为 JSON 文件")
    args = parser.parse_args()

    # 提前检查图片存在且尺寸合理，便于新手排错
    img = Image.open(args.image)
    print(f"输入图像: {args.image}, 尺寸: {img.size}, 模式: {img.mode}")

    ocr = RapidOCR()
    result = ocr(args.image)
    if result is None or result.txts is None or len(result.txts) == 0:
        print("未检测到文字：请检查图片是否模糊、分辨率过低或文字区域对比度不足。")
        return

    rows = group_rows(result.boxes, result.txts, result.scores, args.row_tol)
    out_obj = {"image": args.image, "row_tol": args.row_tol, "rows": []}
    print(f"共识别出 {len(result.txts)} 个文本片段，按 y 容差 {args.row_tol} 聚为 {len(rows)} 行：")
    for ri, row in enumerate(rows):
        cells_txt = [it["text"] for it in row["items"]]
        cells_info = [(round(it["cx"], 1), it["score"]) for it in row["items"]]
        print(f"第{ri + 1}行: {'  ;  '.join(cells_txt)}")
        print(f"   (中心x, 置信度)={cells_info}")
        out_obj["rows"].append({"cells": row["items"]})

    low_conf = [it["text"] for r in rows for it in r["items"] if it["score"] < 0.85]
    if low_conf:
        print(f"提示：以下 {len(low_conf)} 个片段置信度低于 0.85，建议优先人工对照原图：{low_conf}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, ensure_ascii=False, indent=2)
        print(f"已写出结构化 OCR 结果到 {args.json}（注意：上面分隔符仅为终端展示，结构化行内单元格列表见 JSON）")


if __name__ == "__main__":
    main()
