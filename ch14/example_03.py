# 第14章 · 示例 example_03 · 来源：新版完整正文对应小节
# 功能：RapidOCR 3.x 文字识别（打印文本与置信度）
# 依赖：rapidocr_onnxruntime（参考版本见 ../requirements.lock.txt）
# 运行：python example_03.py
# 预期输出：见书稿第14章对应段落
# 实跑状态：B｜已更新为官方 rapidocr（3.x）现行 API（from rapidocr import RapidOCR），py_compile 通过；旧包 rapidocr_onnxruntime 不再推荐
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 运行前：pip install rapidocr_onnxruntime（纯 CPU 可跑；自备截图命名为 demo.png 放到脚本同目录）
# 运行前：pip install rapidocr onnxruntime（纯 CPU 可跑；自备截图命名为 demo.png 放到脚本同目录）
from rapidocr import RapidOCR

ocr = RapidOCR()
result = ocr("demo.png")
if len(result) > 0 and result.txts is not None:
    # 按文字框中心 y 坐标分行、每行内按 x 坐标从左到右排序，保留表格位置信息
    items = []
    for box, text, score in zip(result.boxes, result.txts, result.scores):
        cx = float(sum(pt[0] for pt in box) / len(box))
        cy = float(sum(pt[1] for pt in box) / len(box))
        items.append((cx, cy, text, float(score)))
    items.sort(key=lambda it: (round(it[1] / 15), it[0]))  # 15 像素内视作同一行（截图字号大时可调大）
    for cx, cy, text, score in items:
        print(f"[x={cx:.0f}, y={cy:.0f}] {text}  (置信度 {score:.2f})")
else:
    print("没有识别到文字，请检查图片。")
