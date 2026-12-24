# 第14章 · 示例 example_03 · 来源：新版完整正文对应小节
# 功能：from rapidocr_onnxruntime import RapidOCR
# 依赖：rapidocr_onnxruntime（参考版本见 ../requirements.lock.txt）
# 运行：python example_03.py
# 预期输出：见书稿第14章对应段落
# 实跑状态：B｜已通过 compile 语法检查；教学片段按上下文使用未独立整段运行（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 运行前：pip install rapidocr_onnxruntime（纯 CPU 可跑；自备截图命名为 demo.png 放到脚本同目录）
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()
result, _ = ocr("demo.png")
if result:
    for box, text, score in result:
        print(f"{text}  (置信度 {score:.2f})")
else:
    print("没有识别到文字，请检查图片。")
