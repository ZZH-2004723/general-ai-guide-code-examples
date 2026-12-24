# 第13章 · 示例 example_03 · 来源：新版完整正文对应小节
# 功能：from ultralytics import YOLO
# 依赖：ultralytics（参考版本见 ../requirements.lock.txt）
# 运行：python example_03.py
# 预期输出：见书稿第13章对应段落
# 实跑状态：C｜需安装 ultralytics 并下载检测权重，本环境未实跑（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 运行前：pip install ultralytics（首次运行会自动下载 yolov8n.pt 权重，几 MB 到十几 MB）
from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # 首次运行自动下载 nano 轻量检测模型
results = model("https://ultralytics.com/images/bus.jpg")  # 需联网拉取官方示例图；也可换成本地照片路径
results[0].show()  # 弹出画好检测框的图片窗口；想保存用 results[0].save("result.jpg")
