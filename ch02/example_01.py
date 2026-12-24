# 第2章 · 示例01 · 来源：主稿第246行
# 功能：import time
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第2章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14，EXIT=0；逐字符演示打印“人工智能的本质是预测下一个字”）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
import time

answer = "人工智能的本质是预测下一个字"

for ch in answer:
    print(ch, end="", flush=True)
    time.sleep(0.08)  # 演示效果：把每个Token逐字打印出来
print()
