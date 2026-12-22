# 第2章 · 示例01 · 来源：主稿第246行
# 功能：import time
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第2章对应段落
# 实跑状态：B｜通过语法检查（py_compile），未做运行时验证（检查日期 2026-12-21）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
import time

answer = "人工智能的本质是预测下一个字"

for ch in answer:
    print(ch, end="", flush=True)
    time.sleep(0.08)  # 模拟网络逐字返回
print()
