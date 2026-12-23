# 第27章 · 示例01 · 来源：主稿第3705行
# 功能：def cohens_kappa(a, b):
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第27章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14，EXIT=0；Cohen's kappa = 0.58）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
# 计算 Cohen's kappa：衡量两名标注者的一致性
def cohens_kappa(a, b):
    n = len(a)
    agree = sum(1 for x, y in zip(a, b) if x == y) / n
    pa = sum(1 for x in a if x == 1) / n
    pb = sum(1 for x in b if x == 1) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (agree - pe) / (1 - pe) if pe != 1 else 1.0

rater1 = [1, 1, 0, 1, 0, 0, 1, 0, 1, 1]
rater2 = [1, 1, 0, 0, 0, 0, 1, 1, 1, 1]
print(f"Cohen's kappa = {cohens_kappa(rater1, rater2):.2f}")  # 一致性参考
