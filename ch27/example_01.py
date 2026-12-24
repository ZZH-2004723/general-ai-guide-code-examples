# 第27章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：def cohen_kappa(a, b):
# 依赖：Python 标准库
# 运行：python example_01.py
# 预期输出：见书稿第27章对应段落（本次实跑摘要：Cohen's kappa = 0.58）
# 实跑状态：A｜在本环境隔离目录实跑通过（Python 3.12.14）（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
def cohen_kappa(a, b):
    n = len(a)
    assert n == len(b) and n > 0
    po = sum(x == y for x, y in zip(a, b)) / n  # 实际观察到的一致率
    labels = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in labels)  # 随机碰巧一致的概率之和
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

a = [1, 1, 0, 1, 0, 0, 1, 0, 1, 1]  # 原书示例标注者1（可换成 "合格"/"不合格" 等标签）
b = [1, 1, 0, 0, 0, 0, 1, 1, 1, 1]  # 标注者2
print(f"Cohen's kappa = {cohen_kappa(a, b):.2f}")
# 实际输出：Cohen's kappa = 0.58
