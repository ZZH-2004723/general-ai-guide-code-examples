# 第4章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：tasks = {
# 依赖：Python 标准库
# 运行：python example_01.py
# 预期输出：见书稿第4章对应段落（本次实跑摘要：整理会议纪要: 优先级得分 40.00，四维明细 (4, 4, 5, 2) | 写周报: 优先级得分 24.00，四维明细 (4, 3, 4, 2) | 回复含报价的客户邮件: 优先级得分 9.00，四维明细 (5, 3）
# 实跑状态：A｜在本环境隔离目录实跑通过（Python 3.12.14）（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
# 四个数字依次代表：频率、单次耗时、可验证程度、风险（均按 1-5 分打分）
tasks = {
    "写周报": (4, 3, 4, 2),
    "整理会议纪要": (4, 4, 5, 2),
    "回复含报价的客户邮件": (5, 3, 3, 5),
    "给绝版老照片上色": (1, 2, 3, 1),
}

def score_task(freq, duration, verifiable, risk):
    return freq * duration * verifiable / risk

ranked = sorted(tasks.items(), key=lambda x: score_task(*x[1]), reverse=True)
# 分数越高越值得优先试点'AI起草、人工验收'，不代表可以直接无人值守全自动
for name, dims in ranked:
    score = score_task(*dims)
    print(f"{name}: 优先级得分 {score:.2f}，四维明细 {dims}")
