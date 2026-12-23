# 第4章 · 示例01 · 来源：主稿第477行
# 功能：tasks = {
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第4章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14，EXIT=0；按总分降序输出三项任务）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
tasks = {
    "写周报": (3, 5, 4),
    "整理会议纪要": (4, 4, 5),
    "回复常规邮件": (5, 5, 3),
}
# 三项分别代表 讨厌 / 重复 / 没时间，分数 1-5
ranked = sorted(tasks.items(), key=lambda x: sum(x[1]), reverse=True)
for name, scores in ranked:
    print(f"{name}: 总分 {sum(scores)}，明细 {scores}")
