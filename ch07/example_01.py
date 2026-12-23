# 第7章 · 示例01 · 来源：主稿第888行
# 功能：def build_prompt(task, context="", material="", outp…
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第7章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14，EXIT=0；打印含任务/背景/输出要求/限制条件的完整 prompt）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
def build_prompt(task, context="", material="", output="", rules=""):
    parts = [f"任务：{task}"]
    if context:  parts.append(f"背景：{context}")
    if material: parts.append(f"资料：\n{material}")
    if output:   parts.append(f"输出要求：{output}")
    rules = "信息不足先询问，不要编造。" + rules
    parts.append(f"限制条件：{rules}")
    return "\n\n".join(parts)

print(build_prompt(
    task="写一封请假邮件",
    context="发给项目负责人，明天体检需请假一天",
    output="正式但简洁，不超过150字",
))
