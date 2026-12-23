# 第1章 · 示例01 · 来源：主稿第144行
# 功能：known = {
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第1章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14，EXIT=0；输出：中国首都→北京，未知问题答42，演示幻觉）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
# 一个"会编造"的伪 AI：只在知识库里查，查不到就瞎编
known = {
    "中国首都": "北京",
    "光速(km/s)": "约 30 万公里/秒",
}

def pseudo_ai(question):
    if question in known:
        return known[question]
    # 不知道也照样给出自信的回答 —— 幻觉的本质
    return f"根据我的知识，{question} 的答案是 42。"

for q in ["中国首都", "太阳表面温度", "下一届世界杯冠军"]:
    print(f"问：{q}\n答：{pseudo_ai(q)}\n")
