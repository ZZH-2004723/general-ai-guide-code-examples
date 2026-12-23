# 第25章 · 示例01 · 来源：主稿第3434行
# 功能：def bias_check(pass_rate_group_a, pass_rate_group_b,…
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_01.py
# 预期输出：见书稿第25章对应段落
# 实跑状态：A 已实跑（2026-12-22，Python 3.12.14，PYTHONIOENCODING=utf-8，EXIT=0；输出偏见预警与安全检查清单）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
# 偏见初筛：差异阈值只是内部预警线，并非法定标准；须结合样本量与人工复核
def bias_check(pass_rate_group_a, pass_rate_group_b, threshold=0.20):
    diff = abs(pass_rate_group_a - pass_rate_group_b)
    if diff > threshold:
        return f"⚠️ 通过率差异 {diff:.0%} 超过预警线 {threshold:.0%}，请人工复核"
    return "通过率差异未触及预警线，仍须结合样本量复核"

print(bias_check(0.72, 0.45))  # 输出：⚠️ 通过率差异 27% 超过 20%

# 使用前安全检查清单
CHECKLIST = [
    "我粘贴的内容是否含身份信息或商业机密？",
    "我是否用企业版/本地/脱敏保护了隐私？",
    "AI 给出的事实、引用是否逐条核实？",
    "我是否把 AI 当顾问，自己做最终决定？",
]
for item in CHECKLIST:
    print(f"[ ] {item}")
