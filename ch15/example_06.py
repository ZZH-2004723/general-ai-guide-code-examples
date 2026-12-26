# 第15章 · 示例 example_06 · 来源：新版完整正文对应小节
# 功能：from anthropic import Anthropic
# 依赖：anthropic（参考版本见 ../requirements.lock.txt）
# 运行：python example_06.py
# 预期输出：见书稿第15章对应段落
# 实跑状态：C｜需 anthropic 包、ANTHROPIC_API_KEY 与 ANTHROPIC_MODEL 环境变量及网络调用；已补 import os 修复 NameError
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
import os
from anthropic import Anthropic
message = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]).messages.create(
    model=os.environ["ANTHROPIC_MODEL"], max_tokens=300,
    system="回答不超过三句话",
    messages=[{"role": "user", "content": "什么是 Messages API？"}],
)
print("".join(b.text for b in message.content if getattr(b, "type", None) == "text"))
