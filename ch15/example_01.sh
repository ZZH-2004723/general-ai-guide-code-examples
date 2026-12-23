# 第15章 · 示例01 · 来源：主稿第1894行
# 功能：python -m venv .venv && source .venv/bin/activate   …
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：bash example_01.sh   # Windows 用 Git Bash 或 WSL
# 预期输出：见书稿第15章对应段落
# 实跑状态：C 需外部条件未实跑（2026-12-22 复核：Git Bash `bash -n` 语法检查通过；环境初始化脚本仍需联网 pip 安装 openai/anthropic 并配置密钥，未执行、未输入密钥）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
python -m venv .venv && source .venv/bin/activate   # Windows 用 .venv\Scripts\activate
pip install openai anthropic
export OPENAI_API_KEY="sk-..."
export DEEPSEEK_API_KEY="sk-..."
