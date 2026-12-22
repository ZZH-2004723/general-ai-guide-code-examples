# 第15章 · 示例01 · 来源：主稿第1894行
# 功能：python -m venv .venv && source .venv/bin/activate   …
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：bash example_01.sh   # Windows 用 Git Bash 或 WSL
# 预期输出：见书稿第15章对应段落
# 实跑状态：B｜通过语法检查（py_compile），未做运行时验证（检查日期 2026-12-21）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
python -m venv .venv && source .venv/bin/activate   # Windows 用 .venv\Scripts\activate
pip install openai anthropic
export OPENAI_API_KEY="sk-..."
export DEEPSEEK_API_KEY="sk-..."
