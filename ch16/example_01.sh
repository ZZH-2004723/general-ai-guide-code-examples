# 第16章 · 示例01 · 来源：主稿第2071行
# 功能：pip install langchain-community langchain-text-split…
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：bash example_01.sh   # Windows 用 Git Bash 或 WSL
# 预期输出：见书稿第16章对应段落
# 实跑状态：D 历史示例（旧模型 qwen2.5:7b，正文已标历史；另需 Ollama 服务联网拉取，未实跑；2026-12-22 核查）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
pip install langchain-community langchain-text-splitters langchain-huggingface langchain-ollama chromadb pypdf sentence-transformers
ollama pull qwen2.5:7b
