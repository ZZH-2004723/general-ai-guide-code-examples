# 第22章 · 示例02 · 来源：主稿第2993行
# 功能：curl http://localhost:11434/api/generate -d '{
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：bash example_02.sh   # Windows 用 Git Bash 或 WSL
# 预期输出：见书稿第22章对应段落
# 实跑状态：D 历史示例（curl 中 qwen2.5:7b 为旧模型，正文已标历史；另需本地 Ollama 11434 端口，未实跑；2026-12-22 核查）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
curl http://localhost:11434/api/generate -d '{
  "model": "qwen2.5:7b",
  "prompt": "用一句话解释什么是量化"
}'
