# 第22章 · 示例01 · 来源：主稿第2981行
# 功能：ollama pull qwen2.5:7b        # 拉取模型
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：bash example_01.sh   # Windows 用 Git Bash 或 WSL
# 预期输出：见书稿第22章对应段落
# 实跑状态：C｜需本地 Ollama 服务，本环境未实跑；含旧模型名（D 类历史标注，不保证当期可用）（检查日期 2026-12-21）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
ollama pull qwen2.5:7b        # 拉取模型
ollama run qwen2.5:7b         # 命令行对话
ollama list                   # 列出已装模型
ollama show qwen2.5:7b        # 查看详情
ollama rm qwen2.5:7b          # 删除模型
