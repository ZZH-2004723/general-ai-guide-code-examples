# 第22章 · 示例03 · 来源：主稿第3002行
# 功能：docker run -d -p 3000:8080 \
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：bash example_03.sh   # Windows 用 Git Bash 或 WSL
# 预期输出：见书稿第22章对应段落
# 实跑状态：B｜通过语法检查（py_compile），未做运行时验证（检查日期 2026-12-21）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
docker run -d -p 3000:8080 \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  -v open-webui:/app/backend/data \
  --name open-webui ghcr.io/open-webui/open-webui:main
