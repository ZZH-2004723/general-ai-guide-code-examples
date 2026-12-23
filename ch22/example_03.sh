# 第22章 · 示例03 · 来源：主稿第3002行
# 功能：docker run -d -p 3000:8080 \
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：bash example_03.sh   # Windows 用 Git Bash 或 WSL
# 预期输出：见书稿第22章对应段落
# 实跑状态：C 需外部条件未实跑（2026-12-22 复核：Git Bash `bash -n` 语法检查通过；未安装 docker、无 \\.\pipe\docker_engine，3000/8080 与 Ollama 11434 端口均无监听，未执行）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
docker run -d -p 3000:8080 \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  -v open-webui:/app/backend/data \
  --name open-webui ghcr.io/open-webui/open-webui:main
