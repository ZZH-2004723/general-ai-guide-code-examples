#!/usr/bin/env bash
# 在 ch23/ 目录运行：bash script_02.sh（启动前确保 Redis 已在 localhost:6379 运行）
export API_KEY="test-gateway-key" UPSTREAM_API_KEY="local-no-key"
export UPSTREAM_URL="http://localhost:8000/v1/chat/completions"
export UPSTREAM_MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}" RATE_LIMIT_PER_MIN=600
uvicorn gateway:app --port 9000
