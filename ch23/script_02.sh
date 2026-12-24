#!/usr/bin/env bash
export API_KEY="test-gateway-key" UPSTREAM_API_KEY="local-no-key"
export UPSTREAM_URL="http://localhost:8000/v1/chat/completions"
export UPSTREAM_MODEL="$MODEL" RATE_LIMIT_PER_MIN=600
uvicorn gateway:app --port 9000
