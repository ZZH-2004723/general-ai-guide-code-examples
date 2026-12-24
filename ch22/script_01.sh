#!/usr/bin/env bash
MODEL="qwen2.5:7b"   # 示例模型标签；请换成 Ollama 官方库中适配你显存容量的模型标签
ollama pull "$MODEL" # 1. 拉取模型文件到本地
ollama run "$MODEL"  # 2. 启动本地对话（先测离线效果）
ollama list          # 3. 查看已下载的模型列表与大小
ollama show "$MODEL" # 4. 查看模型详情、参数量与上下文参数
ollama rm "$MODEL"   # 5. 删除不再需要的模型释放硬盘空间
