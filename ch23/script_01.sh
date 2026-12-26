#!/usr/bin/env bash
export MODEL="Qwen/Qwen2.5-7B-Instruct"
vllm serve "$MODEL" --port 8000
