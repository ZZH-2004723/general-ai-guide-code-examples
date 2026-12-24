#!/usr/bin/env bash
python -m venv .venv && source .venv/bin/activate   # Windows 用 .venv\Scripts\activate
pip install openai anthropic
export OPENAI_API_KEY="sk-..."
export DEEPSEEK_API_KEY="sk-..."
