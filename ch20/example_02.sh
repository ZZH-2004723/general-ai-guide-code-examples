# 第20章 · 示例02 · 来源：主稿第2675行
# 功能：pip install unsloth transformers peft accelerate bit…
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：bash example_02.sh   # Windows 用 Git Bash 或 WSL
# 预期输出：见书稿第20章对应段落
# 实跑状态：C 需外部条件未实跑（2026-12-22 复核：Git Bash `bash -n` 语法检查通过；虽有 RTX 4060 GPU，但未安装 unsloth/peft/bitsandbytes 等依赖，未执行安装脚本）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
pip install unsloth transformers peft accelerate bitsandbytes datasets
