# 第21章 · 示例03 · 来源：主稿第2869行
# 功能：from datasets import Dataset
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_03.py
# 预期输出：见书稿第21章对应段落
# 实跑状态：D 历史示例（旧模型 Qwen2.5-0.5B-Instruct，正文已标历史；另需 GPU 与模型权重，未实跑；2026-12-22 核查）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
from datasets import Dataset
from trl import DPOTrainer, DPOConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
ref_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

# 每条样本：prompt + chosen（偏好回答）+ rejected（被拒回答）
data = Dataset.from_dict({
    "prompt":    ["如何拒绝朋友的借钱请求？"],
    "chosen":    ["理解你的处境，但我最近手头也紧张，抱歉帮不上忙。"],
    "rejected":  ["我不知道，你自己想办法吧。"],
})

trainer = DPOTrainer(
    model=model, ref_model=ref_model, processing_class=tokenizer,
    train_dataset=data,
    args=DPOConfig(beta=0.1, num_train_epochs=1, learning_rate=5e-7,
                   output_dir="./dpo-out"),
)
trainer.train()
