# 第21章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：from datasets import Dataset
# 依赖：datasets、transformers、trl（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第21章对应段落
# 实跑状态：C｜需联网下载模型权重，本环境未实跑下载与推理（核验日期 2026-12-24）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

model_name = "Qwen/Qwen2.5-0.5B-Instruct"  # 演示型号；复现以官方仓库当期模型为准

model = AutoModelForCausalLM.from_pretrained(model_name)
# 冻结的初始参考模型副本，不参与梯度更新
ref_model = AutoModelForCausalLM.from_pretrained(model_name)
ref_model.eval()
for param in ref_model.parameters():
    param.requires_grad_(False)
tokenizer = AutoTokenizer.from_pretrained(model_name)

data = Dataset.from_dict({
    "prompt": ["如何拒绝朋友的借钱请求？"],
    "chosen": ["理解你的处境，但我最近手头也紧张，抱歉帮不上忙。"],
    "rejected": ["我不知道，你自己想办法吧。"],
})

trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    processing_class=tokenizer,  # 部分旧版 TRL 参数名为 tokenizer
    train_dataset=data,
    args=DPOConfig(
        beta=0.1,
        num_train_epochs=1,
        learning_rate=5e-7,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        output_dir="./dpo-out",
    ),
)
trainer.train()
