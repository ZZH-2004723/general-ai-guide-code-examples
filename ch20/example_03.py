# 第20章 · 示例03 · 来源：主稿第2679行
# 功能：from datasets import Dataset
# 依赖：见 ../requirements.lock.txt 与文件实际 import
# 运行：python example_03.py
# 预期输出：见书稿第20章对应段落
# 实跑状态：D 历史示例（旧基座 Qwen2.5-7B-Instruct-bnb-4bit，正文已标历史；另需 GPU/Unsloth，未实跑；2026-12-22 核查）
# 注意：模型名、API ID、价格为 2026-12 快照，调用前核对第6章价格与政策附表
from datasets import Dataset
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq
from unsloth import FastLanguageModel

# 4-bit QLoRA 加载 7B 基座；T4 16GB 与 24GB 显卡均可运行
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    max_seq_length=1024, dtype=None, load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

# 20 条演示样本：实际项目应替换为脱敏后的真实业务数据
pairs = [
    ("把会议记录整理成待办", "1. 小李：周五前交预算表。"),
    ("把投诉邮件分类并给处理建议", "类别：账单争议；建议：核对最近一次扣款并回复明细。"),
    ("把产品说明改写成三条卖点", "1. 免安装；2. 支持离线；3. 可导出通用格式。"),
    ("将这段口语转成正式通知", "兹定于周五下午三点召开项目例会，请准时参加。"),
    ("提取发票中的金额与日期", "金额：1280 元；日期：2026-03-12。"),
    ("把周报压缩成三行", "本周完成接口联调；发现缓存失效问题；下周补充回归测试。"),
    ("给客服回复写一句礼貌开头", "您好，感谢您的反馈，我们来帮您核实。"),
    ("把技术术语解释给非技术同事", "缓存就像手边的便签，常用内容不用每次都去仓库取。"),
    ("列出这份合同的三个待确认点", "1. 交付日期；2. 验收标准；3. 违约责任。"),
    ("把用户反馈按紧急程度排序", "紧急：无法登录；一般：界面错位；建议：增加深色模式。"),
    ("把五条意见合并成一条规则", "所有外部文件须先脱敏，再上传至公共模型服务。"),
    ("写出一段克制的催款提醒", "您好，账单已到期，方便时请安排付款，谢谢。"),
    ("把步骤说明改写成清单", "1. 备份原表；2. 导入新数据；3. 核对合计行。"),
    ("从简历中摘出工作年限", "工作年限：5 年。"),
    ("把长句拆成两条短句", "系统已恢复。请在十分钟后重新提交。"),
    ("为一页手册拟一个标题", "报销流程速查。"),
    ("指出这句话里缺少的关键信息", "缺少具体日期与负责人。"),
    ("把两个版本的代码差异写成说明", "新版将超时阈值从 5 秒调至 10 秒，并补充了重试日志。"),
    ("把调研结论写成一句建议", "建议先在小范围试点，再决定是否全面推广。"),
    ("将表格中的空值统一标记", "所有空值统一填为“待补充”。"),
]
samples = [{"text": f"### Instruction:\n{ins}\n\n### Response:\n{out}"} for ins, out in pairs]
ds = Dataset.from_list(samples).train_test_split(test_size=0.2, seed=42)

def tokenize(batch):
    out = tokenizer(batch["text"], truncation=True, max_length=1024)
    out["labels"] = out["input_ids"].copy()
    return out

ds = ds.map(tokenize, batched=True, remove_columns=["text"])
trainer = Trainer(
    model=model,
    args=TrainingArguments(
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        per_device_eval_batch_size=1, num_train_epochs=2, learning_rate=2e-5,
        gradient_checkpointing=True, fp16=True, optim="paged_adamw_8bit",
        eval_strategy="epoch", logging_steps=5, output_dir="./qlora-out",
    ),
    train_dataset=ds["train"], eval_dataset=ds["test"],
    data_collator=DataCollatorForSeq2Seq(tokenizer),
)
trainer.train()
model.save_pretrained("./qlora-adapter")   # 只保存 LoRA 适配器，几十 MB
tokenizer.save_pretrained("./qlora-adapter")
