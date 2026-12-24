# 第20章 · 示例 example_01 · 来源：新版完整正文对应小节
# 功能：from datasets import Dataset
# 依赖：datasets、transformers、unsloth（参考版本见 ../requirements.lock.txt）
# 运行：python example_01.py
# 预期输出：见书稿第20章对应段落
# 实跑状态：C｜需联网下载模型权重，本环境未实跑下载与推理（核验日期 2026-12-23）
# 注意：模型名、API ID、价格为写作时示例快照，调用前核对第6章当期说明与官网文档
from datasets import Dataset
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B-Instruct-bnb-4bit",  # 历史示例模型标识，复现以官方仓库当期为准
    max_seq_length=1024, dtype=None, load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

# 三元组 (instruction, input, output)：input 必须给真实材料，输出数字才有原文依据
samples = [
    ("提取发票中的金额与日期", "发票：开票日期 2026-03-12，价税合计 ¥1280.00。",
     "金额：1280 元；日期：2026-03-12。"),
    ("提取发票中的金额与日期", "电子发票：日期 2026-03-15，含税金额 ¥560.00。",
     "金额：560 元；日期：2026-03-15。"),
    ("把会议记录整理成待办", "周三例会：小李周五交预算表，老张周四评审扩容方案。",
     "1. 小李：周五交预算表；2. 老张：周四评审扩容方案。"),
    ("把投诉邮件分类并给处理建议", "客户来信：连续两个月被双倍扣款，客服三次未回复，请立即退款。",
     "类别：重复扣费；建议：核对近两月流水，24 小时内退还多扣金额。"),
    ("把产品说明改写成三条卖点", "软件免安装即开即用，断网也能运行，支持导出 PDF 和 Excel。",
     "1. 免安装；2. 支持离线使用；3. 可导出 PDF 与 Excel。"),
    ("将口语转成正式通知", "各位注意，周五下午三点三楼会议室开会，别迟到。",
     "兹定于本周五下午三时在三楼会议室召开例会，请准时出席。"),
    ("把周报压缩成三行", "本周完成订单接口联调，修复缓存失效导致的查询异常，下周做边界回归测试。",
     "1. 完成订单联调；2. 修复缓存异常；3. 下周开展边界回归。"),
    ("写一句客服礼貌开头", "用户付款后一直没收到发货通知，情绪着急。",
     "您好，理解您等待发货的心情，我们立即为您核实订单状态。"),
    ("把长句拆成短句", "数据库主库已完成切换且后台任务恢复，请十分钟后重新登录提交表单。",
     "数据库主库切换已完成。请在十分钟后重新登录并提交表单。"),
    ("为差旅说明拟标题", "本页说明出差申请、机票预订、住宿上限和报销单据提交流程。",
     "差旅与报销流程指南"),
    ("列出合同待确认点", "合同：8 月 1 日前交货，验收后 10 日内付款，逾期每日赔万分之五。",
     "1. 8 月 1 日能否交货；2. 验收标准是什么；3. 逾期赔付是否合理。"),
    ("写一句克制的催款提醒", "客户 5000 元账单 3 月 10 日到期，今天 3 月 13 日，微信提醒语气轻一些。",
     "您好，5000 元账单已于 3 月 10 日到期，方便时请安排付款；若已转账请忽略。"),
]

def format_sample(s):
    ins, inp, out = s
    user_text = ins if not inp else f"{ins}\n\n材料：\n{inp}"
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text},
         {"role": "assistant", "content": out}],
        tokenize=False, add_generation_prompt=False
    )

ds_raw = Dataset.from_list([{"text": format_sample(s)} for s in samples])
# 12 条按 20% 切出的 3 条验证样本仅示意跑通流程（样本太少，loss 波动大不足以判断过拟合）；
# 正式训练应按 10%～20% 留出充足独立验证集
ds = ds_raw.train_test_split(test_size=0.2, seed=42)

def tokenize(batch):
    out = tokenizer(batch["text"], truncation=True, max_length=1024)
    out["labels"] = [ids.copy() for ids in out["input_ids"]]
    return out

ds_tok = ds.map(tokenize, batched=True, remove_columns=["text"])
trainer = Trainer(
    model=model,
    args=TrainingArguments(
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        per_device_eval_batch_size=1, num_train_epochs=2, learning_rate=2e-5,
        gradient_checkpointing=True,
        fp16=True,  # 若显卡支持 BF16（RTX 30/40 系或 A100）优先改 bf16=True，动态范围更大更稳（见第22.2节）
        optim="paged_adamw_8bit",
        eval_strategy="epoch", logging_steps=5, output_dir="./qlora-out",
    ),
    train_dataset=ds_tok["train"], eval_dataset=ds_tok["test"],
    data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
)
trainer.train()
model.save_pretrained("./qlora-adapter")
tokenizer.save_pretrained("./qlora-adapter")
