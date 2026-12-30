# 第 20 章配套：SFT 数据清洗去污染与 QLoRA 训练实操记录

- 对应章节：第 20 章（20.3 SFT 数据构造与清洗去污染、20.4 QLoRA 训练脚本与超参避坑；与第 21 章微调评估衔接）
- 来源：《AI：从认知到创造》part5 正文外移资料；配套脚本 `extra_sft_data_clean.py、extra_qlora_sft.py、extra_lora_param_calc.py`（位于随书仓库代码目录 `chNN/` 下）
- 核对日期：2026-12-29
- 下次复核：2027-06-30
- 时效说明：bitsandbytes、peft、transformers、trl 与 triton 的版本组合在 Windows 与 Linux 上差异较大，训练前请核对官方安装矩阵；本文为可复现的数据清洗实测与 QLoRA 训练配置/依赖运行说明，核对日期 2026-12-29，下次复核 2027-06-30。

## 1. SFT 数据清洗流水线规则与判定边界

`ch20/extra_sft_data_clean.py` 实现了一条纯标准库、开箱即跑的数据质量预检流水线，适合在送入 GPU 训练前先跑一遍：

1. Schema 与空输出检查：缺 instruction/input/output（或多轮 messages）字段结构非法、output 去除空白后为空直接剔除（`drop_bad_schema`、`drop_empty_output`）。
2. 指令复述样本剔除（`drop_prompt_echo`）：模型回答只是在复述/复读用户问题而没有给出实质答案（例如输出与输入高度重合且不含新信息），这是典型的脏样本，留着会把坏行为教给模型。
3. 隐私脱敏（PII Masking）：用正则识别中国大陆手机号、身份证号、银行卡号、电子邮箱等常见敏感模式，替换为 `[PHONE]`、`[IDCARD]`、`[BANKCARD]`、`[EMAIL]` 占位符，统计脱敏条数与处数。脱敏规则只覆盖常见格式——内部工号、项目代号、带业务上下文的机密（如未公开报价）仍需业务侧词表与人工审核补充（数据分级与出域规范见 6.5 节）。
4. 精确去重与冲突样本处理：对 `instruction + input` 规范化（去多余空白、统一换行）后哈希，完全重复的样本保留一条；同一个 prompt 对应两个互相矛盾的不同答案（`conflict_variant_entries`）时，剔除冲突重复项（`drop_conflicting_duplicate_prompt`）并保留人工可审计的冲突唯一 prompt 计数——教模型对同一问题随机给两个相反答案会直接拉高 loss 并导致输出摇摆。
5. 训练集与验题集去污染（`drop_eval_contamination`）：把验题集（留出集/测试集）的 prompt 拿来，用字符 3-gram Jaccard 相似度与训练样本比对，默认阈值 `--threshold 0.75`，相似度超过阈值即判为疑似泄漏并剔除。阈值越低抓得越宽但误伤多（例如模板相同的正常不同题），越高越可能漏掉改写过的近似题；0.75 是经验起点，不是普适真值。
6. 局限性声明：字符 3-gram 抓不住“换了同义词但语义完全一样”的泄漏，规则脚本也判断不了“答案内容本身是否事实正确”。清洗报告干净只代表硬伤过线，语义质量仍须按 20.3 节做分层人工抽检。

## 2. 数据清洗实测输出（`ch20/extra_sft_data_clean.py`）
## 复跑环境与口径声明

- 复跑机器：Intel(R) Core(TM) Ultra 9 185H（22 逻辑处理器），Windows 11 x64，无 NVIDIA GPU（本机 Python 未安装 torch / transformers / peft / trl / httpx）。
- Python 版本：3.12.14（MSC v.1944 64 bit）；数值计算仅用标准库（部分演示在装有 numpy 的环境同样可跑）。
- 本文所有“本次实测”区块均为上方环境实际执行输出原样摘录（退出码均为 0）；GPU 相关脚本验证 `python -m py_compile` 通过，并在缺依赖时按设计打印提示并以退出码 0 优雅退出。
- 价格、显卡规格、量化格式支持与框架参数属于随时间变化的工程信息：即使标注了核对日期，部署前仍须核对目标显卡实际可用显存（标称 GB 换算 GiB 后更少）与所用框架对应版本文档。

运行命令（不传 `--input` 时使用内置含 PII、复述、空输出、坏格式、验题泄漏、冲突重复的 10 条演示样本）：

```bash
# 演示模式
python -X utf8 ch20/extra_sft_data_clean.py

# 实战模式：清洗自己的 JSONL 并对照留出验题集去污染，同时导出清洗报告
python -X utf8 ch20/extra_sft_data_clean.py --input train_raw.jsonl --eval eval_holdout.jsonl --out train_clean.jsonl --report clean_report.json --threshold 0.75
```

退出码：0。本次实测输出原样摘录（2026-12-29）：

```text
（未传 --input，使用内置演示数据运行）
{
  "stats": {
    "input_total": 10,
    "pii_masked_items": 1,
    "pii_masked_occurrences": 4,
    "drop_prompt_echo": 1,
    "drop_empty_output": 1,
    "drop_bad_schema": 1,
    "drop_eval_contamination": 1,
    "conflict_variant_entries": 2,
    "drop_conflicting_duplicate_prompt": 1,
    "conflict_unique_prompts": 1,
    "kept_total": 5
  },
  "sample_kept": [
    {
      "instruction_input": "提取发票中的金额与日期\n发票：开票日期 2026-03-12，价税合计 ¥1280.00。",
      "output": "金额：1280 元；日期：2026-03-12。"
    },
    {
      "instruction_input": "提取发票中的金额与日期\n电子发票：日期 2026-03-15，含税金额 ¥560.00。",
      "output": "金额：560 元；日期：2026-03-15。"
    },
    {
      "instruction_input": "提取发票中的金额与日期  \n发票：开票日期 2026-03-12，价税合计 ¥1280.00",
      "output": "金额：1280 元；日期：2026-03-12。"
    }
  ]
}
```

> 输出解读：10 条输入中，有 1 条发生 4 处 PII 脱敏后保留，复述类剔除 1 条、空输出剔除 1 条、坏结构剔除 1 条、验题集污染剔除 1 条、同 prompt 冲突答案剔除 1 条，最终保留 5 条干净样本。可以打开输出的 `train_clean.jsonl` 人工复核保留样本中三条发票题答案是否与各自 input 数字一致（1200/1280 与 560 的样本演示了“相似指令不同 input”应保留而非误删）。

## 3. QLoRA 训练脚本（`ch20/extra_qlora_sft.py`）完整运行指南

### 3.1 硬件、系统与依赖安装

- 推荐环境：Linux（Ubuntu 22.04）+ NVIDIA GPU（建议 24GB 显存及以上跑 7B）+ Python 3.10～3.11。原生 Windows 下 `bitsandbytes` 4-bit 训练对编译链敏感，优先使用 WSL2 Ubuntu 或 Linux 云主机。
- 版本安装示例（按你的 CUDA 版本调整 PyTorch 源，安装后用 `python -c "import torch; print(torch.cuda.is_available())"` 确认 True）：

```bash
# 先按官方 selector 安装匹配 CUDA 的 torch（示例 cu121 / cu124 任选匹配的版本）
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers peft accelerate datasets bitsandbytes trl
# 若显卡支持且序列较长，可再装 flash-attn（可选，非必须）：
# pip install flash-attn --no-build-isolation
```

### 3.2 数据格式与 `-100` 掩码

脚本接收 JSONL，每行支持 Alpaca 风格（`instruction`、`input` 可选、`output`）或对话风格（`messages` 列表含 `system`/`user`/`assistant`）。关键机制（20.3 与 21.1 节强调）：

- 先按基座模型官方 `tokenizer.apply_chat_template` 把 system + user 部分渲染为前缀文本并 tokenize 得到 `prompt_ids`，完整对话渲染并 tokenize 得到 `full_ids`；
- 构造 `labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]`，让交叉熵只在 assistant 回答 token 上回传梯度；
- 超长样本按 `--max-len` 截断（注意：若右截断把 assistant 回答尾部截掉了，等于教模型写半截话，所以数据预处理阶段最好把“prompt 过长导致 answer 被截断”的样本过滤掉，或者保证 max-len 足够容纳完整回答）；
- collator 中 `labels` 用 `-100` 补齐（模型 `CrossEntropyLoss(ignore_index=-100)` 自动忽略 prompt 与 padding 位），`input_ids` 用 `tokenizer.pad_token_id` 补齐。

### 3.3 启动命令与参数对照

脚本参数（与原书 20.3/20.4 推荐区间一致）：

| 参数 | 默认值 | 建议调整口径 |
| --- | --- | --- |
| `--model` | `Qwen/Qwen2.5-7B-Instruct` | 换成本地已下载好的 Instruct 模型目录可离线加载 |
| `--data` / `--eval-data` | 必填 / 空 | 传 `--eval-data` 留出 10%～20% 独立验证集，按 epoch 观察 eval_loss 早停 |
| `--r` / `--alpha` / `--dropout` | 16 / 32 / 0.05 | 缩放因子 α/r 默认 2.0；数据量小 (<2000 条) 保持 r=8～16，不要直接拉到 64 |
| `--target-modules` | `q_proj k_proj v_proj o_proj` | 显存紧改 `q_proj v_proj`；改复杂格式或领域语言风格可加 `gate_proj up_proj down_proj` |
| `--lr` | `1e-4` | LoRA 常见 `1e-4～2e-4`，不稳或数据很精标时降到 `2e-5～5e-5`；绝不套用全参学习率到 r 很小的场景反效果 |
| `--epochs` | `2.0` | 小样本 2～5 轮；看验证 loss 与验题集任务指标，回升即早停，不机械跑满 |
| `--batch-size` / `--grad-accum` | 1 / 4 | 单卡微批 × 梯度累积 = 梯度更新一次的有效微批基数（多卡再乘卡数）；OOM 先降 batch-size 加 grad-accum |
| `--max-len` | 1024 | 按真实业务样本 P95 token 长度设定，盲目设 4096 会线性放大激活显存 |

单卡启动示例：

```bash
CUDA_VISIBLE_DEVICES=0 python -X utf8 ch20/extra_qlora_sft.py   --model Qwen/Qwen2.5-7B-Instruct   --data train_clean.jsonl   --eval-data eval_holdout.jsonl   --output ./output/qlora-r16-v1   --r 16 --alpha 32 --lr 1e-4 --epochs 3 --batch-size 1 --grad-accum 4 --max-len 1024
```

多卡启动（走 Hugging Face Accelerate 启动器，使用 DDP 数据并行而非模型并行——QLoRA 基座本身已 4-bit 量化，DDP 下每卡都要放得下一份完整 4-bit 基座加激活）：

```bash
accelerate launch --num_processes 4 --mixed_precision bf16 ch20/extra_qlora_sft.py   --model Qwen/Qwen2.5-7B-Instruct --data train_clean.jsonl --output ./output/qlora-4gpu
```

> 若确实要单任务跨卡切分超大模型（例如单卡放不下 32B QLoRA），应改用 `device_map="auto"` + DeepSpeed ZeRO 的配置路径，而不是朴素 DDP（朴素 DDP 每卡复制全部模型参数）。7B～14B 在 24GB/48GB 卡上用单卡 QLoRA 或多卡 DDP 最简单可控。

### 3.4 训练后导出、合并与量化部署

- 训练产物 `./output/qlora-r16-v1` 目录保存的是 LoRA adapter（`adapter_model.safetensors` 与 `adapter_config.json`），只有几十到几百 MB，不是完整模型，单独不能推理，必须配原基座。
- 合并回 FP16/BF16 基座（用于后续 GPTQ/AWQ 量化或合并后统一分发）的独立代码片段（需 GPU 或足够内存，约 16GB 内存以上）：

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-7B-Instruct"
adapter_dir = "./output/qlora-r16-v1"
save_dir = "./output/merged-fp16"

# 合并时务必用 bf16/fp16 加载原始基座，不能在 4-bit 量化态直接 merge 以免二次量化误差叠加
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="cpu")
model = PeftModel.from_pretrained(base, adapter_dir)
merged = model.merge_and_unload()
merged.save_pretrained(save_dir, safe_serialization=True)
tok = AutoTokenizer.from_pretrained(base_id)
tok.save_pretrained(save_dir)
```

- 合并后不要跳过验证：量化前先在合并后的模型上跑一遍与训练时完全相同的业务验题集，确认与 adapter 挂载态指标一致；再做 4-bit 量化，量化后跑第三次确认量化损失在可接受范围。

### 3.5 本机缺依赖优雅退出实测

本机未安装 `torch` 等 GPU 训练依赖，执行脚本验证其自检分支：脚本能完整被 `py_compile` 编译通过，运行时先捕获 `ImportError` 打印安装命令并以退出码 **0** 退出，不会抛出未处理异常栈。

退出码：0。实测输出（2026-12-29）：

```text
[缺少依赖] No module named 'torch'
请先执行：pip install torch transformers peft accelerate datasets bitsandbytes
```
