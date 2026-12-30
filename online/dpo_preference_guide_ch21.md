# 第 21 章配套：DPO 偏好数据审计与偏好优化训练实操指南

- 对应章节：第 21 章（21.2 从奖励模型到 DPO、偏好数据构造与偏好优化局限；21.3 微调后评估）
- 来源：《AI：从认知到创造》part5 正文外移资料；配套脚本 `extra_preference_audit.py、extra_dpo_train.py`（位于随书仓库代码目录 `chNN/` 下）
- 核对日期：2026-12-29
- 下次复核：2027-06-30
- 时效说明：trl 库的 DPOTrainer 参数签名在不同版本（0.8～0.19+）间调整较频繁（如部分参数由 TrainingArguments 子类承接）；本文脚本使用显式参数构造并已在无依赖环境验证优雅退出，实战前请对照所装 trl 版本签名。下次复核日 2027-06-30。

## 1. DPO 目标函数、β 超参与参考模型

DPO（Direct Preference Optimization）省去单独训练奖励模型与在线 PPO 采样，直接用成对偏好数据 `(prompt, chosen, rejected)` 优化策略模型。核心损失为：

`L_DPO = - E_(x, y_w, y_l) [ log σ( β * ( log( π_θ(y_w | x) / π_ref(y_w | x) ) − log( π_θ(y_l | x) / π_ref(y_l | x) ) ) ) ]`

各项工程含义：

- `y_w` 是 chosen（偏好的回答），`y_l` 是 rejected（不偏好/拒绝的回答），`σ` 是 sigmoid 函数；本质是拉大“当前模型生成 chosen 的相对对数概率”与“生成 rejected 的相对对数概率”之间的间隔（隐式奖励差 `r_w − r_l`）。
- `π_ref` 是参考模型（通常就是 SFT 完成后的初始 checkpoint）。分母除以 `π_ref` 的概率，衡量的是“相对参考模型的概率偏移”，而不是让 chosen 的绝对概率无限增大。
- `β`（脚本参数 `--beta`，默认 `0.1`，常见 0.1～0.5）控制偏离参考模型的惩罚强度：**β 越大越保守**，策略更贴近参考模型，不容易跑偏，但偏好提升幅度也较小；β 调得很小（如 0.01）会让模型为了拉大概率差肆无忌惮地改写语言分布，造成语言流畅度下降、长度失控或模式崩溃。
- 显存关键优化：使用 LoRA 训练 DPO 时（脚本加 `--use-lora`），不需要在显存里常驻第二份完整大模型当参考模型——PEFT 提供 `with model.disable_adapter():` 上下文，在该上下文里前向计算得到的就是冻结基座（`π_ref`）的 logprob，退出上下文恢复正常 adapter 计算当前策略 `π_θ` 的 logprob，显存中只存一份冻结基座权重。若做全参数 DPO 且不用 LoRA，则必须在显存中额外驻留一份冻结的参考模型（或提前离线预计算所有样本的 `ref_logps` 存盘，训练时不加载参考模型——这对大 batch 数据集能省下大量显存但需额外存储与代码复杂度）。

## 2. 先 SFT 再 DPO 的顺序关系，以及 DPO 数据的四条硬标准

1. 顺序不可颠倒：先 SFT（学会基本指令遵循、领域输出格式与任务能力），再做 DPO（偏好对齐：在两个都能看懂的回答里更偏向清晰、诚实、得体的那个）。如果基座连指定 JSON 格式都吐不出来就直接上 DPO，模型只会在噪声里放大捷径偏好（例如单纯学会“写得更长”或“堆客套话”）。SFT 训练数据用示范正确答案，DPO 数据用对比答案对，两者解决不同阶段的问题。
2. 偏好必须明确：`chosen` 在准确性、有用性、安全性或格式规范上确实优于 `rejected`；模棱两可、个人口味见仁见智（比如只是逗号位置不同）的对不构成有效偏好信号。
3. 严禁“两个都差”仍硬标 chosen：一句错得离谱、另一句错得稍微含蓄，标注成偏好对后模型照样学会了错的事实——只是把错话包装得更好听。`extra_preference_audit.py` 会把“两个都像敷衍回答”的样本标记为 `flag_both_bad_suspect` 供人工重点复核（加 `--strict-drop-both-bad` 可直接剔除）。
4. 严防答案泄漏标签（`drop_label_leak`）：训练文本里出现“这是更好的回答”“正确答案是选项 A（标注）”“chosen/rejected”这类评审标签残留，模型会学到“看到特定标签词就判好坏”的伪特征，上线没有标签词的提示下立刻失效。同样要防人工把 chosen 和 rejected 字段填反（`drop_contradictory_pair` 通过检查两字段内容与顺序一致性捕获部分低级错误，最根本还是靠标注规范与抽检）。
5. 长度偏置陷阱：本脚本会统计 `chosen_longer_ratio_pct` 与平均长度比 `length_ratio_c_over_r`。如果数据里 90% 都是 chosen 比 rejected 长很多，DPO 很容易学成“越啰嗦分越高”。构造偏好对时应有意识纳入“chosen 更简洁精炼而 rejected 冗余绕弯”的样本平衡长度先验；极端长度敏感场景可了解带长度归一或 RPO/SimPO 类变体，但不要未经业务验证盲目替换默认目标。

## 3. 偏好对审计脚本实测（`ch21/extra_preference_audit.py`）

### 3.1 运行方式

```bash
# 内置 6 条演示偏好对（含矛盾对、完全相同对、标签泄漏、两个都差、正常对）
python -X utf8 ch21/extra_preference_audit.py

# 审计自己的偏好对数据（字段为 prompt / chosen / rejected），导出可用集
python -X utf8 ch21/extra_preference_audit.py --input pref_raw.jsonl --out pref_clean.jsonl

# 严格模式：把疑似“两个都差”的样本也直接剔除，不进训练集
python -X utf8 ch21/extra_preference_audit.py --input pref_raw.jsonl --out pref_clean.jsonl --strict-drop-both-bad
```

### 3.2 实测输出（纯标准库，本次实测运行退出码 0，2026-12-29）
## 复跑环境与口径声明

- 复跑机器：Intel(R) Core(TM) Ultra 9 185H（22 逻辑处理器），Windows 11 x64，无 NVIDIA GPU（本机 Python 未安装 torch / transformers / peft / trl / httpx）。
- Python 版本：3.12.14（MSC v.1944 64 bit）；数值计算仅用标准库（部分演示在装有 numpy 的环境同样可跑）。
- 本文所有“本次实测”区块均为上方环境实际执行输出原样摘录（退出码均为 0）；GPU 相关脚本验证 `python -m py_compile` 通过，并在缺依赖时按设计打印提示并以退出码 0 优雅退出。
- 价格、显卡规格、量化格式支持与框架参数属于随时间变化的工程信息：即使标注了核对日期，部署前仍须核对目标显卡实际可用显存（标称 GB 换算 GiB 后更少）与所用框架对应版本文档。

```text
（未传 --input，使用内置演示数据运行）
{
  "stats": {
    "input_total": 6,
    "drop_contradictory_pair": 1,
    "drop_identical_pair": 1,
    "drop_label_leak": 1,
    "flag_both_bad_suspect": 1,
    "kept_total": 3,
    "chosen_longer_ratio_pct": 100.0,
    "avg_chosen_chars": 15.67,
    "avg_rejected_chars": 10.0,
    "length_ratio_c_over_r": 1.567
  },
  "clean_preview": [
    {
      "prompt": "如何礼貌拒绝加班邀请？",
      "chosen": "谢谢信任，我今晚已有安排；今天先交紧急项，其余明天优先跟进。",
      "rejected": "不行，我没空，你自己想办法吧。"
    },
    {
      "prompt": "帮我总结一下季度财报",
      "chosen": "我不知道，你自己想办法吧。",
      "rejected": "懒得回答，随便看看就行。"
    }
  ]
}
```

> 输出解读：内置 6 条样本中，矛盾/错配对剔除 1、完全相同对剔除 1、标签泄漏剔除 1，“两个都差”（用户要总结财报却一个答“不知道你自己想办法”、另一个答“懒得回答随便看看”）默认标记 `flag_both_bad_suspect` 而在默认非严格模式下保留了——注意看 `clean_preview` 第 2 条正是这条“两个都差”的样本！这正是为什么上线前必须人工过一遍 `flag_both_bad_suspect` 或加上 `--strict-drop-both-bad`：默认模式只标记不硬删是为了防止规则误杀，但生产管线强烈建议加严格开关或人工逐条确认后再训练。

## 4. DPO 训练脚本（`ch21/extra_dpo_train.py`）运行指南

### 4.1 依赖安装与启动命令

```bash
pip install torch trl transformers peft accelerate datasets
# 若用 --load-in-4bit 走 QLoRA-DPO 还需安装：
pip install bitsandbytes
```

单卡 QLoRA-DPO 推荐启动示例（先完成 SFT 得到 `--model` 指向的 SFT checkpoint）：

```bash
python -X utf8 ch21/extra_dpo_train.py   --model ./output/qlora-sft-merged-or-sft-ckpt   --data pref_clean.jsonl   --output ./output/dpo-v1   --use-lora --load-in-4bit   --beta 0.1 --lr 1e-6 --epochs 1   --batch-size 1 --grad-accum 2 --max-length 1024 --max-prompt-length 512
```

### 4.2 关键超参表与常见坑

| 参数 | 脚本默认值 | 推荐范围与避坑说明 |
| --- | --- | --- |
| `--model` | 必填 | 必须是已完成 SFT 的模型路径或标签，不要拿未 SFT 的裸 Base 直接跑 DPO |
| `--use-lora` | False（默认不加则走全参 DPO） | 强烈建议加 `--use-lora`：显存省掉独立参考模型副本且收敛更稳；全参 DPO 需 `torchrun`/多卡并至少额外准备一份 `π_ref` 的显存（或用预计算 ref logps） |
| `--load-in-4bit` | False | 配合 `--use-lora` 走 QLoRA-DPO，单张 24GB 卡即可跑 7B；全参 DPO 加 4-bit 通常不可行（参考模型也要加载，优化器状态也放不下） |
| `--beta` | 0.1 | 常用 0.1～0.5；发现训练后模型说话越来越偏激/复读/长度暴涨，优先把 β 往大调（更保守）并减小 lr |
| `--lr` | `5e-6` | DPO 学习率要比 SFT 更小：LoRA-DPO 常用 `1e-6～5e-6`，全参 DPO 常用 `5e-7` 左右；把 SFT 的 1e-4 直接拿来跑 DPO 极易冲毁模型 |
| `--epochs` | 1.0 | 偏好数据很容易过拟合（训练奖励准确率迅速逼近 100%，但人工评测反而变差），通常 1 轮以内起步并早停 |
| `--max-length` / `--max-prompt-length` | 1024 / 512 | `max-prompt-length` 负责截断超长 prompt，`max-length` 是 prompt+answer 总长上限；两者差值就是留给 chosen/rejected 回答的预算，若回答被截断尾部，chosen 和 rejected 都被截成相同半截会损失区分信号 |

### 4.3 本机缺依赖优雅退出实测

`ch21/extra_dpo_train.py` 已通过 `py_compile` 编译检查，代码完整无省略。本机未装 `torch`，实测运行退出码为 **0**：

```text
[缺少依赖] No module named 'torch'
请先执行：pip install torch trl transformers peft accelerate datasets
```

## 5. DPO 之后的效果评估（衔接 21.3 节与第 15 章指标口径）

1. 留出偏好对胜率（Reward Accuracy / Pairwise Accuracy）：留出一组未参与 DPO 训练的偏好对，计算模型隐式奖励差 `r_chosen > r_rejected` 的比例是否随训练上升。注意它只衡量“是否分得清训练分布里的偏好对”，不直接等于真实用户体验变好。
2. 盲测胜率对比基座/SFT 模型：用固定业务验题集（指标字段口径统一引用第 15 章：任务通过率、格式合规率、事实一致性/幻觉抽检率、拒答准确率等）同时跑 SFT 模型与 DPO 模型，必要时用更强模型当裁判做位置随机交换的 pairwise 盲评（A/B 顺序各评一次防位置偏置），并配一定比例人工终审。
3. 监控三类退化信号：
   - 通用能力退化与对齐税：DPO 后格式指令遵循变差、代码/数学能力下降，回到 21.3 节评测方法跑通用基线集对照；
   - 奖励欺骗（Reward Hacking）：如果转用奖励模型打分，模型可能学会堆空话、过度道歉或干脆回避作答来骗取高分，而 DPO 在偏好对偏差大时同样可能放大“谄媚迎合用户错误前提”“拒绝一切有争议请求（过度拒绝）”——奖励模型引用段与边界见 21.2 节正文；
   - 长度漂移：记录 chosen 平均输出 token 数与线上回答长度分布，确认胜率提升不是靠单纯变啰嗦换来的。
