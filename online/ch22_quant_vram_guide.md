# 第 22 章配套：量化格式、KV 缓存显存与多卡/混合推理补充指南

- 对应章节：第 22 章（22.1 权重量化与量化方法、22.2 显存预算与 KV 缓存、22.3 推理引擎选型）
- 来源：《AI：从认知到创造》part5 正文外移资料；配套脚本 `extra_vram_budget.py、extra_llm_stress.py`（位于随书仓库代码目录 `chNN/` 下）
- 核对日期：2026-12-29
- 下次复核：2027-06-30
- 时效说明：GGUF 量化档位命名、vLLM/SGLang/llama.cpp 支持的量化格式与硬件后端更新较快；本文数值由脚本按确定公式计算（确定性输出，不随时间漂移），但引擎特性说明下次复核日 2027-06-30 前仍应核对官方版本说明。

## 1. 量化格式与部署后端对照补充

| 方案或格式 | 典型精度/位宽 | 主要部署后端 | 硬件要求与特点 | 使用边界提醒 |
| --- | --- | --- | --- | --- |
| GPTQ（W4A16 为主） | 4-bit 权重 + FP16/BF16 激活 | vLLM、SGLang、AutoGPTQ、ExLlamaV2/TabbyAPI | NVIDIA GPU；按组（group size 常见 128）存 scale/zero-point，校准集质量影响精度 | 组大小越小精度越好但额外常数占比上升；marlin 内核加速需匹配计算能力 |
| AWQ（W4A16 为主） | 4-bit 权重 + FP16/BF16 激活 | vLLM、SGLang、TensorRT-LLM、AutoAWQ | NVIDIA GPU；激活感知保护重要通道，量化速度快，低 bit 下掉点通常较小 | 加载后要确认推理引擎调用了对应的 awq_marlin / awq 内核而非慢速反量化回退 |
| GGUF（llama.cpp 生态） | Q4_K_M、Q5_K_M、Q6_K、Q8_0 等混合块量化 | llama.cpp、Ollama、LM Studio、koboldcpp | 支持纯 CPU、CPU+GPU 分层卸载（`-ngl` 控制卸载层数）与 Metal / CUDA / ROCm / Vulkan | Q4_K_M 是 K-quants 混合精度（注意力层与 FFN 用不同位宽），并非全部元素严格 4.0 bit |
| SmoothQuant（W8A8） | 权重与激活均 8-bit | TensorRT-LLM、vLLM、ONNX Runtime | 把激活异常值通过平滑因子迁移到权重侧，让 INT8 Tensor Core 算力真正受益 | 激活与权重同精度计算，和只量化权重的 weight-only 推理吞吐特征不同 |
| FP8（E4M3 / E5M2） | 8-bit 浮点 | vLLM、TensorRT-LLM、SGLang（H100 / H200 / Ada 部分路径） | 需要 Ada Lovelace（L40S/4090 部分支持）或 Hopper（H100/H800）及以上 FP8 Tensor Core 获得最佳加速 | 旧架构卡即使能读 FP8 权重也常反量化回 BF16 计算，省显存但不提速 |
| 量化感知训练（QAT） | 按目标位宽模拟量化误差微调 | 部署时导出 GPTQ/AWQ/GGUF/自研格式 | 在训练前向插入伪量化节点，让权重适应舍入误差，适合极低比特（2～4 bit）极致压缩 | 训练成本高、需原始或高质量训练数据与超参；交付给推理引擎前须确认导出格式兼容 |

## 2. KV 缓存进阶：精度压缩、前缀缓存与 GQA 换算

- KV 缓存 FP8/INT8 量化：把 KV 缓存每元素字节数从 2（FP16/BF16）降到 1（FP8/INT8），公式中 `每元素字节数` 减半，KV 显存直接减半。但超长上下文或复杂推理任务下 KV 量化可能损伤注意力精度，上线前须用业务验题集和长上下文检索任务（大海捞针类）对比验证，不要只看短问题效果。
- 前缀缓存（Prefix Caching / RadixAttention）：多个请求共享相同 system prompt 或长文档前缀时，已计算的前缀 KV 可以复用而不必重复驻留或重复计算。收益取决于“请求间前缀重合度与驻留时长”；用户完全独立、首句就各不相同的流量，前缀缓存命中率接近 0，不能拿厂商宣传的最高命中率直接抵扣预算。
- 多头注意力结构换算：MHA（每个 Q 头对应独立 KV 头）显存最大；GQA 把 `num_key_value_heads` 减为 Q 头的 1/4 或 1/8，KV 显存同比例缩小；MQA 只留 1 个 KV 头。注意公式里的 KV 头数必须填模型 `config.json` 中的 `num_key_value_heads`（部分架构还需考虑 `head_dim` 与 Q 头维度不同的特殊变体，例如 MLA 的低秩潜在 KV 压缩维度与 RoPE 维度拼接，不能套用普通 GQA 头维度）。
- 多卡张量并行（TP）下的 KV 分布：标准 TP 把 KV 头按卡切分，每张卡只存 `num_key_value_heads ÷ TP` 个 KV 头对应的 KV，单卡 KV 显存近似降为 `1 ÷ TP`（GQA 头数不能被 TP 整除时引擎会复制部分 KV 头，单卡占用高于理论均值）。激活与通信 buffer 也会随 TP 变化，并伴随 AllReduce 通信开销。

## 3. 为什么标称 16GB 卡跑 13.04 GiB 权重还可能 OOM：核对清单

1. 单位换算坑：标称 16GB = `16,000,000,000` 字节 = 14.901 GiB，不是 16 GiB；扣掉显卡驱动保留和 Windows 桌面后，可分配显存常只剩 13.8～14.5 GiB。
2. 裸权重不等于引擎加载后全部驻留：量化 scale/zero-point、反量化临时 buffer、张量对齐 padding、tokenizer/词表 embedding 特殊存储、CUDA context（驱动上下文与 cuBLAS 句柄通常占 0.5～1.5 GiB）都是额外开销。
3. KV 缓存池预分配：vLLM 等引擎按 `gpu_memory_utilization`（常见默认 0.90）主动占满目标比例显存以建立 KV block 池；若同一台机器上还驻留了第二个模型（例如 embedding 模型、reranker、审核模型或另一个 LLM），多模型总驻留极易挤爆 16GB。
4. 突发长输入与预填充峰值：即使稳态 KV 没超，某一条超长输入触发的 prefill 激活峰值、logits 张量（批大小 × 序列长 × 词表大小 × 字节数，词表 15 万时并发 8、长 4096 的 logits 可达数 GiB）会瞬间击穿剩余空间。
5. 处置手段：降低 `max_model_len`（硬上限截断 KV 池需求）、调低 `gpu_memory_utilization` 留出碎片余量但注意会缩小可并发 KV 容量（因此更合理的是降 `max_model_len` 或换更小量化位宽）、开启 `--enforce-eager` 关闭 CUDA Graph 捕获（省约 0.5～2 GiB 图捕获工作区，代价是 Decode 速度略降）、限制 `max_num_seqs` 限制并发序列数。

## 4. 显存与 KV 预算实测（`ch22/extra_vram_budget.py`）
## 复跑环境与口径声明

- 复跑机器：Intel(R) Core(TM) Ultra 9 185H（22 逻辑处理器），Windows 11 x64，无 NVIDIA GPU（本机 Python 未安装 torch / transformers / peft / trl / httpx）。
- Python 版本：3.12.14（MSC v.1944 64 bit）；数值计算仅用标准库（部分演示在装有 numpy 的环境同样可跑）。
- 本文所有“本次实测”区块均为上方环境实际执行输出原样摘录（退出码均为 0）；GPU 相关脚本验证 `python -m py_compile` 通过，并在缺依赖时按设计打印提示并以退出码 0 优雅退出。
- 价格、显卡规格、量化格式支持与框架参数属于随时间变化的工程信息：即使标注了核对日期，部署前仍须核对目标显卡实际可用显存（标称 GB 换算 GiB 后更少）与所用框架对应版本文档。

### 运行命令

```bash
python -X utf8 ch22/extra_vram_budget.py
```

### 实测输出（本次复跑实测记录，2026-12-29）

```text
== 1. 裸权重显存：7B（70 亿参数）在不同位宽下的字节与 GiB ==
32-bit: 7,000,000,000 x 4 = 28,000,000,000 字节 = 26.0770 GiB (约 26.08 GiB)
16-bit: 7,000,000,000 x 2 = 14,000,000,000 字节 = 13.0385 GiB (约 13.04 GiB)
 8-bit: 7,000,000,000 x 1 = 7,000,000,000 字节 = 6.5193 GiB (约 6.52 GiB)
 4-bit: 7,000,000,000 x 0.5 = 3,500,000,000 字节 = 3.2596 GiB (约 3.26 GiB)
4-bit 加 8% scale/zero-point 开销: 3,780,000,000 字节 ≈ 3.52 GiB

== 2. KV 缓存公式核验（公式本身与正文一致） ==
KV 缓存显存 ≈ 2×层数×批量×缓存 Token 数×KV 头数×头维度×每元素字节数
32层 x 批量1 x 8192 Token x 8 KV头 x 头维128 x 2字节 = 1,073,741,824 字节 = 1.00 GiB
并发批量=8（GQA 8 KV头）: 8.00 GiB
满 32 KV 头（不用 GQA）、批量 1: 4.00 GiB
满 32 KV 头（不用 GQA）、批量 8: 32.00 GiB
MQA（1 个 KV 头）、批量 8: 1.00 GiB
INT8 KV 缓存（GQA 8 头、批量 8）: 4.00 GiB

== 3. MoE 显存结论：Mixtral 8x7B（总参数约 47B，单 token 激活约 13B） ==
4-bit 纯权重: 23.50 GB = 21.89 GiB；加 8% scale 后约 25.38 GB ≈ 23.64 GiB（原书取整口径约 24GB）
对比：若只看激活的 13B 按 4-bit 估算仅 6.05 GiB——但推理时必须装入全部专家权重，不能按 13B 买显卡！

== 4. 完整显存预算（为什么 16GB 显卡跑约 13.04 GiB 的 7B FP16 也可能 OOM） ==
7B FP16, 并发1, 上下文8192                -> 预算合计 18.41 GiB（权重 13.04 + KV 1.0 + 上下文 1.2 + 工作区 1.5，再加 10% 余量）；标称 16GB 卡（14.90 GiB）能否容纳: False
7B FP16, 并发8, 上下文8192                -> 预算合计 26.11 GiB（权重 13.04 + KV 8.0 + 上下文 1.2 + 工作区 1.5，再加 10% 余量）；标称 16GB 卡（14.90 GiB）能否容纳: False
14B INT4(含scale), 并发4, 上下文8192       -> 预算合计 16.21 GiB（权重 7.04 + KV 5.0 + 上下文 1.2 + 工作区 1.5，再加 10% 余量）；标称 16GB 卡（14.90 GiB）能否容纳: False
```

## 5. 压测脚本说明

长推理压测脚本为 `ch22/extra_llm_stress.py`（在 `ch23/extra_llm_stress.py` 亦有一份同源副本），支持 `--self-test` 内置模拟 SSE 服务逻辑自测（不消耗 GPU），以及连接真实 OpenAI 兼容服务端（vLLM、SGLang、Ollama、llama.cpp server 等）按并发阶梯测量 TTFT、TPOT、端到端延迟分位数与聚合 Tokens/s。

其压测环境要求、客户端并发构造、限流统计口径与对比原则见 `online/loadtest_protocol_ch23.md`（该协议同时适用于第 22 章引擎/量化对比压测与第 23 章上线压测）。运行方式示例：

```bash
# 逻辑自测（无需 GPU）
python -X utf8 ch22/extra_llm_stress.py --self-test

# 对真实 OpenAI 兼容推理服务压测（请先替换为你的模型名与输入规模）
python -X utf8 ch22/extra_llm_stress.py --base-url http://127.0.0.1:8000/v1 --model your-model-name --concurrencies 1,4,8,16 --requests 100 --input-chars 600 --max-tokens 256
```
