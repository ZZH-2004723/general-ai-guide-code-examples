# 多模态模型与工具现状快照（multimodal_models_snapshot.md）

- 对应章节：第 14 章（多模态与生成模型：图像、音频、视频），供 14.1、14.2、14.3 选型参考。
- 来源：作者原稿中时效性较强的型号、榜单与调用方式整理 + 官方公开文档入口核对（本文件不收录本机未实测的跑分与参数声称）。
- 核对日期：2026-12-29
- 下次复核：2027-06-30（多模态与生成模型迭代极快，建议每半年复核一次；实际部署前务必再查官方当期模型列表、价格页与许可协议）

## 一、总体格局（核对日期 2026-12-29 的概括，非跑分排名）

截至 2026-12-29，多模态产品大致分四条路线并存，具体版本号与上下文/视频时长上限变动很快，正文不再逐型号罗列跑分：

- **闭源通用原生多模态助手**：以 OpenAI GPT-4o 及后续多模态系列（模型列表见 [OpenAI Models 文档](https://platform.openai.com/docs/models)）、Google Gemini 系列（见 [Google AI 模型文档](https://ai.google.dev/models)）、Anthropic Claude 视觉系列（见 [Claude 视觉文档](https://docs.anthropic.com/en/docs/build-with-claude/vision)）为代表。优势是图文音视频理解、工具调用与生态集成度高；代价是数据离开本地、按 Token 或媒体时长计费、模型版本可能灰度切换导致输出漂移。
- **开源权重视觉-语言模型（VLM）**：以 Qwen-VL 系列（见 [Qwen-VL 仓库](https://github.com/QwenLM/Qwen-VL)）、InternVL 系列（见 [InternVL 仓库](https://github.com/OpenGVLab/InternVL)）、LLaVA 系列（见 [LLaVA 仓库](https://github.com/haotian-liu/LLaVA)）为代表，典型结构是“预训练视觉编码器（多为 ViT 变体）+ 模态投影/连接器 + 自回归语言模型”，可通过指令微调适配私有数据并本地部署。选型重点看中文 OCR、高分辨率动态切块策略、显存需求与许可证条款，而不只看通用榜单平均分。
- **图像与视频生成**：文生图分两类路线并存——基于潜空间扩散（LDM/Stable Diffusion 1.5、SDXL 及后续 DiT 架构模型，见 [Stable Diffusion XL 模型卡](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) 与 [diffusers 文档](https://huggingface.co/docs/diffusers/index)）与闭源在线生成服务（如 OpenAI 图像生成模型，入口见 [OpenAI Images 指南](https://platform.openai.com/docs/guides/image-generation)）。视频生成普遍采用“时空潜空间压缩 + 扩散/流匹配去噪（常用 Transformer 骨干 DiT）”方案，生成时长、分辨率与物理一致性仍以官方当期演示与实际试用为准。Stable Diffusion 系列本地部署生态成熟，但小字渲染、精确计数和复杂空间关系仍需人工核验。
- **语音与实时交互**：商用实时语音 API 逐步从“ASR 转写 → 文本 LLM → TTS 合成”三级级联转向低延迟端到端语音大模型；开源侧语音识别如 Whisper 系列（见 [OpenAI Whisper 仓库](https://github.com/openai/whisper)）、语音合成与声音克隆工具链更新频繁。语音克隆无论用哪家服务，都必须取得声音本人明确授权，防范熟人诈骗的完整红线见本书第 14.3 节。

## 二、按用途选型速查（核对日期 2026-12-29）

| 用途场景 | 优先考虑的技术路线 | 典型组件或工具方向 | 主要风险与必做核验 |
| --- | --- | --- | --- |
| 票据/表格字段抽取 | 专用 OCR 先抽字 + 规则/大模型结构化，必要时多模态复核 | RapidOCR / PaddleOCR 管线 + 版面分析，参考 [PaddleOCR 仓库](https://github.com/PaddlePaddle/PaddleOCR) | 生僻字、小数点与行列错配；关键数字必须回原图坐标核对 |
| 通用看图问答与图文理解 | 多模态大模型（原生或编码器+LLM） | 闭源 API 或本地开源 VLM | 计数、精细空间关系、视觉属性幻觉；用裁剪放大与程序计数复核 |
| 图文检索与零样本分类 | CLIP 类双塔对比模型（不生成文字） | OpenAI CLIP（见 [CLIP 仓库](https://github.com/openai/CLIP)）、SigLIP 等视觉-文本编码器 | 细粒度属性（颜色互换、否定词）易混；检索需人工抽检 Recall@K |
| 本地可控文生图/批量出图 | 潜空间扩散模型本地推理 + LoRA/ControlNet 等可控组件 | Stable Diffusion XL 或兼容 DiT 模型 + `diffusers` | 显存占用、许可证是否允许商用、训练数据授权与肖像权争议 |
| 多模态文档问答（跨模态 RAG） | 跨模态检索向量库 + 视觉语言模型生成（架构详见第 16 章） | 多模态 embedding 模型 + 向量检索引擎 | 图像切块丢失上下文；仅保留跨模态检索 embedding 与图文块切分要点，工程实现见第 16 章 |

## 三、复核记录

- 2026-12-29：建立快照，核对上述官方文档入口域名与仓库地址；未在本机下载各闭源或开源大模型权重做横评跑分，因此本文件不给出任何“某型号在某榜单得 X 分”的声称。若后续补测，须记录模型精确版本快照 ID、推理参数（温度、分辨率、种子）与硬件环境。
