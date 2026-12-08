# SealKV — Accurate Low-Bit KV Compression for Faster LLM Inference

arXiv:2612.02036 · Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, Muhammed Fatih Balın（Princeton 等）· cs.LG, cs.AI · 2026-12-01
[abs](https://arxiv.org/abs/2612.02036) · [pdf](https://arxiv.org/pdf/2612.02036v1) · 代码：论文未给，reading.org 记为尚未放出（我没有另外核实）

一句话：把 trellis-coded quantization（TCQ，作者之一 Balın 的 CPTC）用到会持续增长的 KV cache 上。"sealed block"：一个块的 token 攒齐后一次性编码，这时可以先减掉该块的 per-channel 均值（block-mean subtraction，BMS）再量化，均值在 attention 里闭式补回；配套 fused dequant-attention kernel 直接读 code、在寄存器里重建 value，不写回显存。data-free，已接入 vLLM。

## 导航
- [中文翻译（全文，CC BY 4.0）](translation_zh.md)：14 张图
- [中文精读](reading.org) · [原理与故事](paper.org)
- paper-river 溯源：[zh](../../paper-river/SealKV-2612.02036.org) · [en](../../paper-river/SealKV-2612.02036_en.org)
- radar 数据：[data/summarized/2026-12-01.json](../../data/summarized/2026-12-01.json)；digest：[2026-12-01](../../digests/2026-12-01.md) 第 2 条；周榜 20261130-20261206 第 9 位

## Radar-native 分析 (D)

**Triage 状态**：未 accept / reject，未进 seeds。radar 评分 composite 10/10（topic 5、practicality 5，bucket = kv_cache）。最大模型 GPT-OSS-120B。

**核心结论（已对照正文；复算部分是精读 agent 做的，标为"复算"）**
- 配置口径：3.44x 吞吐和 6.6x 显存属于 K2V2。K2V2 在 Qwen3-4B/8B/14B 上分别掉 3.81 / 2.35 / 0.37 分；"几乎无损"的是 3–4 bit 配置，吞吐 2.81x–3.08x（复算）。所以"精度、显存、速度三者兼得"并不是同一个配置。
- 吞吐头条是峰值：正文自己写明是"BF16 的 batch 被 KV 显存封顶"时的峰值增益（64K 下 2.81–3.44x，Qwen3-8B、H100）；等 batch 时是 1.6–1.7x（BF16 KV 池快满时）。kernel 级在 32K、batch 1 时 K4V4 只有 BF16 的 0.68x，batch 64 起才到 2.6–2.7x。含 prefill（H200）时 TTFT 是 BF16 的 1.24–1.27x，生成 1K token 的端到端吞吐只有 1.01–1.11x，16K 才到 1.98–2.53x。
- 速度瓶颈：正文说各 payload 宽度的加速相差不超过 12%，而 K2V2 比 K4V4 少读 45% 的字节，所以瓶颈是 shared-memory 查表，不是 HBM 带宽。
- 6.6x 只算已封存区域；算上 BF16 的 sink 和窗口，K2V2 在 4K / 16K / 64K 是 4.35x / 5.87x / 6.44x（附录 H.3，翻译里的核对笔记）。

**需要警惕的点**
- 基线不是等保护、等 kernel：SealKV 保留 128 token 的 BF16 sink 和 256 token 窗口。Table 9 给基线同样的保护后，SAW-INT4 在 4.25 bit 与 SealKV K4V2 的 3.41 bit 打平（精读复算），优势是少 0.84 bit，不是更高精度。主表的基线没有保护。
- 噪声：精读估计 6 任务均值的标准误约 0.4–0.9 分，14B 的 −0.37 以及 3–4 bit 对 NVFP4 / SAW 的 0.2–0.5 分差距都在这个范围内（复算）。K2V2 下 NIAH（单次 100 样本）占 4B 掉分的 83%、8B 的 78%。agentic 任务（τ2-airline 只有 50 题、SWE-bench ±1.9）差距落在误差范围内。
- "最多提升 32 分"（GPT-OSS-120B 32K 检索）：+20.2 / +24.7 / +32.2 是三种量化器加上 BMS 后的增益，32.2 来自崩到 48.2 的 NVFP4 基线；加 BMS 后 SealKV 仍领先 1.7–5.9 分（复算）。
- BMS 的 "23% / 43% 更低 KL"、"90x"、"46.6x" 用的是 BF16 均值（多花约 1 bit），对比几乎不花 bit 的基线；按 bit 对齐的因果滑动均值是 18.5% 和 41.5%（复算）。
- "first to achieve all three" 是作者自己的主张，作者之一是 CPTC 的发明者，我无法独立核实。
- 翻译时发现的论文内不一致（已按原文保留）：TurboQuant 的 bit 开销在主表（3.25 / 4.25）与附录 A.3、Table 10 之间对不上；SealKV K4V4 在 Table 10 是 4.38 bit / KL 1.52，别处是 4.41 bit / KL 约 1.6；Table 2 里 K2V2 airline 与 K4V4 retail 的分数完全相同（35.5±3.4），可能是抄写笔误。引用具体数字前建议回 PDF 核对。

**同类对比 / novelty**（来自 radar 摘要，未读这些论文原文）
- 2611.30027 *Fast 4-bit KV-Cache Decoding on Hopper GPUs*：同样做 K 的 mean removal + 旋转 + BF16 sink，4-bit NVFP4，近似 BMS 的思路。差别：SealKV 是 TCQ 向量码，并以块为单位封存。
- 2611.39144 *ZenMargin*：two-limb NVFP4 KV + causal centering，也有"居中"的做法。
- SealKV 自称的区分点：KIVI 把 channel offset 折进标量网格的 zero-point，SealKV 把它作为显式向量先减掉，并在 attention 里闭式补回。BMS 这一步能提升三种已有量化器，论文把它当成独立的贡献。
- 谱系见 paper-river：权重量化线（TCQ → QuIP# → QTIP → CPTC）与 KV 量化线（KIVI、KVQuant、QuaRot、TurboQuant、SAW-INT4、OSCAR）。

**趋势 / timing**：2026-11 的 kv_cache bucket 里已有 NVFP4 KV 解码（2611.30027）、ZenMargin（2611.39144）等 4-bit 附近的工作，我没有统计 bucket 的逐日篇数。SealKV 的新点是 2-bit 区间和端到端服务指标，但 K2V2 有 0.37–3.81 分的掉点，实用区间更像 3–4 bit。

**工程可落地性**
- 数据：data-free，已接入 vLLM，有 fused kernel；实测只在 NVIDIA（H100 / H200）上，没有 ROCm / MI300 / MI355 的结果。
- 速度依赖 shared-memory 查表，到 AMD 上对应 LDS，能否保持同样的加速没有数据，这是我的推断。
- 吞吐收益集中在"长上下文 + 大 batch + BF16 被显存封顶"的场景；小 batch 或短上下文下 kernel 不比 BF16 快，部署前要按真实流量估算。
- 待 PDF/代码核查：Table 7 的精度实验是否用了线上 kernel；吞吐实验是否关闭了 prefix cache；基线跑了几次；L = 10 的 trellis 窗口只在 4 bit 报了 0.14 的有效位损失，K2V2 没有对应数字。
