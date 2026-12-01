# ARCQuant — arXiv:2601.07475

> NVFP4 每 16 个元素一个 scale，天然隔离异常值，但激活里的异常通道误差仍大；旋转会破坏这种隔离，混合精度又违反 Tensor Core 的统一块大小。
> ARCQuant 对异常通道的量化残差再量化一次，拼在 K 维后面，权重对应列复制一份，一次标准 NVFP4 GEMM 同时算出主项和修正项。

本文件是这篇 paper 的**解读总入口**。radar-native 分析在下方，各角度详读见导航。

## 版本说明

- radar 的摘要和打分来自 **v1**（2026-01-12），arXiv 现在是 **v2**（2026-07-04）。这个文件夹按 **v2 全文**写。
- 标题和摘要文字没变。正文 v2 新增：Llama-3.1-70B 和 Mixtral 8x7B 的结果、vLLM 生成吞吐（表 4）；表数从 8 张变成 10 张。
  （v1 的信息只做了关键词比对，没有逐段重读。）
- 现有 paper-river 是 5 月生成的，没有重做；它的"S 约占 K 的 1/64 到 1/16"这句在 v2 正文里找不到出处，不要当论文结论。

## 论文

- **标题**：ARCQuant: Boosting NVFP4 Quantization with Augmented Residual Channels for LLMs
- **链接**：[abs](https://arxiv.org/abs/2601.07475) · [PDF v2](https://arxiv.org/pdf/2601.07475v2) · [code](https://github.com/actypedef/ARCQuant)
- **作者**：Haoqian Meng, Yilun Luo, Yafei Zhao, Wenyuan Liu, Peng Zhang, Xindian Ma（天津大学）
- **发表**：v1 2026-01-12，v2 2026-07-04 · cs.LG, cs.AI
- **许可**：CC BY 4.0——允许逐句翻译，中文翻译按此做，已署名并链回原文

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 七拍故事版（含版本差异） |
| 中文伴读 | [reading.org](reading.org) | 选择性精读，逐段加注 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | v2 全文中文翻译（含公式、表、图） |
| 溯源倒读 | [../../paper-river/ARCQuant-2601.07475.org](../../paper-river/ARCQuant-2601.07475.org)（中）· [_en](../../paper-river/ARCQuant-2601.07475_en.org)（英） | 已有，沿用 |

数据来源：[`data/summarized/2026-01-12.json`](../../data/summarized/2026-01-12.json)（radar 摘要与打分，v1）+ arXiv v2 HTML 全文。

## Radar 记录

- composite 10，bucket `ptq`，topic_relevance 5，practicality 5，未触发 hard gate。
- 推送过一次：[2026-01-12](../../digests/2026-01-12.md)，当天第 1，带 🔁。
- **未 triage**（不在 seeds，也不在 rejected）。
- radar 记的"最大模型 unknown（Qwen / LLaMA）"现在能补上：**Llama-3.1-70B**（v2 新增，仅精度）、Qwen2.5-32B、Mixtral 8x7B-Instruct。速度和显存只在 7B/8B/14B 一档的表里看到。

## 同类对比 / novelty

| 论文 | 关系 |
|---|---|
| Atom（Zhao 2024）、QUIK、ResQ、SVDQuant | 混合精度类。ARCQuant 的出发点是它们在 NVFP4 的 16 元素块上不能用统一的 MMA；排序沿用 Atom |
| QuaRot / FlatQuant（旋转类） | 论文的反面教材：表 2 里 NVFP4+QuaRot 比 RTN 略差（平均 70.18 对 70.45，Llama-3.1-8B） |
| MicroMix、FGMP | 同样面向 Blackwell 的混精度（MXFP4/MXFP8、NVFP4/FP8）；FGMP 论文自己说缺原生硬件 |
| [SoScale (2611.16426)](../SoScale-2611.16426/README.md) | 正交：SoScale 优化 FP4 的 scale 本身，ARCQuant 不动 scale，加通道补偿（据 SoScale 的 river） |
| [SchurReplay (2609.36654)](../../paper-river/SchurReplay-2609.36654.org) | 另一条支线：在 GPTQ 框架内改进 NVFP4 权重量化；ARCQuant 权重只用 RTN，两者可叠加但论文没试（据 river） |
| [FourSight (2611.04887)](../../paper-river/FourSight-2611.04887.org) | 把 ARCQuant 归为"算子级补偿"，用于 FP4 的 RL 后训练背景（据 river，未读全文） |
| radar 同 bucket：[2611.32873](https://arxiv.org/abs/2611.32873)（MXFP4 PTQ 互补技术，Hadamard）、[2610.07121](https://arxiv.org/abs/2610.07121)（SoloQ，NVFP4 免校准旋转）、[2611.00486](https://arxiv.org/abs/2611.00486)（MXFP4 在 INT8 上整数精确运行） | 都是 FP4 微缩放格式上的 PTQ/推理；其中 2611.32873 和 SoloQ 走旋转路线，与 ARCQuant 论证的方向相反（标题/摘要层面，未读全文） |

判断：**新点是一个具体的结构技巧加融合 kernel**。把"提高精度"改写成"在 K 维加几列同精度通道"，避开了混合精度的块大小冲突，也避开了旋转对块隔离的破坏。
这个想法本身（对异常通道做残差二次量化）并不神秘，真正的工作量在于让它落成一个标准 CUTLASS GEMM 加一个融合的在线量化 kernel。
理论部分（误差界 ≈ MXFP8）是对被补偿通道的逐元素最坏界，只支持"定性上到 8 bit 量级"，不等价于整体 W4A8。

## 趋势定位 / timing

- radar 的 `ptq` bucket 近 4 周每天 1–6 篇，无明显升降。
- NVFP4 / MXFP4 这条线在升温：同 bucket 里的 siblings 有三篇是 FP4 微缩放格式，SoScale、SchurReplay、FourSight 的 river 都把 ARCQuant 列为同期工作或前序。
- 它的位置：NVFP4 W4A4 PTQ 里"补偿类"的代表，做 NVFP4 激活量化基本绕不开它做对比。

## 实验与工程可落地性

- **同格式对比（表 2）**：Llama-3.1-8B，NVFP4+RTN 平均 70.45 / PPL 6.95 / MMLU 61.64，ARCQuant 70.90 / 6.87 / 62.61。Qwen2.5-7B 平均 69.43 到 70.28，PPL 7.29 到 7.28，MMLU 72.06 到 72.84。**对 NVFP4 RTN 的提升是 0.4–0.9 个点量级，困惑度只改善 0.01–0.08**。
- **对 FP16**：Llama-3.1-8B PPL 6.87 对 6.24；Qwen2.5-32B 5.38 对 5.02；Llama-3.1-70B 3.62 对 2.81（NVFP4 RTN 是 3.85）。70B 上差距仍明显，"接近无损"在 32B 以下更站得住。
- **表 1 的对比不同格式**：Atom、FlatQuant 用各自官方配置（INT4 / 自有 kernel），MicroMix 用 MXFP4/MXFP8，不是同一格式下的对比，别和表 2 混着读。
- **成本**：校准 128 条 WikiText2×2048；Llama-3.1-8B 校准 79.84 s，量化 9.15 s，模型 4.75 GB（附录表 5）。权重只用 RTN，无需 Hessian。
- **速度**：RTX PRO 6000 上 Qwen2.5-7B 预填充 2.0×–2.5× FP16；RTX 5090 上 Llama-3.1-8B 3.5×；对不补偿的 NVFP4 多 3%–9%（端到端分解 4.9%）。vLLM batch 8：解码 1.96×–2.08× FP16，高于 FP8。摘要写"最高 3×"，正文是 3.5×，两处不一致。
- **硬件**：**NVIDIA Blackwell 专用**（NVFP4 + 块 16 的统一 MMA）。论文自己说：在没有块缩放加速的旧架构上，只是对未来性能的模拟。所有数据在 RTX 5090 / PRO 6000 上，没有 B200 / GB200，也没有 AMD。
- **与 AMD / Quark**：算法（排序、阈值、残差再量化、复制权重列）与硬件无关；但它的前提是"块大小统一的低精度 MMA"。AMD 一侧据我所知主推 MXFP4（块 32），论文附录表 7 里有 MXFP4 的结果，可以作为迁移参考，但 kernel 需要为 CDNA 重写（未核对具体 CDNA4 指令的限制）。
  在 Quark 里做的话，权重端可以直接叠 GPTQ / AWQ（论文自己列为未做的方向），也许比论文里的 RTN 版更强。
- **待确认**：S 每层的具体取值（图 7）；τ = 2^-3 M 没有消融；没有方差；Math-7B 的结果没读；没有长上下文和 70B 的速度数据。
