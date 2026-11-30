# MXFP4 for LLM Inference — arXiv:2611.32873

> AMD Research 的配方研究：6 个 LLM × MXFP6/MXFP4/NVFP4，系统扫 Hadamard 旋转粒度、PTQ 算法、scale 选择。
> 结论是配方跟格式走——MXFP4 吃旋转和误差补偿，NVFP4 吃得少。新招 Midmax 是免校准的 scale 选择，缓解 2 的幂 scale 的裁剪误差。

本文件是这篇 paper 的**解读总入口**。radar-native 分析在下方，各角度详读见导航。

## 论文

- **链接**：[abs](https://arxiv.org/abs/2611.32873) · [PDF v1](https://arxiv.org/pdf/2611.32873v1)；论文未给代码链接（未核对）
- **作者**：Natalia Frumkin, Alireza Khodamoradi, Kristof Denolf, Eric Dellinger, Stuart Biles（AMD Research）
- **发表**：2026-11-24 · cs.LG, cs.AI；只有 v1，arXiv 没有 HTML 版，全文来自 PDF
- **许可**：arXiv 默认 non-exclusive——`translation_zh.md` 是按章节的中文复述，不是逐句翻译

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 七拍故事版 |
| 中文伴读 | [reading.org](reading.org) | 选择性精读，逐段加注，末尾有"论文未说明"清单 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | 全文按章节中文复述（含公式、表 1–6、图 1–11） |
| 溯源倒读 | [../../paper-river/MXFP4-2611.32873.org](../../paper-river/MXFP4-2611.32873.org) | 已有，沿用；**只读了摘要页，前序论文和年份多为 [推断]，没有检索后续引用**，当参考不当结论 |

数据来源：[`data/summarized/2026-11-24.json`](../../data/summarized/2026-11-24.json)（radar 摘要与打分）。

## Radar 记录

- composite 10，bucket `ptq`，topic_relevance 5，practicality 5，未触发 hard gate。
- 推送于 [2026-11-24](../../digests/2026-11-24.md)。
- **未 triage**（既不在 seeds，也不在 rejected）。

## radar 摘要与论文不一致的地方

- radar 的"针对 H100/Blackwell 等 GPU 有直接部署路径"**不是论文的话**。论文只写了 PyTorch 2.9.1 和 ROCm 6.4，引言提到 AMD Instinct CDNA4 原生支持 MXFP4。
  是否在 AMD GPU 上评测、是模拟量化还是真实 FP4 算子，正文没说。
- radar 写"MXFP6 激活 + MXFP4 权重在 Llama-3.1-8B 上匹配或超过 BF16"。原文是 "in-house" BF16 基线；Llama-3.1-8B-Instruct 上 A6W4 只高 0.2–0.3 个百分点，单模型、三个任务。
  更稳妥的读法是"没有可见损失"，不是"超过 BF16"。
- 六个模型：Llama-3.2-1B/3B、Llama-3.1-8B、Qwen3-1.7B/4B/8B，默认 base 版，**最大 8B**。radar 记的 Llama-3.1-8B 是对的，但它是六个里的最大，不是"只列了一个"。

## 同类对比 / novelty

| 论文 | 关系 |
|---|---|
| [Integer-Exact Microscaling (2611.00486)](https://arxiv.org/abs/2611.00486) | 同桶同样评 10 分，把 MXFP4 模型跑在 INT8 矩阵单元上；关心的是执行而不是配方 |
| [NativeMXFP4 (2605.09825)](../../paper-river/NativeMXFP4-2605.09825.org)、[MXFPBench (2601.09555)](../../paper-river/MXFPBench-2601.09555.org) | radar 里已有 river 的 MXFP4 相关工作（据 river，未读全文） |
| [SoScale (2611.16426)](../SoScale-2611.16426/README.md) | 同月，也是 FP4 的 scale 搜索（二阶）；Midmax 是免校准的启发式，SoScale 用二阶信息。两者目标一致，没有直接对比 |
| [MACaQ (2611.10649)](https://arxiv.org/abs/2611.10649) | 同月，校准式 FP4 量化（Huawei），与 Midmax 的"免校准"路线相对 |
| [Replay the Curvature (2609.36654)](https://arxiv.org/abs/2609.36654) | NVFP4 的 PTQ，和本文"NVFP4 吃旋转少"的结论互补 |

判断：**新点是系统性的对照加一个小招**。旋转、GPTQ 类误差补偿、MX/NV 格式都是已有的。
真正可用的是结论：MXFP4 值得上旋转和误差补偿，NVFP4 的旋转边际收益小；给 MXFP4 加 per-tensor macroscale 没有平均收益。
Midmax 的阈值取中点 7.0，没有扫别的阈值；"约 3%" 的提升没有逐项叠加的消融表支撑。

## 趋势定位

近一个月 `ptq` 桶 1–6 篇/天，且 MX/NV FP4 相关占了不少（MACaQ、SoScale、VR-SparseQuant、BitDecoding-FP4 等）。
本文是这一波里少见的"配方对照"型，适合当作选配方的参考。

## 工程可落地性

- Midmax 免校准，只改 scale 选择，接入成本低；旋转和误差补偿 PTQ 是现成工具。
- **在 AMD 上能否直接用要自己验证**：论文没给内核、吞吐、延迟、显存数据，A6W4 在硬件上快不快它没回答。
- 论文没给的：随机种子、重复次数、置信区间、校准数据来源和量、表 3 里 MXFP4/NVFP4 行的位宽（解读里按上下文当 A4W4，是推断）、"最优配置"是否在留出集上挑的。
- 图 1 是散点图，总览图不存在；图中数据点在文本抽取里丢了，解读里只引正文和表格的数字。
