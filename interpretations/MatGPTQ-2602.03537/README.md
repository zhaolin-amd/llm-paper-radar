# MatGPTQ — arXiv:2602.03537

> 一份 8 bit 整数 checkpoint，取每个权重的前 r 位就是 r 位模型（嵌套 / Matryoshka 量化）。
> MatGPTQ 把 GPTQ 改成同时对多个位宽负责（一次校准、约 35 分钟、不要梯度），再把切片改成不做四舍五入的"真前缀"，
> 配一个服务 2/3/4/6/8 bit 的 CUDA kernel 并接入 vLLM。

本文件是这篇 paper 的**解读总入口**。radar-native 分析在下方，各角度详读见导航。

## 先看这个：radar 里存的是 v1，arXiv 现在是 v2

- radar 的摘要、打分、paper-river 都来自 **v1**（2026-02-03，标题 "Accurate and Efficient Post-Training Matryoshka Quantization"）。
- arXiv 当前是 **v2**（2026-09-30），标题改成 "Efficient and Accurate Inference over Nested Quantized Models"。这个文件夹里的解读按 **v2 全文**写。
- v2 的变化：对比对象扩到 MatQuant + Any-Precision（AP）+ AnyBCQ（AB），加了独立 GPTQ 和 "GPTQ sliced" 对照；新增"真前缀切片"；
  kernel 扩到 2/3/4/6/8 bit、batch > 1、接入 vLLM。**v1 摘要里的"预算感知逐层异构位宽搜索"在 v2 全文里搜不到**（EvoPress 零次出现），
  radar 摘要、打分理由、paper-river 的"难点 3"都依赖这一点，对 v2 不再成立。
- 以上 v1 信息来自 radar 存档，没有重读 v1 全文。

## 论文

- **标题（v2）**：MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models
- **链接**：[abs](https://arxiv.org/abs/2602.03537) · [PDF v2](https://arxiv.org/pdf/2602.03537v2) · [code](https://github.com/IST-DASLab/MatGPTQ)
- **作者**：Maximilian Kleinegger, Elvir Crnčević, Dan Alistarh（TU Wien / ISTA / Red Hat AI）
- **发表**：v1 2026-02-03，v2 2026-09-30 · cs.LG
- **许可**：CC BY 4.0——允许逐句翻译，中文翻译按此做，已署名并链回原文

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 七拍故事版（含 v1/v2 差异） |
| 中文伴读 | [reading.org](reading.org) | 选择性精读，逐段加注 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | v2 全文中文翻译（含公式、表、图） |
| 溯源倒读 | [../../paper-river/MatGPTQ-2602.03537.org](../../paper-river/MatGPTQ-2602.03537.org)（中）· [_en](../../paper-river/MatGPTQ-2602.03537_en.org)（英） | 已有，沿用；基于 v1，见上方说明 |

数据来源：[`data/summarized/2026-05-23.json`](../../data/summarized/2026-05-23.json)（radar 摘要与打分，v1）+ arXiv v2 HTML 全文。

## Radar 记录

- composite 10，bucket `ptq`，topic_relevance 5，practicality 5，未触发 hard gate。
- 推送过两次：[2026-02-03](../../digests/2026-02-03.md) 和 [2026-05-23](../../digests/2026-05-23.md)（第 2 次带 🔁）。
- **未 triage**（既不在 seeds，也不在 rejected）。
- radar 记的"最大模型 unknown"现在能补上：**只测了 8B**（Llama-3.1-8B-Instruct、Qwen3-8B），kernel 形状基准里有 Llama3-70B 的矩阵尺寸，但没有 70B 的精度结果。

## 同类对比 / novelty

| 论文 | 关系 |
|---|---|
| MatQuant（[2502.06786](https://arxiv.org/abs/2502.06786)） | 直接前作，共享 scale 的纯整数嵌套格式来自它；MatGPTQ 换掉 QAT/OmniQuant，并去掉切片时多读的 1 位 |
| Any-Precision-LLM（AP）、AnyBCQ（AB） | v2 新增对照。AP 用聚类+码本，AB 用二进制基；它们从低位往上加。表示更重（checkpoint 10 / 13 GB，MatGPTQ 8 GB），kernel 分别限 batch ≤ 16 / batch 1 |
| [Any-Rate (2611.34402)](../../paper-river/Any-Rate-2611.34402.org) | 晚于 MatGPTQ，同一问题的另一条表示路线（coded bit-planes），其 river 把 MatGPTQ 和 AnyBCQ 并列为前序（据 river，未读全文） |
| [StagQ (2610.05977)](../../paper-river/StagQ-2610.05977.org) | 晚于 MatGPTQ；river 指出 MatGPTQ 以最高精度为锚，浅层读法只能覆盖其中一小截（据 river，未读全文） |
| [GRINQH (2606.23419)](../../paper-river/GRINQH-2606.23419.org) | river 里把 MatGPTQ 列为 baseline，嵌套比特的硬件实现上直接竞争 |
| GPTQ（[2210.17323](https://arxiv.org/abs/2210.17323)） | 算法骨架：Hessian 引导的误差回传。MatGPTQ 的改动集中在选码和回传误差的定义 |

判断：**新点是两个小而具体的改动加一个系统实现**，不是新范式。
(1) 目标函数把 GPTQ 的单位宽误差换成各位宽加权和，并且选码时穷举 256 个候选而不是取最近格点；
(2) 真前缀切片 + 固定偏移折进 zero-point；
(3) 一个服务五个位宽、batch 可大于 1 的 kernel。
"嵌套 + 共享 scale"的思想来自 MatQuant，不算新。最强的一条证据是 "GPTQ sliced" 对照——独立 8 bit 再切，3 bit 掉到 51–56 分，
说明多位宽目标确实必要。

## 趋势定位 / timing

- 按 radar 的 `ptq` bucket，近 4 周每天 1–6 篇，没有明显升温或降温。
- 嵌套 / 多精度这条线本身在升温：2026 年 6 月到 11 月至少有 GRINQH、StagQ、Any-Rate 三篇后续把 MatGPTQ 当前序或 baseline。
- 它的位置：当前开源、可跑的整数嵌套量化事实参考实现。想在这个方向做新工作，基本绕不开它做 baseline。

## 实验与工程可落地性

- **精度（Table 2，三种子均值）**：Llama-3.1-8B 3 bit 平均 68.83（独立 GPTQ 69.02，AB 68.83，AP 64.07，MatQuant 49.65，GPTQ sliced 51.16）；
  4 bit 75.37（GPTQ 75.09）。Qwen3-8B 3 bit 74.35（GPTQ 74.99，AP 74.42，AB 73.14，MatQuant 72.26，GPTQ sliced 56.27）。
  没优化过的 6 bit 也恢复到基线附近。**对 AP/AB 是持平，不是领先**。
- **对手的可信度**：MatQuant 没开源，这里的对手是作者**自己用 OmniQuant 复现**的，超参未知。"大幅领先 MatQuant"要打折读。
- **成本**：Llama-3.1-8B 在 A6000 上量化约 35 分钟（MatQuant 约 7 小时，AB 约 18 小时）；嵌套 checkpoint 8 GB（AP 10 GB，AB 13 GB）。
- **速度**：kernel 对 cuBLAS FP16 在访存受限区间 2×–6.5×（峰值 2 bit 单 batch）；端到端 Transformers 2-4 bit 约 2.8×–3.9×，vLLM 1.7×–3.5×。
  batch 32 附近转计算受限，开始比 cuBLAS 慢；和 Marlin 比，4/8 bit 在 batch 16 之前持平，之后落后。
- **硬件**：kernel 只用 mma.sync / cp.async / ldmatrix，覆盖 NVIDIA Ampere/Ada/Hopper，**没有 Blackwell，也没有 AMD**。
- **与 AMD / 生产推理**：算法部分（式 3、5、6，对 GPTQ 的三处改动）与硬件无关，可以在 Quark 的 GPTQ 路径上实现；
  kernel 要为 CDNA 重写（mma.sync 对应 MFMA，bit-plane 缓冲区的布局可借鉴）。生产栈固定 W4 / FP4 时，嵌套的价值主要在"一份 checkpoint 服务多个显存档位"，
  需要运行时支持按位宽读取，不是所有推理引擎都有。
- **不适用于浮点**：作者明说 FP 嵌套做不了（截断丢的是尾数或指数，不再是可折进 zero-point 的常数），所以 MXFP4/NVFP4 栈不能直接用。
- **待确认**：只有 8B；没有 MoE、长上下文、KV cache；λ_r 怎么调（附录 D 未读细节）；生成类评测是非 CoT 版；各 kernel 数据都在 A6000 上，Hopper 数字未报（据正文）。
