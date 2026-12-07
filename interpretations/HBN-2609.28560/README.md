# HBN / Speculative Evaluation — arXiv:2609.28560

> 评测随机 LLM 时，每题的"答对概率"方差差别很大，均匀重复浪费预算。论文用"短摸底 + 层级贝叶斯估每题方差 + 精确整数 Neyman 分配"
> 在同等 rollout 预算下降低基准均值的方差（HBN），再用 HBN-async 在摸底结果未齐时投机地提前发后续请求，减少同步栅栏的空转。
> 107 个 benchmark–checkpoint 画像上，b=8–64 时均值方差比均匀降 12.8%–33.6%。

本文件是这篇 paper 的**解读总入口**。radar-native 分析在下方，各角度详读见导航。

## 论文

- **标题**：Speculative Evaluation of Stochastic LLMs
- **链接**：[abs](https://arxiv.org/abs/2609.28560) · [PDF](https://arxiv.org/pdf/2609.28560v1) · code：全文未给出代码链接
- **作者**：Qianli Shen, Xiang Li, Ruomeng Ding, Yanxi Chen, Daoyuan Chen, Yaliang Li（Alibaba Group / NUS / UNC Chapel Hill）
- **发表**：2026-09-23 · stat.ML（cross-list cs.AI、cs.LG）
- **许可**：arXiv 非独占许可（非 CC-BY）——中文翻译只做逐节复述，不是逐句翻译

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 七拍故事版（含自构造并验算的四题算例） |
| 中文伴读 | [reading.org](reading.org) | 选择性精读 + 评注 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | 全文中文复述（逐节释义，不是逐句翻译，含公式/表/图） |
| 溯源倒读 | [../../paper-river/HBN-2609.28560.org](../../paper-river/HBN-2609.28560.org)（中）· [_en](../../paper-river/HBN-2609.28560_en.org)（英） | 倒读法 |

数据来源：arXiv HTML 全文。**radar 里没有这篇的抓取记录**（不在 `data/raw`、`data/seen.json`、任何 digest 中，resolver 走的是 arxiv-live），因此没有历史评分可复用。

## Radar 记录

- 未被抓取，**未 triage**（既非 seed 也非 rejected）。
- 在 `prompts/relevance.md` 加入 Survey-R4（LLM 评估方法论例外）之前，这类论文会被 hard_gate（`survey` 桶要求"压缩方法对比或压缩可操作的测量"）。
  加入之后用 Sonnet 打分的试验结果：本文 6/10、`survey`；"Towards Reproducible LLM Evaluation"（2410.03492）6/10、`survey`；
  DAPO（RL 训练系统，作对照）hard_gate。注意本文已写进 prompt 的锚点示例，所以它的结果不算独立验证，另两篇才是。
- 论文**不涉及任何压缩方法**，与雷达的关系是：压缩后的推理模型正是用 avg@k 在 AIME/GPQA/LiveCodeBench 上评估的，这类方法降低对比实验成本。

## 同类对比 / novelty

雷达 `survey` 桶里与之最近的是 [The Noise Floor of a Quantization Comparison (2611.15671)](https://arxiv.org/abs/2611.15671)（雷达打分 10/10）：
它量化"量化方法对比里，引擎、重启、batch、kernel 漂移带来的测量噪声有多大"；本文则是在"采样噪声"一侧，给出怎样用固定预算把它压低。两者互补：
前者告诉你噪声从哪来，后者告诉你怎么用预算压住其中的采样部分。

方法本身（论文自述的前辈）：经典两阶段 Neyman（Sukhatme & Tang 1975；Cai & Rafi 2024）、TS-Neyman（Morikawa 等 2026，论文附录里适配到 Bernoulli 设定）。
判断：**把已有统计工具搬到 LLM 评测并补上系统层投机，不是新的统计范式**。新东西是 (1) 层级 Beta 先验 + 评测前离线选 (m, w)；(2) HBN-async 的固定 ID 回收避免延迟相关的选择偏差。

## 趋势定位

`survey` 桶近 12 个月稳定在每月约 5–16 篇（2026-08 起每月 12–16），说明"测量/方法论"方向在涨；
但"评测成本与评测方差"这一小方向在雷达里此前基本没有（被 hard_gate 掉了），所以并不能从雷达历史判断它的热度。需要的话可以看 Survey-R4 放开后几周的命中数再评估。

## 工程可落地性

- **精度/方差**（论文表1，均匀=100%）：b=8 87.2%、b=16 80.1%、b=32 73.0%、b=64 66.4%；Oracle 约 40%，说明还有一半空间在"不知道真实概率"。107 个画像里仅 1 个比均匀差，最多差 2.4%。
- **成本**：有用 FLOPs +2.00%–+5.62%（非均匀分配多给更长的题）；HBN-async 相对均匀的实际时间 +11.15/+2.85/+5.49/+6.56%（b=8/16/32/64），HBN-sync 是 +33.73/+16.47/+13.38/+11.10%。
- **何时值得**：论文自己的结论是 b≥16 才有净收益；b=8 时统计增益小、预算又不足以盖住并发上限（C=256），不划算。
- **与压缩评测的接口**：能用在"同一模型反复采样求均值"的评测，如量化推理模型的 AIME avg@32。对 BF16 与量化模型的**差值/配对比较**论文没讨论（估的是单个均值），这是需要另行验证的点（我的判断，不是论文结论）。
- **待确认**：无代码；(m, w) 的具体取值在附录；计时用的是人造 Bernoulli 奖励 + 真实生成，不含判分延迟；每个设置只测一次，无单设置重复方差；全部 checkpoint 为 Qwen 系，benchmark 为数学/科学/代码。
