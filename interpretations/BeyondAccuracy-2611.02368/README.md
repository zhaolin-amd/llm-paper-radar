# Beyond Accuracy: How Quantization Affects Coding Agents — arXiv:2611.02368

> 4-bit AWQ / GPTQ 在带执行反馈的 coding agent 上，最终准确率看不出显著下降，但解题路径、工具使用和失败类型变化很大。
> 作者的结论：评估量化后的 agent，不能只看最终得分，要看轨迹、工具调用和失败模式。

本文件是这篇 paper 的**解读总入口**。radar-native 分析在下方，各角度详读见导航。

## 论文

- **标题**：Beyond Accuracy: How Quantization Affects Coding Agents
- **链接**：[abs](https://arxiv.org/abs/2611.02368) · [PDF v1](https://arxiv.org/pdf/2611.02368v1)
- **作者**：Areej Mehboob, Muhammad Ali Shafique, Muhammad Usman Qadeer, Hamza Farooq（Traversaal AI、堪萨斯州立大学）
- **发表**：v1 2026-11-02 · cs.CL, cs.AI；SLMs for Agentic Systems workshop（巴黎，2026）
- **许可**：CC BY 4.0——允许逐句翻译，中文翻译按此做，已署名并链回原文

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 七拍故事版，含"读完要打的折扣" |
| 中文伴读 | [reading.org](reading.org) | 选择性精读，逐段加注，含疑点 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | 全文中文翻译（含表、图） |
| 溯源倒读 | [../../paper-river/BeyondAccuracy-2611.02368.org](../../paper-river/BeyondAccuracy-2611.02368.org) | 已有，沿用 |

数据来源：[`data/summarized/2026-11-02.json`](../../data/summarized/2026-11-02.json)（radar 摘要与打分）+ arXiv v1 HTML 全文。

## Radar 记录

- composite 8，bucket `survey`，topic_relevance 4，practicality 4，未触发 hard gate。
- 出现在 [2026-11-02 digest](../../digests/2026-11-02.md)。**未 triage**。
- radar 记的"校准成本：使用已有量化模型，无额外校准"不准确：论文自己用 llm-compressor 做 W4A16 AWQ / GPTQ，**256 条校准样本、最长序列 1024**。
- radar 记的"无速度数据、峰值显存 unknown"属实；论文只给了存储缩小约 3.4×，没有延迟或显存测量。

## 同类对比 / novelty

- 这是一篇评估论文，没有新算法。声称是"第一个在带执行反馈的 coding agent 上研究 4-bit 权重量化的实证研究"。
- 同 bucket `survey` 的近邻：
  - [Broken on Arrival: Non-Functional Quantized LLM Artifacts（2609.05881）](https://arxiv.org/abs/2609.05881)：量化文件本身是否能用。
  - [The Noise Floor of a Quantization Comparison（2611.15671）](https://arxiv.org/abs/2611.15671)：量化对比里 engine、重启、batch 带来的噪声，对本文的 3-seed 设计是个有用参照。
  - [Quantization Inflates Reasoning（2606.25519）](https://arxiv.org/abs/2606.25519)：量化让推理链变长。和本文"行为变了但精度没变"是同一个方向。
- 与 NariQ（2611.26157）的关系：互补。本文说 4-bit 在 agent 上最终精度无显著损失；NariQ 说 4-bit 以下才会在长程 agent 上掉点，并认为问题出在短文本校准。本文自己的校准正是短文本（1024 token）。

## 趋势定位

`survey` 桶近期约 1 篇/天，较平稳。"评估量化的 agent 行为而不仅是精度"这条线（Mix-Quant、NariQ、本文、Quantization Inflates Reasoning）在 2026 年下半年明显变多，是值得持续跟的方向。

## 工程可落地性

- **可复用**：方法论——把一次评估拆成最终准确率、解题路径（一次解出 / 循环解出）、工具调用率、失败类型分布；用 McNemar、Fisher、卡方并做 Holm 校正，另外按"题目"做 cluster bootstrap 和置换检验，因为同一题的三个 seed 相关。
- **不能直接用于选型**：单一 benchmark、单一 scaffold、只有 W4A16，没有速度和显存数据。
- **AMD / Quark 视角**：如果我们要评估 Quark 量化后的 agent 模型，这篇给出了一套可以照搬的指标清单；但要换成更长程的任务（DeepSWE、Terminal Bench），OJBench 太难、绝对准确率太低（见下）。

## 需要核实的疑点

1. **绝对准确率很低**：总体准确率只有 4.6% 到 13.9%（BF16 Qwen-7B 7.83%，Qwen-32B 13.91%，Devstral 4.64%）；Hard 分片所有配置都是 0%。"无显著下降"的功效很有限，Qwen-32B 掉了约 3 点，按题目的置换检验 p=0.051，Holm 校正后 p=0.21，只是没过线。
2. **Devstral 的结果主要反映 scaffold 不兼容**：BF16 下它 76.9% 的工具调用不符合 schema，有效调用只有 8.7%；GPTQ 下 96.5% 不合规。把它的"行为变化"解释为量化影响，需要先排除"本来就不会用这个 tool schema"。Devstral 的 AWQ 总体准确率（6.09）名义上还高于 BF16（4.64）。
3. **"17 → 0" 的基数小**：Qwen-7B 的 BF16 一次解出 17、循环解出 10（345 次尝试的总数）。配套的统计在题目层面仍然显著（AWQ p=0.005，GPTQ p=0.022），且在两种精度都解出的题上，AWQ 下 8 题里 8 题全部从一次解出变成循环解出（p=0.008）。这部分结论比总体准确率更稳。
4. **校准**：256 样本、最长 1024 token，对 agent 轨迹来说很短；论文没有讨论校准数据是否影响行为变化（NariQ 的假设恰好是这个）。
5. 只有 W4A16，没有更低位宽。

## 建议

- 值得读，篇幅短（10 页），Table 4 / 5 的指标定义可以直接抄。
- 作为选型依据不够；把它当作"评估方法模板"，评估对象换成更长程的任务。
