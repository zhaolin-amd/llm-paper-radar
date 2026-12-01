# NariQ — arXiv:2611.26157

> 低比特量化常用短网页文本校准、用 perplexity 评估，对 100K+ token 的长程 agent 任务不够用。
> NariQ 在标准 trellis 编码（QTIP 风格）上只改三件事：损失只算模型自己写的 token、按每个模块自己的损失分配比特宽度、用 BF16 的 agent 会话做校准；Qwen3.8-27B 在 3.0 / 2.5 bpw 下与 BF16 持平，2.0 bpw 掉点。

本文件是这篇 paper 的**解读总入口**。radar-native 分析在下方，各角度详读见导航。

## 论文

- **标题**：NariQ: Sub-3-Bit Quantization for Long-Horizon Agentic Tasks
- **链接**：[abs](https://arxiv.org/abs/2611.26157) · [PDF v1](https://arxiv.org/pdf/2611.26157v1) · [模型](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF) · [llama.cpp fork](https://github.com/nari-labs/nari-llama.cpp)
- **作者**：Doyeob Kim（单作者，Nari Labs）
- **发表**：v1 2026-11-19 · cs.LG
- **许可**：CC BY 4.0——允许逐句翻译，中文翻译按此做，已署名并链回原文

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 七拍故事版，含"读完要打的折扣" |
| 中文伴读 | [reading.org](reading.org) | 选择性精读，逐段加注，含疑点 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | 全文中文翻译（含公式、表、图） |
| 溯源倒读 | [../../paper-river/NariQ-2611.26157.org](../../paper-river/NariQ-2611.26157.org) | 已有，沿用 |

数据来源：[`data/summarized/2026-11-19.json`](../../data/summarized/2026-11-19.json)（radar 摘要与打分）+ arXiv v1 HTML 全文。

## Radar 记录

- composite 9，bucket `low_bits`，topic_relevance 5，practicality 4，未触发 hard gate。
- 出现在 [2026-11-19 digest](../../digests/2026-11-19.md)。**未 triage**。
- radar 记的"峰值显存 unknown、无速度数据"现在能补上：纯文本 GGUF 大小 10.1 / 8.4 / 6.8 GB（3.0 / 2.5 / 2.0 bpw），视觉投影器另加 0.9 GB；单卡 RTX PRO 6000 上单会话生成 89 / 99 / 112 tok/s（4K 上下文），64K 上下文 71 / 77 / 85 tok/s。
- radar 记的"校准成本较高"属实：校准数据是 BF16 模型在开源软件任务上跑 agent 会话产出的轨迹（已去掉和 DeepSWE 共享的仓库）。论文没有给校准耗时。

## 同类对比 / novelty

- **QTIP / EXL3**：编码本身沿用 QTIP 的 bitshift trellis，没有新码。论文自己论证"换码收益有限"（旋转后权重近高斯，2-bit 下 trellis 已接近率失真界约 10%）。
- **GSQ-RCO（ISTA-DASLab）、Unsloth Dynamic、EXL3**：同一模型上已有的 ≤3-bit 发布，是表 1 的对手。
- **RCO / EvoPress**：用端到端梯度做位宽搜索。NariQ 的区别是把梯度读成"每个模块自己的损失项"，并按各位宽下码误差之比外推（≈4×/bit），理由是不同位宽的量化误差几乎不相关（余弦 0.035 / 0.009 / 0.004）。
- **同 bucket**：[When Calibration Data Matter in Sub-4-Bit Language Model Quantization（2611.11079）](https://arxiv.org/abs/2611.11079) 研究校准数据的影响，是最相关的对照；RTAQ（2611.37751）、DuoRate（2610.13328）是 MoE 里的位宽分配，思路相近但对象不同。
- 新颖度：方法上是三个小改动的组合（掩码 KL、逐模块损失分配、输出层按概率分带），没有单项是新算法；新在**以长程 agent 任务为目标并真正跑了 DeepSWE / Terminal Bench**。

## 趋势定位

`low_bits` 近期稳定 2 到 3 篇/天。把 agent 任务作为校准目标和评估目标的 sub-3-bit 工作还很少（档案里另有 Mix-Quant、Beyond Accuracy，但都是 4-bit 一档）。

## 工程可落地性

- **优点**：GGUF 可直接发布；给出了尺寸和速度；校准数据排除了与评测仓库重叠的部分。
- **缺点**：只测了一个模型（Qwen3.8-27B）；推理依赖作者自己的 llama.cpp fork，且只针对 SM120 调优，其他 GPU 更慢，老于 Ampere 的 GPU 会回退到 CPU；MTP 模块未量化；KV cache 和激活未量化，所以 100K+ 上下文的显存仍然是问题。
- **AMD / Quark 视角**：没有 ROCm kernel，也不在 vLLM 里；要用就得自己实现 trellis 解码 kernel。能直接借用的是**方法论**：用 BF16 的 agent 轨迹作校准、只算模型写的 token、评估要跑长程 agent 任务。

## 需要核实的疑点

1. **跨 harness 比较**：对手的 DeepSWE / Terminal Bench 数字是 Unsloth 在 mini-swe-agent、至少 3 次尝试下报的；NariQ 自己是 Claude Code、1 次尝试。论文自己承认"相对各自 BF16 归一化也不能消除 harness 差异"，且 Unsloth 的解题数是从图里读的（±0.5 个任务）。摘要里"已有 ≤3-bit 最多解出 BF16 的 72%"和"NariQ 持平"并不是同一个 harness 下的直接对比。
2. **统计功效**：DeepSWE 只有 113 个任务、每任务 1 次；配对差 +1.9 / +1.5 点，标准误 3.2 / 3.6。"level with BF16"只是"在噪声内"。Terminal Bench 2.5 bpw 是 BF16 的 96%（−2.4 点，s.e. 3.2）。
3. **各改动贡献没有隔离**：图 1 是开发序列，论文自己写"model-token 一步还加了两倍标准误的余量，所以没有单独隔离掩码的作用"。
4. **2.0 bpw 不行**：DeepSWE −7.3，AIME −11.7，Terminal Bench 只有 BF16 的 84%。
5. 单作者，致谢写"AI 工具辅助了写作、文献检索、实现和研究分析"。

## 建议

- 值得读，尤其是第 3 节的评估设置，可以直接拿来设计我们自己的 agent 量化评估。
- 不建议直接跟进算法本身：单模型、自带 fork、没有 ROCm 路径。
- 可以做的小实验：在我们自己的量化管线里，把校准数据换成 BF16 模型的 agent 会话，看 4-bit 以下是否也受益。
