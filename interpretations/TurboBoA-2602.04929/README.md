# TurboBoA — arXiv:2602.04929

> BoA 把 GPTQ 的"层间独立"假设改成 attention 块内的耦合，精度好但要逐个 out-channel 串行量化。
> TurboBoA 保留这个目标，换三招：多个 out-channel 联合量化（闭式补偿）、补前序已量化层传来的误差、量化格跟着权重走（坐标下降）。不要反向传播。

本文件是这篇 paper 的**解读总入口**。radar-native 分析在下方，各角度详读见导航。

## 论文

- **链接**：[abs](https://arxiv.org/abs/2602.04929) · [PDF v1](https://arxiv.org/pdf/2602.04929v1) · code：摘要写 "will be available"（SamsungLabs/TurboBoA），未核对仓库是否已上线
- **作者**：Junhan Kim, Yeo Jeong Park, Seungwoo Son, Chungman Lee, Ho-young Kim, Joonyoung Kim, Yongkweon Jeon（Samsung Research）
- **发表**：2026-02-04 · cs.LG · 页眉 "Published as a conference paper at ICLR 2026"；只有 v1
- **许可**：CC BY-NC-ND 4.0——不允许改编，`translation_zh.md` 是按章节的中文复述，不是逐句翻译

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 七拍故事版 |
| 中文伴读 | [reading.org](reading.org) | 选择性精读，逐段加注 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | 全文按章节中文复述（含公式、表 1–9、图 1） |
| 溯源倒读 | [../../paper-river/TurboBoA-2602.04929.org](../../paper-river/TurboBoA-2602.04929.org)（中）· [_en](../../paper-river/TurboBoA-2602.04929_en.org)（英） | 已有，沿用 |

数据来源：[`data/summarized/2026-02-04.json`](../../data/summarized/2026-02-04.json)（radar 摘要与打分）。

## Radar 记录

- composite 9，bucket `ptq`，topic_relevance 5，practicality 4，未触发 hard gate。
- 推送于 [2026-02-04](../../digests/2026-02-04.md)，PTQ 第 1 条。
- **未 triage**（既不在 seeds，也不在 rejected）。
- radar 里"最大模型 unknown"可补上：**Llama-3.1-70B，2 张 H100 80GB**，但只出现在表 2 的耗时和 INT2 Wiki2 困惑度里，不在主对比表（表 4、5）。

## radar 摘要与论文不一致的地方

- radar 标的 "W4A16/W4A8" 不对。论文测的是 INT2/INT3 weight-only，以及 W2A4 和 W4A4（表 4、5）。
- "3 倍以上加速"只指**联合量化单独**的耗时：表 2 里 N=16 对 BoA 约 3.0x（70B）、3.05x（1B）、3.7x（8B）、4.7x（3B）。
  三项齐上的完整 TurboBoA（表 3），按论文数字换算约 2.1x（1B）、3.4x（3B）、2.4x（8B）。
- 精度提升主要来自"补前序层误差"和"量化格跟着权重走"，不是联合量化。1B 上只做联合量化时 Wiki2 是 41.85，比 BoA 的 40.40 还略差。
- 收益随位宽升高而缩小：INT2 差距大，W4A4 基本拉平（8B：7.496 对 7.474）。

## 同类对比 / novelty

| 论文 | 关系 |
|---|---|
| BoA（Samsung 前作） | 直接前作。TurboBoA 保留其 attention 块目标，N=1 时退化成 BoA（伴读里标为推断） |
| GPTQ（[2210.17323](https://arxiv.org/abs/2210.17323)） | 骨架：Hessian 引导的误差回传；层间独立假设被 BoA 打破 |
| [CDQuant (2406.17542)](../CDQuant-2406.17542/README.md) | 改的是求解器（坐标下降），TurboBoA 改的是目标和速度；CDQuant 的 README 判断两者正交可叠加 |
| [GPTQ-Babai (2507.18553)](../GPTQ-Babai-2507.18553/README.md) | 同属"补偿式 GPTQ"代数框架内的改进，不涉及跨层目标 |
| [Rethinking Residual Errors (2604.07955)](https://arxiv.org/abs/2604.07955) | 同一条线，晚于本文（据 CDQuant / GPTQ-Babai 解读里的归类，未读全文） |

判断：**新点是工程性的**——联合量化的闭式补偿让 BoA 可用，另两招是修补。"attention 块内耦合"的目标来自 BoA，不算新。
联合量化没有理论误差界，作者自己写明是开放问题。

## 趋势定位

`ptq` 桶里"GPTQ 之后怎么更准"是长期热点（2026 年有 ADMM-Q、Two-Stage Grid、OJBKQ、TurboBoA 等）。
本文发表于 2026-02，现在读更多是补 BoA → TurboBoA 这条线的背景；近一个月该桶 1–6 篇/天，热点已转向 MX/NV FP4 格式（见同日解读的 [MXFP4-2611.32873](../MXFP4-2611.32873/README.md)）。

## 工程可落地性

- 不要反向传播，量化时间是 GPU 小时级（70B 用 2 张 H100），对 GPTQ 同类流程是可接受的。
- 只测了 channel-wise 的整数量化；没有分组量化、没有 FP4/MX 格式。迁到 MXFP4 要重做。
- 论文没给的（需要读 PDF 或跑代码确认）：峰值显存、GPTQ 自身耗时、70B 上完整 TurboBoA 的耗时、Qwen / MoE / MMLU / GSM8K / 长上下文结果。
- 校准数据是 WikiText-2，所以 Wiki2 困惑度是同分布评测；超参 α ∈ {0.05, 0.125, 0.25} 按每个模型取最好，论文没说按什么指标挑。
