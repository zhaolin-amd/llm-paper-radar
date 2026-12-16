# 量化之后，模型还会在同一刻调用工具吗？

*Benchmark Recovery Does Not Certify a Frozen Tool-Trigger Contract After Quantization*，Rui Li、Shuang Cao（Hill Research），NeurIPS 2026 poster。会议条目 155241，OpenReview 投稿号 20825，记录 ID 为 `7CU4DLB7yh`。[会议摘要](https://neurips.cc/virtual/2026/poster/155241) · [OpenReview](https://openreview.net/forum?id=7CU4DLB7yh) · [作者海报](https://neurips.cc/media/PosterPDFs/NeurIPS%202026/155241.png)

Llama-3.1-70B 和 Qwen-2.5-72B 在 W4A16 下，用常规损失做量化感知训练，再给量化模型重选动作阈值，MMLU 已能回到 FP16 的 0.3 分以内。但在工具调用召回率同为 90% 的位置，两者的误触发率仍比 FP16 分别高 **4.2、3.8 个百分点**。这个比较把「答题能力回来了」和「该出手时才出手」拆成两项独立的验收。[会议摘要](https://neurips.cc/virtual/2026/poster/155241)

## 阅读入口

- [中文伴读](reading.org)解释 FP16 动作标签、阈值重调、固定召回下的误触发率。
- [原理与实验故事](paper.org)从同一句指令为何引出不同动作讲到 FAQ 的消融。
- [作者摘要和官方海报逐项中文解说](translation_zh.md)给出两组对照的数值和原图。
- [研究脉络（中文）](../../paper-river/FAQ-NeurIPS-155241.org) · [Research lineage (English)](../../paper-river/FAQ-NeurIPS-155241_en.org)。

## Radar 里的位置

日报解析器按题名没有命中本地记录，未取得这篇的日报评分、分桶或人工接受／拒绝记录。仓库的 NeurIPS 2026 会议报告已经提到它，归入了面向部署的量化评估。会议收录与日报的选题轨迹是两类记录。[中文会议报告](../../venue-reports/neurips-2026_zh.md)

仓库里的 *Beyond Accuracy* 在实际 coding-agent 轨迹上测量量化后工具使用和失败模式。本文把分析单位缩小到同一回合的一个动作门槛，能够固定 FP16 动作、控制重调权限，识别最终分数遗漏的行为变化。*Towards a Science of AI Agent Reliability* 用重跑、提示改写和故障注入评估一致性等指标，可以回答这些变化在交互任务中如何出现。这些相邻工作提供不同的测量粒度；本条缺少同分桶统计，不能据此推断论文数量的趋势。[Beyond Accuracy 解读](../BeyondAccuracy-2611.02368/) · [Agent Reliability 解读](../AgentReliability-2602.16666/)

**部署含义。** 已有代理若开放 FP16 和量化版的连续动作分数，便可以在相同回合上作配对回放，并留出独立样本检验。只保留最终答案的历史评测还需要增加分数、阈值、动作与外部标签的记录。论文公开摘要和海报没有给推理延迟、峰值显存或 AMD 硬件实测，不能由模型位宽推算这套方案的服务收益。[作者海报](https://neurips.cc/media/PosterPDFs/NeurIPS%202026/155241.png)

**来源范围。** 已核对 NeurIPS 摘要、作者原始海报及 OpenReview 终稿元数据。当前环境访问正文 PDF 与补充材料时，OpenReview 要求额外验证。本文用来源名称标清数值，逐项解说覆盖摘要和海报；正文及附录的逐节复述待核。[正文入口](https://openreview.net/pdf?id=7CU4DLB7yh) · [补充材料入口](https://openreview.net/attachment?id=7CU4DLB7yh&name=supplementary_material)

HAL 保存同一道题的完整工具轨迹，可用来找出边界翻转后，Agent 是否在后续步骤纠正了动作。DigiWorld 把同类任务放到多个起始配置下运行，可以进一步检查动作差异是否集中在某类界面或状态。这两项属于后续可做的实验。[HAL 解读](../HAL-2510.11977/README.md) · [DigiWorld 解读](../DigiWorld-2605.08261/README.md)
