# Towards a Science of AI Agent Reliability — 把 agent 的"成功率"拆成可靠性的四个维度

arXiv:2602.16666 · Stephan Rabanser、Sayash Kapoor、Peter Kirgis、Kangheng Liu、Saiteja Utpala、Arvind Narayanan（Princeton）· cs.AI · 2026-02-18（v3：2026-06-02）· ICML 2026（arXiv 评论栏：Accepted at ICML 2026）
[abs](https://arxiv.org/abs/2602.16666) · [pdf](https://arxiv.org/pdf/2602.16666) · 代码：[princeton-pli/hal-harness](https://github.com/princeton-pli/hal-harness) · 交互看板：[hal.cs.princeton.edu/reliability](https://hal.cs.princeton.edu/reliability/) · 许可：CC BY 4.0

一句话：平均成功率分不清"稳定地做不到"和"偶尔做得到"，也不记录出错的代价。作者借用航空、核电、汽车的可靠性思路，把 agent 可靠性拆成一致性、鲁棒性、可预测性、安全性四个维度、十二个指标（各取 [0,1]），在 GAIA 和 τ-bench（仅核实过的 26 道 airline 任务）上评测 15 个 OpenAI / Google / Anthropic 模型（每任务 5 次重跑、5 种改写、20% 故障注入）。主要发现：24 个月的能力提升只换来很小的可靠性提升；结果一致性普遍偏低，动作类型稳定但顺序不稳；鲁棒性里故障与接口扰动接近满分，指令改写才是差异项；校准明显改善而区分度没跟上；新模型违规率更低但高严重度违规仍在。这是一篇评测方法论文，不提出提升可靠性的方法，也没有量化或压缩实验。

## 导航
- [中文翻译（全文，CC BY 4.0 忠实翻译）](translation_zh.md)：论文图表从 PDF 裁出并内嵌
- [中文精读](reading.org) · [原理与故事](paper.org)
- paper-river 溯源：[zh](../../paper-river/AgentReliability-2602.16666.org) · [en](../../paper-river/AgentReliability-2602.16666_en.org)
- radar 数据：[data/summarized/2026-02-19.json](../../data/summarized/2026-02-19.json)（被 hard_gate 拦下，不在当日 digest 的推荐里）

## Radar-native 分析 (D)

**Triage 状态**：未 accept / reject，未进 seeds。radar 评分 composite 0（bucket = survey，topic_relevance 0、practicality 0，hard_gate = true）。

**对 radar 评分的说明（已对照全文）**
- 评分理由说"与模型压缩（量化、剪枝、蒸馏、KV cache 等）完全无关，属于 agent / tool use 范畴"：对，全文没有量化或压缩实验（搜 quantiz 零命中），hard_gate 的触发符合这个仓库的收录范围。
- 摘要写 14 个模型，是 v1 / v2 的数字；v3 正文与结论是 15 个，本目录按 v3。
- radar 的 "largest model tested: unknown"：论文评测的是闭源 API 模型（GPT-5.5、Gemini 3.1 Pro、Claude Opus 4.7 等），没有参数规模，也没有开源权重模型，所以这个字段本来就无从填。
- 之前我在对话里给的口头概述写成"每个维度取子指标平均"；对可预测性不准：论文式 (2) 里 R_Pred 只取 Brier 一项。总分 R 是一致性、可预测性、鲁棒性三者的简单平均，安全性单独报告。

**同类对比 / novelty**（radar 里与它主题相邻的条目，bucket 不同但问题相关）
- [BenchmarkIllusion 2606.17609](../../paper-river/BenchmarkIllusion-2606.17609.org)：剪枝模型能过选择题却答不出开放题，也是"单一基准分数掩盖行为差异"，但针对压缩。
- [CalInst 2609.18005](../../paper-river/CalInst-2609.18005.org)：给"推理优化如何影响输出质量"搭校准的测量仪器；与本文共享"先审计尺子"的立场，对象是推理优化而非 agent。
- [AgentPerfBench 2609.34683](../../paper-river/AgentPerfBench-2609.34683.org)：评测 agentic LLM 的推理*性能*（吞吐、延迟），本文评测的是行为*可靠性*，两者是 agent 评估的两条正交轴。
- [AgenticRAGEval 2610.05034](../../paper-river/AgenticRAGEval-2610.05034.org)：agentic RAG 评测里的预算分配，与本文的"多次重跑才能估计方差"同属评测协议问题。
- 本文自己的区分点：把一致性、鲁棒性、可预测性、安全性并列成十二个可计算指标，并用同一套协议在 15 个模型上画出"能力对可靠性"的落差；它不涉及任何压缩手段。radar 里没有直接的同类论文。

**趋势 / timing**：resolver 给出的 survey bucket 非 gated 趋势是每天最多约 1 篇，近期很平稳；本文发布于 2026-02-18，v3 在 2026-06 更新，不属于新近突发的热点。对你的场景（比较原始模型与量化模型在 agentic 任务上的表现），它的价值在于现成的指标和协议，不在于结论。

**工程可落地性**
- 实用性：radar 记 practicality 0（因为 gate），但按用途判断，指标本身可直接复用：同一任务重跑 K 次（C_out、轨迹一致性）、同义改写提示（R_prompt）、注入工具故障、任务结束后让模型自评置信度（Brier、AUROC）。这些都不依赖某个特定模型。
- 用于量化模型评估时的建议（我的判断，论文未验证）：量化模型 vs 原模型的对照里，除成功率外至少报 C_out 与 R_prompt 的变化，因为论文显示这两项在原模型上就是最弱或最能区分模型的项；与 *Beyond Accuracy: How Quantization Affects Coding Agents*（arXiv 2611.02368）里"最终精度不变、行为轨迹变了"的观察放在一起，两者互补。
- 门槛与注意：论文 temperature 取 0，推理模型用默认设置；5 次重跑、5 种改写、加上故障与环境扰动，评测成本是单次评测的十几倍；置信度是事后语言化自评，开源量化模型若要看校准，需要另行决定用自评还是 logit；安全判断依赖 LLM 判官，需要自行复核。
- 开放问题（需要回 PDF 或看板核对）：附录 G 的逐模型数字没有在本解读里逐条核对；τ-bench 只剩 26 题，单任务噪声大，模型间小差异不宜过度解读。
