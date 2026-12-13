# Stochasticity in Agentic Evaluations · 同一道题再跑一次，成绩有多稳定？

Zairah Mustahsan、Abel Lim、Megna Anand、Saahil Jain、Bryan McCann，2025-12-07，arXiv:2512.06710v1。作者引入单次测量的组内相关系数 ICC(1,1)，把不同题目难度造成的差异和同题重复运行的波动拆开。两者都能改变智能体的总分，却对下一轮评测预算有不同含义。[论文](https://arxiv.org/abs/2512.06710v1) · [PDF](https://arxiv.org/pdf/2512.06710v1) · [作者代码](https://github.com/youdotcom-oss/stochastic-agent-evals)

## 从哪里读

| 想了解的问题 | 入口 |
| --- | --- |
| 两个智能体平均正确率相同，为什么重复测量会给出不同结论？ | [原理与算例](paper.org) |
| 如何读 ICC、核对模型比较和选择重跑次数？ | [中文伴读](reading.org) |
| 公式、主实验、附录 A–E、评测提示词和报告卡有哪些细节？ | [全文逐节中文释义](translation_zh.md) |
| 量表信度和题目级统计推断如何用于智能体？ | [中文溯源](../../paper-river/AgenticICC-2512.06710.org) · [English](../../paper-river/AgenticICC-2512.06710_en.org) |

## 同一个指标，两个实验读法

- **GAIA Level 3** 的 26 道难题，每题跑 64 次。GPT-4o Search 与 GPT-5 Search 的正确率分别为 6.6% 和 44.2%，ICC 分别为 0.304 和 0.629。后者在这组题上的正确率更高，题间差异在总方差中的占比也更大。[原文表 2](https://arxiv.org/html/2512.06710v1#Sx5.T2)
- **FRAMES** 的 50 道题同样各跑 64 次。GPT-4o Search 的正确率为 63.54%、ICC 为 0.735，GPT-5 Search 的正确率升至 77.31%、ICC 却降至 0.496。摘要给出的区间上端 0.7118 未包含 GPT-4o Search，此处采用表 3 的逐模型结果。判定两个系统是否有准确率差异，仍要看题目配对后的差值及其区间。[原文表 3](https://arxiv.org/html/2512.06710v1#Sx5.T3)

## 雷达记录与工程价值

这篇通过 arXiv 实时解析取得，没有历史评分或人工 triage。仓库里已有一条与它直接相关的线索：《Anytime-Valid LLM Evaluation》的溯源笔记提到 Mustahsan 等人对同题多次回答相关性的测量。本篇着眼于这种相关性有多大；后续工作考虑评测者分批生成、随时决定是否停止时，如何保持推断有效。缺少同桶历史统计，无法据此估算题目热度。[相关笔记](../../paper-river/AnytimeValidEval-2612.17256.org)

复用这项分析至少需要题目 ID、每次试验的独立结果和相同的计分规则。作者用 o4-mini 判分，把超时和不可恢复的错误记错。所得题内波动会包含模型、工具链、服务与裁判的合并影响。若要比较压缩前后两个模型，可以先记录两边相同题集的逐次结果，再并列报告配对准确率差、题内方差和各自 ICC。论文没有执行压缩实验。[全文与附录](https://arxiv.org/html/2512.06710v1)

若能保存检索轨迹和最终给阅读器的证据包，还可以把这里的题内波动再拆成检索与阅读两层，直接估计更换检索策略时的配对 F1 差。[Agentic RAG Evaluation 解析](../AgenticRAGEval-2610.05034/README.md)
