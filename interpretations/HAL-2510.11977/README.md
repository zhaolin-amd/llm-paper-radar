# Holistic Agent Leaderboard（HAL）

同一个 GPT-5 Medium，在 Online Mind2Web 上搭配 SeeAct 的成功率为 42.3%，搭配 Browser-Use 为 32.0%。前者跑完整套任务花了 171.07 美元，后者花了 736.31 美元。这是 HAL 所测对象的一个例子。榜单的每个点代表模型、脚手架和任务集的具体组合，记录完成了多少任务、花了多少钱，以及执行过程中做了什么。[原文表 A16](https://arxiv.org/html/2510.11977v1#A10.SS5)

Sayash Kapoor、Benedikt Stroebl、Peter Kirgis 等，arXiv:2510.11977。本文按 2025-10-13 发布的 v1 解读，数字取自论文当时的实验。[摘要与版本](https://arxiv.org/abs/2510.11977) · [PDF](https://arxiv.org/pdf/2510.11977v1) · [代码](https://github.com/princeton-pli/hal-harness) · [公开榜单](https://hal.cs.princeton.edu/)

## 阅读入口

- [中文伴读](reading.org) 从固定模型、交换脚手架的对照讲起，再读成本前沿和日志分析的分母。
- [原理与故事](paper.org) 从一批花了约一千美元又被剔除的实验，说明为什么执行轨迹能改变对榜单的判断。
- [中文全文逐节复述](translation_zh.md) 覆盖正文、附录和原图。
- [中文研究脉络](../../paper-river/HAL-2510.11977.org) · [English research lineage](../../paper-river/HAL-2510.11977_en.org)

## 论文给出了什么证据

| 问题 | 实验与口径 | 能读出的结果 |
|---|---|---|
| 加大推理预算会提高准确率吗？ | 固定模型、脚手架和任务集，比较两种推理档位，共 36 组 | 21 组的准确率持平或下降 |
| 多花钱能换来多少准确率？ | 9 个基准各自画准确率与美元成本的前沿 | 只有 1 个基准的最贵配置落在该基准的前沿上 |
| 得分记录了哪些行为？ | Docent 先审阅 4 个基准的 2,184 条记录，发现 τ-bench few-shot 示例泄漏；图 4 的量化分析使用其余 3 个基准的 1,634 条记录 | 能看到绕过任务找答案、工具故障后的纠正、环境阻塞等，需区分观察到的行为与干预的因果效果 |

全篇共执行 21,730 次任务（rollouts），覆盖网页、代码、科学研究、客服四个领域。摘要口径为 9 个模型、9 个基准，语言模型调用累计 25 亿 token，总开销约 4 万美元。并非所有组合都跑全，主文分析覆盖 186 组运行中的 142 组。[原文 §3–4](https://arxiv.org/html/2510.11977v1#S3) · [附录 A4](https://arxiv.org/html/2510.11977v1#A4) · [附录 A7](https://arxiv.org/html/2510.11977v1#A7)

## Radar 中的位置

按编号解析返回 `arxiv-live`。仓库尚无对应的历史评分、同桶趋势或人工接受／拒绝记录，本次从原文整理。它和仓库的 [AgentPerfBench](../../paper-river/AgentPerfBench-2609.34683.org) 都测完整的 Agent 运行，但本文的比较量是任务成功率、API 成本和轨迹行为。后续的 *Towards a Science of AI Agent Reliability* 在同一套 HAL 上加入了重复运行、扰动和风险指标，是能查到的直接延续。[后续论文解读](../AgentReliability-2602.16666/README.md)

对量化推理评测，可复用的是同题、同脚手架下的任务级对照，以及把失败轨迹留给后续审计的机制。若要估计量化对工具调用的影响，还需记录模型权重版本、量化配置、服务后端和触发条件。HAL 记录过同名 API 路由到不同量化版本的情况；论文没有控制位宽做量化实验，也未报告量化硬件的吞吐、峰值显存或可代表在线部署的单任务延迟。[表 2](https://arxiv.org/html/2510.11977v1#S2) · [附录 A3–A4](https://arxiv.org/html/2510.11977v1#A3)

把同一配置重复运行时，DigiWorld 提供按场景、配置和运行次数分层估计不确定性的方法。若比较同一脚手架中的 FP16 与量化模型，FAQ 给出了另一层对照，逐个检查哪些工具触发决定改变，并用外部标签检查其中哪些决定错了。[DigiWorld 解读](../DigiWorld-2605.08261/README.md) · [FAQ 解读](../FAQ-NeurIPS-155241/README.md)
