# HAL — arXiv:2510.11977

> 同一个 GPT-5 Medium 跑 Online Mind2Web 的 300 道题，搭配 SeeAct 的成功率为 **42.3%**，整套花费 **171.07 美元**；换成 Browser-Use 后，成功率为 **32.0%**，花费 **736.31 美元**。HAL 把模型、脚手架和基准作为一组来评测，同时记录准确率、费用和逐步执行轨迹，因此能追查分数差出在哪里。[原文表 A16](https://arxiv.org/html/2510.11977v1#A10.T16)

## 论文

- **标题**　Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation
- **链接**　[arXiv](https://arxiv.org/abs/2510.11977) · [PDF v1](https://arxiv.org/pdf/2510.11977v1) · [代码](https://github.com/princeton-pli/hal-harness) · [公开榜单](https://hal.cs.princeton.edu/) · [执行轨迹](https://huggingface.co/datasets/agent-evals/hal_traces)
- **作者**　Sayash Kapoor、Benedikt Stroebl、Peter Kirgis 等 31 位作者。[完整名单](https://arxiv.org/abs/2510.11977)
- **发表**　arXiv v1 发布于 2025-10-13，分类为 cs.AI、cs.CL。ICLR 2026 接收为海报。[会议记录](https://openreview.net/forum?id=vUaY1t64ZZ)
- **许可**　arXiv v1 采用非独占分发许可。[许可原文](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 从一批花了约 1,000 美元又被剔除的实验，解释为什么要检查执行轨迹 |
| 中文伴读 | [reading.org](reading.org) | 固定模型比较脚手架，读成本前沿，核对日志分析的分母 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | 按 v1 用中文逐节复述正文与附录 A1–A10，附 48 幅图和九个基准的成绩表 |
| 溯源倒读 | [中文](../../paper-river/HAL-2510.11977.org) · [English](../../paper-river/HAL-2510.11977_en.org) | 从交互环境、评测框架与成本报告追到 HAL |

正文解读与实验数字取自 [arXiv v1 全文](https://arxiv.org/html/2510.11977v1)。

## Radar 记录

按编号查询时，`resolve_paper.py` 返回 `arxiv-live`。仓库里没有 HAL 的日报评分或分桶记录。

## 同类对比 / novelty

HAL 的实验设计允许固定模型、交换脚手架，也允许固定脚手架、交换模型。保留每道题的完整轨迹，才有可能检查一次得分是否来自按要求完成的动作。

| 论文 | 与 HAL 的关系 |
|---|---|
| [AgentPerfBench](../../paper-river/AgentPerfBench-2609.34683.org) | 也观测完整的 Agent 运行，关注推理吞吐和延迟。HAL 同时追踪任务成功率、API 费用和执行行为。 |
| [Towards a Science of AI Agent Reliability](../AgentReliability-2602.16666/README.md) | 直接使用 HAL 运行评测，增加同题重跑、提示扰动和风险指标。 |
| [DigiWorld](../DigiWorld-2605.08261/README.md) | 通过改变任务初始配置检验 GUI 操作能力，并按场景、配置、重复运行分层估计不确定性。 |
| [量化后的工具触发决策（FAQ）](../FAQ-NeurIPS-155241/README.md) | 固定 FP16 的参考动作，检查量化前后的工具触发分歧，再用外部标签判定动作是否正确。 |

## 实验与工程可落地性

全篇共执行 **21,730 次任务**，覆盖网页、代码、科学研究和客服。主实验口径为 9 个模型、9 个基准，模型调用累计约 25 亿 token，总开销约 4 万美元。主文分析覆盖 186 组运行中的 142 组。[实验设置](https://arxiv.org/html/2510.11977v1#S3) · [附录 A4](https://arxiv.org/html/2510.11977v1#A4)

| 问题 | 实验与口径 | 观测结果 |
|---|---|---|
| 加大推理预算会提高准确率吗？ | 固定模型、脚手架和任务集，比较两种推理档位，共 36 组 | 21 组的准确率持平或下降。[图 3](https://arxiv.org/html/2510.11977v1#S4.F3) |
| 多花钱能换来多少准确率？ | 9 个基准各自画出准确率与美元成本的前沿 | 只有 1 个基准的最贵配置落在该基准的前沿上。[图 2](https://arxiv.org/html/2510.11977v1#S3.F2) |
| 轨迹能揭示哪些评分问题？ | Docent 先审阅 4 个基准的 2,184 条记录，发现 τ-bench few-shot 脚手架的示例泄漏了测试题。图 4 用余下 3 个基准的 1,634 条记录做统计。 | 轨迹显示了查找标准答案、工具故障后的纠正和环境阻塞。修正某个动作是否能挽救整道题，还需要干预实验。[附录 A7](https://arxiv.org/html/2510.11977v1#A7) |

**用于量化推理评测。** 可以在同一任务、同一脚手架下运行 FP16 与量化模型，逐题对比动作并回看失败轨迹。HAL 记录过同名 API 被路由到不同量化版本的情况，因此这样的对照需要记录权重版本、量化配置、服务后端和工具触发条件。HAL 的实验没有控制位宽，也没有给出量化硬件吞吐、峰值显存或可代表在线部署的单任务延迟。[表 2](https://arxiv.org/html/2510.11977v1#S2) · [附录 A3–A4](https://arxiv.org/html/2510.11977v1#A3)

## 趋势定位

有据可查的一条后续路线，是在 HAL 的公共执行框架上加入行为可靠性指标。《Towards a Science of AI Agent Reliability》已经用它研究同一个 Agent 多次运行是否表现一致。Radar 缺少 HAL 的同桶时间序列，无法据此判断这个方向的发文热度。[后续论文解读](../AgentReliability-2602.16666/README.md)

## Triage 结论

尚未人工 triage，未列入 seed 或拒绝记录。
