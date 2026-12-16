# DigiWorld · 一个看不见屏幕的脚本，为什么能赢计算机操作基准？

*Computer Use at the Edge of the Statistical Precipice*，Pierluca D’Oro、Sneha Silwal、William Wong 等九位作者，Meta Superintelligence Labs。arXiv:2605.08261 v1，2026-05-07。[论文](https://arxiv.org/abs/2605.08261) · [PDF](https://arxiv.org/pdf/2605.08261v1) · [官方代码和模拟器](https://github.com/facebookresearch/digiworld)

一个约 1 MB 的脚本把源模型曾经成功的动作存下来，测试时照着点，连屏幕都不用看。MobileWorld 的 96 道可运行题上，源模型单次成功率 32.7%，脚本 41.5%。换到会改数据、界面和起始状态的 DigiWorld，源模型 45.7%，脚本只剩 6.9%。这里的两个源模型分别是 Gemini 3 Pro 和 Claude Opus 4.6。作者用这个实验追问两件事：考题有没有区分看屏幕与背坐标，排名的不确定性有没有把抽到哪些场景也算进去。[表 1、附录 B](https://arxiv.org/html/2605.08261v1#S2.T1)

## 阅读入口

- [中文精读](reading.org)梳理回放等价式、Wilson 区间和按层抽样的分工。
- [原理故事](paper.org)从一次付款任务讲到一张有不确定区间的排行榜。
- [中文翻译与逐节复述](translation_zh.md)覆盖正文、附录 A–O、七张表和八幅原图。
- [中文溯源](../../paper-river/DigiWorld-2605.08261.org) · [English lineage](../../paper-river/DigiWorld-2605.08261_en.org)

## Radar 里的位置

仓库 resolver 通过 arXiv 实时定位此文，未返回本地评分、分桶或既有人工取舍；本页和链接的材料据 v1 原文新写。作者研究视觉 Agent 的评测协议。论文没有比较量化格式、推理内核或设备上的吞吐、显存，无法据此推断量化损失、成本或这一方向在 Radar 中的热度。

同仓库的《Towards a Science of AI Agent Reliability》把同一任务的多次行为拆为一致性、鲁棒性、可预测性和安全性。DigiWorld 让界面与后台数据能够独立变化，再检查模型排名随抽到哪些配置、哪些任务而变动多少。两者可以测同一个模型，回答的问题不同。[Agent Reliability 解读](../AgentReliability-2602.16666/README.md)

若关心量化前后的 GUI 表现，可在两个模型上复用同一组场景和初始配置，逐应用记录成对成功率差，并按场景估计该差值的区间。这是基于论文方法的应用设想。现成工程包括 15 个 Android 应用、ADB 驱动和数据库验证器，仍要承担模拟器与大量视觉推理的成本。附录 C 按每模型 7,740 次 rollout 估算工作量，具体抽样口径见[逐节复述](translation_zh.md)。[官方评测说明](https://github.com/facebookresearch/digiworld/tree/main/digiworld_eval)

HAL 的表 A16 固定 GPT-5、交换网页操作脚手架；DigiWorld 的表 1 则固定动作序列、改变界面与起始状态。这两种对照可以分别查清分数的变化来自运行程序还是任务环境。若问题落在量化后的单步工具决策，FAQ 另外测了固定召回率下的误触发率。[HAL 解读](../HAL-2510.11977/README.md) · [FAQ 解读](../FAQ-NeurIPS-155241/README.md)
