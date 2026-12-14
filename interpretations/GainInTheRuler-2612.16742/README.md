# When the Gain Is in the Ruler — 增益在尺子里

arXiv:2612.16742 · Jiawei Xin（独立研究者）、Minjie Chen（中国石油西南油气田分公司）· cs.CL / cs.AI / cs.LG · 2026-12-10 · 35 页 14 图，无同行评审场所
[abs](https://arxiv.org/abs/2612.16742) · [pdf](https://arxiv.org/pdf/2612.16742v1) · 代码：论文未给（内部语料因企业保密不公开）· 许可：CC BY 4.0

一句话：在一个生产多文档审计智能体及其后训练栈里，同一批模型输出，换评分口径、换标签归因方式、换观察窗口或改一版裁决 rubric，就能改写排名和结论，幅度超过换训练方法、换随机种子甚至换模型家族。关键数字：213 条工具调用样本上，评分严格度从 L0 放宽到 L3，基座命中 127 → 168（+32.3%），而 14 次运行之间的方法差距只有 0–4 条；760 对配对投票里改一版 rubric 使 46.8% 翻转（319/356 同向）；在匹配的 396 条上分歧为准则 39.4% ≫ 采样 13.1% > 模型家族 12.1%；仅 rubric 版本不同的两个 4B LoRA 适配器在 131 条留出样本上 74.8% 不一致，换种子只有 4.6%（精确 McNemar p = 4.0e-28，c = 0）。作者因此主张准则不只在评估时被读取，还会被写进权重，并给出三层参考架构（程序化事实、银标准、多家族一致）。

## 导航
- [中文翻译（全文，CC BY 4.0 忠实翻译）](translation_zh.md)：14 张图全部从 PDF 裁出并内嵌（HTML 里没有图像）
- [中文精读](reading.org) · [原理与故事](paper.org)
- paper-river 溯源：[zh](../../paper-river/GainInTheRuler-2612.16742.org) · [en](../../paper-river/GainInTheRuler-2612.16742_en.org)
- radar 数据：[data/summarized/2026-12-10.json](../../data/summarized/2026-12-10.json)；digest：[2026-12-10](../../digests/2026-12-10.md#p-2612-16742) 第 7 条（LLM evaluation 栏）；周榜 [20261207-20261213](../../snapshots/weekly/20261207-20261213.md) 第 35 条

## Radar-native 分析 (D)

**Triage 状态**：未 accept / reject，未进 seeds。radar 评分 composite 8/10（topic 4、practicality 4，bucket = eval，不触发硬门槛）。

**对 radar 摘要与评分理由的更正（已对照全文）**
- 摘要里 "largest model tested: unknown" 不准：观察性实验用的是 Qwen3.8-27B（LoRA 或合并权重，15 个 checkpoint；两次 GRPO 也是它），受控微调实验用的是 Qwen3.5 的 0.8B / 2B / 4B / 9B。
- 评分理由里 "当比较 GPTQ/AWQ/FP8 checkpoint 时，评分标准差异（39.4% 分歧）远大于模型差异（12.1%）" 是评分器的外推。论文全文没有任何量化、压缩或低比特实验（搜 quantiz / GPTQ / AWQ / FP8 / compress 零命中）。39.4% 对 12.1% 比的是"改一版 rubric"对"换模型家族"，不是压缩前后 checkpoint 的差。
- 摘要与高亮其余数字（+32.3%、46.8%、89.6%、17.6% → 70.0%、396 条上的 39.4/13.1/12.1、74.8% 对 4.6%、p = 4.0e-28、1.10–1.73 倍）均与正文一致。

**核心结论的核查（我对正文表格手算过）**
- +41/127 = 32.3%；+41/213 = 19.3 个百分点；570 = 321 + 235 + 14；表 10、11 的边际和转移比例；表 16 的放大倍数；三处精确 McNemar（b=126、c=22 → 6.5e-19；b=92、c=0 → 4.04e-28；b=54、c=0 → 1.1e-16）都能复现。
- 需要保留的地方（详见 [reading.org](reading.org)、[paper.org](paper.org)）：(1) 头条 46.8% 的"rubric 版本"同时包含 rubric 文本细化和一次策略 prompt 修订（附录 A.2），而 §7.8.8 的因子分解显示策略 prompt 单独翻转 30.0%–31.1%、rubric 文本单独 18.7%–23.1%，所以 46.8% 没有被拆开报告；(2) 摘要里"换模型家族引起的分歧比同一模型重采样还少"没有统计支持：396 条上 13.1%（Wilson 约 10.2–16.8）对 12.1%（约 9.3–15.7）几乎完全重叠，论文没有检验这一对，且采样用 T=0.7、家族用 T=0；(3) 评分严格度的四档是累积的，"从对变错为零"是构造出来的；(4) 机制 3（窗口敏感性）只有一条 GRPO 轨迹，t 值是未校正自相关的朴素 OLS；(5) 74.8% 的留出集（131 条）全部来自争议红区，种子对照只有两个种子、一个 epoch；(6) 全部内部数据来自单一企业场景，没有专家签字（expert_signatures = 0）。
- 论文内小不一致（按原文保留）：Table 19 的 epoch 1 一致率 0.855 与 Table 20 纯 v1 的 0.832 不同，作者解释为学习率调度不同；图 5 图例写 "3-family consensus"，正文与图注是两模型共识。

**同类对比 / novelty**（来自 radar 的 eval bucket 同类）
- [2611.15671](../../paper-river/NoiseFloor-2611.15671.org) *The Noise Floor of a Quantization Comparison*：量"同一把尺子"在引擎、重启、batch 等因素下的噪声底，针对 Q8_0 / FP8 / Q4_K_M / NVFP4。本文量的是"尺子换版本"的确定性漂移，两者互补：前者给同口径噪声底，后者说口径本身会动多少。
- [2602.10144](../../paper-river/ExactMcNemar-2602.10144.org) *When LLMs get significantly worse*：用 McNemar 检验检测模型退化，是本文用到的统计工具的"正面使用"；本文把同样的检验用在准则、种子、采样的对比上。
- [2609.18005](../../paper-river/CalInst-2609.18005.org) *A Calibrated Instrument for Measuring How Inference Optimizations Affect…*：给推理优化（W4A16、W3A16、early-exit、投机解码）搭校准的测量仪器；与本文共享"先审计尺子"的立场，但关注的是系统侧优化，不涉及 rubric 与训练传递。
- 2608.15046 *Certifying Compressed Language Models: An Audit and a Statistical Tool*：配对等价性检验，GPTQ 对 AWQ 的校准敏感性；是离本文最近的"压缩 + 统计"工作（仓库里暂无对应的 paper-river 或解读）。
- [2612.15967](../../paper-river/AcceptRules-2612.15967.org) *Your Research Loop Is Measuring Noise*：自治实验里的接受规则（e-process、Welch 检验），处理的是随机噪声；本文强调的是确定性的口径偏移，二者放在一起才完整。
- 2612.12138 *LLM Capability Is Not a Scalar*：用 pass@k 轨迹拟合描述推理能力的"形状"，同样反对单一分数，但不涉及准则版本。
- 本文自己的区分点：把"准则"作为与种子、采样、模型家族并列的变量去量化，并用受控微调（中性化系统 prompt、种子对照、剂量、洗出、仅判决、2×2 因子分解）证明它会进入权重；以及没有人类锚点时的三层参考架构。其余同类多数停留在"有偏差、要小心"的诊断层。

**趋势 / timing**：resolver 给出的 eval bucket 趋势（篇/天，仅列有论文的日子）：11-18:1、12-05 至 12-09 各 1、12-10:3，节奏平稳，12-10 突增到 3 篇；同一天的 digest 里本文与 2612.15967 前后相邻，都在讲"评估里的噪声与口径"，说明"评估方法论"这条线正在从 benchmark 设计转向对评估工具本身的审计。就读本文的时机而言，不急，但值得在做任何内部 checkpoint 对比之前读一次。

**工程可落地性**
- 实用性：radar practicality 4/5。可落地的是方法论而非算法：给评测加 criterion 版本号（评分脚本 hash、rubric 版本、裁判模型与 prompt），同时报告噪声底（双样本自一致率、同标签种子对照），可程序化验证的事实不交给 LLM 裁判，比较模型时锁定 harness。这些几乎零成本。
- 复用门槛：论文没有放代码或数据，内部语料保密，所以论文里的数字无法独立复现；但手法（离线重算严格度阶梯、固定输出只改 rubric、配对精确 McNemar）都很简单，换成自己的评测日志就能做。
- 压缩 / AMD / Quark 视角：论文没有压缩实验，直接结论只有方法论层面的提醒：比较压缩前后 checkpoint 时，先固定评分口径并报告同口径噪声底，再谈 delta。其"先验放大随规模递减"的结果提示小模型更接近常数预测器，如果拿压缩后的小模型做裁判或做被评对象，类别先验可能比预期更重，但这是我的推断，论文没有做相关实验。
- 开放问题（需要回 PDF 或数据核对）：unknown 字段只有 peak memory（不适用）；留出集 131 条的逐条信息和 4B 之外规模的置信区间论文没有给全；27B 规模的传递幅度论文明确说不应从 0.8B–9B 外推。
