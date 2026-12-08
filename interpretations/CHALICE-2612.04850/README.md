# CHALICE — Hardware-Legal Code and Scale Optimization for FP4 Quantization

arXiv:2612.04850 · Hongyaoxing Gu, Keke Li, Zhuoyuan Wu, Hengrui Ma, Ruilin Hu, Jun Zhang, Xinle Du, Jie Zhang 等（阿里 Qwen Business Unit）· cs.LG · 2026-12-03
[abs](https://arxiv.org/abs/2612.04850) · [pdf](https://arxiv.org/pdf/2612.04850v1) · 代码：论文未给

一句话：MXFP4（E8M0 scale）和 NVFP4（E4M3 scale + FP32 全局乘子）里，scale 不能先连续优化再取整：新 scale 会移动 code 的边界，新 code 又会移动最优 scale。CHALICE 在一个冻结的层输出二次目标下，把可部署配置（codes、stored scales、global multiplier）作为整体优化：已有 PTQ 算法（RTN / GPTQ / SOAR 等）负责生成候选，一个统一的准则决定是否接受；global multiplier 对每个候选有闭式解；增量验证器的代价随"移动支撑"的平方增长，而不是随层规模增长。

## 导航
- [中文翻译（全文，CC BY 4.0）](translation_zh.md)：5 张图（HTML 里只有 4 张，缺的总览图按 PDF 编号补上）
- [中文精读](reading.org) · [原理与故事](paper.org)
- paper-river 溯源：[zh](../../paper-river/CHALICE-2612.04850.org) · [en](../../paper-river/CHALICE-2612.04850_en.org)
- radar 数据：[data/summarized/2026-12-03.json](../../data/summarized/2026-12-03.json)；digest：[2026-12-03](../../digests/2026-12-03.md) 第 1 条；周榜 20261130-20261206 有收录

## Radar-native 分析 (D)

**Triage 状态**：未 accept / reject，未进 seeds。radar 评分 composite 7/10（topic 4、practicality 3，bucket = ptq）。

**对 radar 摘要的更正**：摘要写 "largest model tested: Qwen3.5-9B"，实际更大。共 5 个模型：Llama-3.1-8B、Llama-3.1-70B、Qwen3.5-9B、Qwen3.5-35B-A3B（MoE）、Qwen3.8-Flash-Next-125B（MoE），每个跑 MXFP4 和 NVFP4，共 10 组（精读复算）。9B 只是 AIME 增益最大的那个。这也意味着评分里的"最大模型 9B"有误，但对 <7B 硬门槛没有影响。

**核心结论（已对照正文；复算部分来自精读 agent）**
- PPL 基本打平：10 组里 8 组与最强基线相差不超过 0.09，这点成立；两个例外是 Llama-3.1-70B（NVFP4 落后 SOAR 0.129，MXFP4 落后 0.248）。CHALICE 的 PPL 严格最低的只有 2 组；对 GPTQ 的平均差 +0.001，对 SOAR 是 −0.008。
- 平均分只有 4 组领先，幅度 +0.56、+0.56、+0.05、+0.18；对 GPTQ 在 7/10 组领先（平均 +0.16），对 SOAR 在 5/10 组领先。4 个 MoE 组合都没有赢过最佳基线，最多落后 0.65。
- "AIME25 最多 +2.6"：AIME25 只有 30 题，一题是 3.33 分，+2.55 不到一题。另外两处 AIME 领先是 +1.25 和 +0.89。
- Qwen3.5-9B NVFP4 上对 GPTQ 的 +0.56，去掉 AIME 和 GPQA 后是 −0.68；125B MXFP4 上量化模型的 AIME 和 GPQA 比 BF16 高 3–5 分，说明这两项噪声很大。

**需要警惕的点**
- 摘要里的 "PPL 9.28 → 8.81" 来自 Table 4 的设置，与 Table 1 对不上：同一模型同一格式，Table 1 的 RTN / CHALICE / GPTQ PPL 是 8.40 / 8.39 / 8.30，Table 4 是 9.28 / 8.81 / 9.11，CHALICE 与 GPTQ 的先后顺序翻转，Avg 的量级也不同（43 vs 70）。论文没有解释两个设置的差异。
- global multiplier 这个模块在论文自己的数字里没有带来收益：层目标只变 0.094%，PPL 从 9.159 变成 9.387，平均分 +0.37，低于文中提到的 "±0.9 band"（该区间在 §4.4 里没有定义）。一个普通的闭式 scale 求解（ScaleSolve）就占了层 loss 下降的 57%。
- ε 局部最优性只在可选的证书阶段成立；生产配置只扫 3 次，held-out loss 到 8 次还在下降，PPL 只变 0.05（Table 6）。我没有在论文里找到 ε 的取值和证书结果。精读的判断是这个保证实际大概没有到达，这是推断。
- "off-diagonal 能量 99.3% 来自跨区域"，与仅按元素个数估算的比例（约 0.37–2.9%，15/(n−1)）相近，所以这个数字证明不了耦合有多强；理论上耦合收益该在 MoE 路由专家上最大，而 4 个 MoE 组合都没有赢，作者归因于校准集的 ICC（0.65–0.70）。
- 基线：ScaleSweep、4over6、MR-GPTQ、H-Scale、NVIDIA local-Hessian、FOCUS 被引用但没有对比。校准和 PPL 都用 WikiText-2，没给置信区间，AIME / GPQA 的解码设置没给。
- 论文内小不一致（翻译时发现，按原文保留）：引言说五个模型而 §4.1 只列了四个；Table 5 用的是 Qwen3-8B 而其他消融用 Qwen3.5-9B；结论里的 "layer loss 15.46 → 12.35" 在任何一张表里都找不到 15.46；没有 sweep 的 PPL（10.0710）反而比 b = 128（10.0948）好。引用具体数字前建议回 PDF 核对。
- 现有 `paper-river/CHALICE-2612.04850.org` 里有一句 "±0.9 noise"，在论文正文里找不到出处，精读没有采用，引用时要小心。

**同类对比 / novelty**（来自 radar 摘要与已入档的解读）
- 与 [SOAR](../SOAR-2605.12245/README.md) 同属 NVFP4 scale 选择：SOAR 是权重 MSE 下对 scale 的闭式 + 离散搜索；CHALICE 把 SOAR 当候选生成器之一，用层输出的二次目标统一验收，并联合 codes。论文里 SOAR 是基线之一。
- 与 [ScaleSweep](../ScaleSweep-2606.07618/README.md)：只在 FP8 码点邻域里搜 scale，无校准；CHALICE 需要校准且成本更高，论文没有与它对比。
- 与 [SoScale](../SoScale-2611.16426/README.md)、[MXFP4 PTQ 技术组合](../MXFP4-2611.32873/README.md) 同在 FP4 PTQ 的 scale/code 联合优化这条线。
- CHALICE 自己的区分点是"一个准则接受所有候选"和覆盖 MXFP4 + NVFP4 + 对称/非对称；但消融里这几个模块的单独贡献很小（见上）。

**趋势 / timing**：NVFP4 / MXFP4 的 scale 选择方向自 2025-12（Four Over Six）起一路堆到 2026-12，边际收益越来越小：CHALICE 在 PPL 上与 GPTQ / SOAR 基本打平，主要卖点转成"统一框架 + 可证明性质"，而这些性质的证据偏薄。

**工程可落地性**
- 成本：每层是 GPTQ 的 3.2–5.3 倍；125B 一次 77 GPU 小时，GPTQ 是 23。
- 硬件：模拟量化，在 Hopper H20 上跑，没有 Blackwell 实测，没有端到端推理速度。
- AMD / Quark：MXFP4（E8M0 scale、无全局乘子）是 MI355 原生格式，CHALICE 覆盖了它，这是对 Quark 的可迁移点。但 MXFP4 的 scale 是 2 的幂，候选空间更小，增益可能更小（我的推断，没有逐组核对论文里两种格式的增益）。我没有核实 Quark 里的现有 scale 搜索能做到什么程度。
- 待 PDF 核查：Table 1/2 用的是哪一档校准、对称还是非对称变体；Table 7 的 CHALICE 时间是否含 GPTQ 一遍；MoE 的中间维度（用来核对能量占比的估算）；证明细节（精读只读了定理陈述）。
