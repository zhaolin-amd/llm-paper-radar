# CMPQ — arXiv:2611.39190

> GPTQ 逐层量化时，深层看到的校准输入已被前面层的量化误差污染。
> CMPQ 把污染 ΔX 的二阶矩 V 加进 Hessian（Ĥ = H + λ·r·V），让列式补偿少花在噪声大的输入方向上；求解器、checkpoint、推理都不变。

本文件是这篇 paper 的**解读总入口**。radar-native 分析在下方，各角度详读见导航。

## 论文

- **标题**：CMPQ: Compensatory Quantization via Input-Aware Hessian Damping
- **链接**：[abs](https://arxiv.org/abs/2611.39190) · [PDF v1](https://arxiv.org/pdf/2611.39190v1) · [code](https://github.com/pd90506/CMP-Q)
- **作者**：Deng Pan, Grigorii Khvatskii, Xiaobao Huang, Peiyu Li, Shangqian Gao, Ting Hua, Nitesh V. Chawla（圣母大学、佛州州立大学）
- **发表**：v1 2026-11-29 · cs.LG, cs.AI
- **许可**：CC BY 4.0——允许逐句翻译，中文翻译按此做，已署名并链回原文

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 七拍故事版，含"读完要打的折扣" |
| 中文伴读 | [reading.org](reading.org) | 选择性精读，逐段加注，含疑点 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | 全文中文翻译（含公式、表、图） |
| 溯源倒读 | [../../paper-river/CMPQ-2611.39190.org](../../paper-river/CMPQ-2611.39190.org)（中）· [_en](../../paper-river/CMPQ-2611.39190_en.org)（英） | 5 层谱系：OBS/OBD → OBC → GPTQ → GPTAQ → ResComp → CMPQ；OBS/OBD 层与后续工作为推断或"未找到" |

数据来源：[`data/summarized/2026-11-29.json`](../../data/summarized/2026-11-29.json)（radar 摘要与打分）+ arXiv v1 HTML 全文。

## Radar 记录

- composite 7，bucket `low_bits`，topic_relevance 4，practicality 3，未触发 hard gate。
- 这篇一度被 relevance 的 hard gate 误拦（"基线有名字但没数字"），PR #21 放开后重新打分；摘要里确实没有 benchmark 名，但正文有完整表格（6 个零样本任务 + WT2/C4 PPL）。
- 出现在 [2026-11-29 digest](../../digests/2026-11-29.md)。
- **未 triage**（不在 seeds，也不在 rejected）。
- radar 记的"校准开销未明确、峰值显存 unknown"现在能补上：表 8（A100，2-bit）Qwen3-8B 峰值显存 GPTQ 9.2 / GPTAQ 9.8 / CMPQ 10.3 GB，14B 为 13.6 / 14.8 / 15.9 GB；时间在 10-20% 的运行间波动内（8B：GPTQ 47.3 / GPTAQ 39.7 / CMPQ 46.5 分钟）。
- radar 记的"无 benchmark 名"：ARC-c/e、BoolQ、HellaSwag、PIQA、WinoGrande + WikiText-2 / C4 PPL。

## 同类对比 / novelty

radar 里同属 `low_bits` 的近邻没有直接对手；最近的是同一条"校准输入被污染"的线：

- **GPTAQ（arXiv:2504.02692）**：直接对手。目标改成 `‖W X_ref − Ŵ X‖`，加一阶残差项。CMPQ 的差别是把 ΔX 当二阶信息放进 Hessian，不在列更新里加项。radar 的 `data/summarized` 里没有 GPTAQ 本身。
- **Rethinking Residual Errors in Compensation-based LLM Quantization（arXiv:2604.07955，[2026-04-09](../../data/summarized/2026-04-09.json)）**：论文引用的"GPTAQ 补偿漂移"出处。两篇互补：它修 GPTAQ 的一阶项，CMPQ 绕开一阶项。
- **[When Calibration Data Matter in Sub-4-Bit Language Model Quantization（2611.11079）](https://arxiv.org/abs/2611.11079)**：同样是 sub-4-bit 的 GPTQ/AWQ 校准问题，但研究的是校准数据而不是校准输入的污染，可以对照读。
- 其余近邻（NariQ 2611.26157、RTAQ 2611.37751、CodeGEMM 2512.17970）是 trellis / codebook / kernel 路线，不是同一类。

新颖度判断：思路本身不算全新（GPTAQ 已经用 ΔX；"加到 Hessian 里"是 Tikhonov 的一个自然推广），新在把它做成"零改求解器、零改格式"的形态，并给出了推导和等价形式。属于小而干净的改进。

## 趋势定位

`low_bits` 近期 1 到 3 篇/天（11-25 起稳定 3 篇左右），热度在升。但 sub-3-bit 这条线里，趋势其实在 trellis / codebook / 旋转（QuIP# 一类）。
论文自己的表 3 也显示：不微调的 QuIP# 在 2-bit 比 CMPQ 单独强 10 点以上（8B：69.29 对 58.08）。CMPQ 更像是"给 GPTQ 系 solver 的免费补丁"，不是 2-bit 的终局。

## 工程可落地性

- **优点**：Hessian 之外零改动；checkpoint 与 GPTQ 同格式，kernel 不用动，推理无变化。校准多一次 FP16 链前向，显存约 +1 到 2 GB。
- **缺点**：只测了 Qwen3 4B–14B（附录加了 Qwen2.5-7B、Mistral-Nemo-12B）；没有 70B、MoE、长上下文、生成任务；没有端到端速度（本来也没改推理）。
- **AMD / Quark 视角**：Quark 的 GPTQ 路径如果已有"逐 block 前向量化链"，加一条 FP16 链并累 V 的改动很小。但不建议先动手，先确认下一节的疑点。
- **开放问题**（需查代码 / PDF）：见下。

## 需要核实的疑点

1. **V 的结构贡献**：附录表 6（Qwen3-8B 2-bit）λ=0.01 时，各向同性阻尼均值 58.97、对角 57.25、完整 V 58.08；完整 V 只在 λ=0.1 / 1 时明显领先（59.37、59.31 对各向同性的 51.03、49.51）。而主表 6 个格子里有 5 个选的就是 λ=0.01。
   各向同性项在 λ=0.01 时与 GPTQ 默认 percdamp=0.01 同量级，所以主表 2-bit 相对 GPTQ 的大幅提升，有可能主要来自"MSE clip 搜索 + 阻尼"。论文没有"GPTQ + 同 clip 搜索"的基线，是否如此还不确定，要看代码。
2. **seed 方差**：2-bit 四个 seed（表 5），8B 的 CMPQ 均值 55.78±4.43 对 GPTAQ 52.59±1.65，区间重叠；14B 的 WT2 PPL CMPQ 17.23±3.14 比 GPTAQ 14.75±0.45 差，零样本均值仍高（64.89 对 62.82）。
3. **摘要说"2-bit outperforms all baselines"**，基线只有 GPTQ / AWQ / GPTAQ，不含 QuIP#（表 3 里 QuIP# 更强）。
4. **零均值假设**：论文 §7 自己承认，2-bit 下噪声均值占 tr(V) 的比例最大约 0.29 到 0.37。

## 建议

- 暂不 triage 为"必读"，也不必拒。若要跟，先做一个小实验：同一套 clip 搜索下比较 GPTQ / isotropic / full V（复现表 6 的思路）。
- 想要 2-bit 精度，优先看 QuIP# 系；CMPQ 的价值在"不改格式的免费增益"。
