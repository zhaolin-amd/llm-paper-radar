# YAQA — arXiv:2505.22988

> GPTQ/LDLQ 只看当前层的激活误差 $`\|(W-\hat W)X\|^2`$ ，完全不管后面的层。YAQA 把舍入目标换成整个网络输出的 KL：每个线性层的全模型 Hessian 近似成 Kronecker 积 $`H_O \otimes H_I`$ ，再用 LDLQ 式的两侧自适应舍入去解。
> QTIP 量化器、无微调、Llama 3.1 70B Instruct 2-bit 下，Wiki2 KL 从 LDLQ 的 0.497 降到 0.335（YAQA-B），约低 33%。推理零额外开销，代价是校准阶段要做一次前向加反向传播来估 Hessian。

## 论文

- **标题**　Model-Preserving Adaptive Rounding（YAQA = Yet Another Quantization Algorithm）
- **链接**　[abs](https://arxiv.org/abs/2505.22988) · [PDF v3](https://arxiv.org/pdf/2505.22988v3) · code：[Cornell-RelaxML/yaqa-quantization](https://github.com/Cornell-RelaxML/yaqa-quantization)
- **作者**　Albert Tseng, Zhaofeng Sun, Christopher De Sa（Cornell，QuIP# / QTIP 同组）
- **发表**　v1 2025-05-29；本次读的是 v3（2026-06-03），页眉写 ICML 2026
- **许可**　CC BY 4.0，允许全文翻译

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 七拍故事：从“逐层代理目标”到“端到端 Hessian” |
| 中文伴读 | [reading.org](reading.org) | 精读收敛性定理、余弦相似度误差界，以及 Sketch A/B 的取舍 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | 逐句全文翻译（CC BY 4.0），覆盖正文、附录 A.1–A.11、表 1–9 和图 1–3 |
| 溯源倒读 | [中文](../../paper-river/YAQA-2505.22988.org) · [English](../../paper-river/YAQA-2505.22988_en.org) | OBS → AdaRound → GPTQ/LDLQ → QuIP#/QTIP → GuidedQuant → YAQA，K-FAC/Shampoo 作为 Kronecker 工具线；后续有 GPTQ-2D、BaKron、KronQ、NariQ |

## Radar 记录

- **没有本地评分**：v1 发布于 2025-05，早于 radar 的抓取窗口。这次是用 `resolve_paper.py` 实时从 arXiv 拉的，`data/summarized/` 里没有它的条目。
- 但它在归档里已被多次引用：
  - [BaKron 2608.06291](../../digests/2026-08-06.md#p-2608-06291)（composite 6，ptq）在 `related_methods` 里写的是“基于 BoA/YAQA 的两侧自适应舍入公式扩展”。
  - paper-river 中的 [KronQ](../../paper-river/KronQ-2607.07964.org)、[BaKron](../../paper-river/BaKron-2608.06291.org)、[SLQ](../../paper-river/SLQ-2605.02404.org) 和 [WaterSIC](../../paper-river/WaterSIC-2603.04956.org) 都把 YAQA 列为前序或平行工作。

## 同类对比 / novelty

| 工作 | 和 YAQA 的差别 |
|---|---|
| GPTQ / LDLQ（QuIP） | 只用输入侧 $`H_I = XX^\top`$ ，目标是逐层激活误差。YAQA 证明 LDLQ 是自己在 $`H_O = I`$ 时的特例，并给出“严格更好”的界 |
| GuidedQuant（2505.07004） | 用块对角的经验 Fisher 引入任务损失信息，但没有输出侧反馈，分块超过 4 块后收益饱和，也没有端到端误差界。附录 A.3 证明它等价于块对角 Hessian 上的 LDLQ。表 1 中 70B 2-bit 的 KL 为 0.383，YAQA-B 为 0.335 |
| BoA / [TurboBoA](../TurboBoA-2602.04929/README.md) | YAQA v3 并未引用 BoA，两者是平行工作。BoA 同样用两侧 Hessian，但输出侧只覆盖 attention 块内的耦合，用的是重建目标，不是全模型 KL。TurboBoA 不需要反向传播 |
| DiscQuant | 在局部子空间里对 KL 做梯度下降。表 2 中 INT4 8B 的 KL 为 0.061，比 LDLQ 的 0.038 还差，YAQA-A 为 0.028 |
| Google QAT（Gemma 3 12B） | 4.5 bit、用约 100 倍数据训练后，KL 仍有 0.089；YAQA-B 用 4 bit PTQ 做到 0.056。不过 QAT 的 0-shot 平均分（70.83）反而高于 BF16 |
| 后续：[GPTQ-2D 2607.27042](../../digests/2026-07-30.md#p-2607-27042)、[BaKron 2608.06291](../../paper-river/BaKron-2608.06291.org) | 求解器提速：GPTQ-2D 证明与 YAQA 的舍入结果相同，计算量从四次方降到三次方（70B 单张 A6000，从 8.6 天降到 1.6 小时）。BaKron 用反对角并行加分治，把总计算量降到 $`O(mn(m+n))`$ |
| 后续：[KronQ 2607.07964](../../paper-river/KronQ-2607.07964.org)、[HZ-PTQ 2610.40345](../../paper-river/HZ-PTQ-2610.40345.org)、[NariQ 2611.26157](../NariQ-2611.26157/README.md) | KronQ 只用一次反向传播得到 $`H_O`$ ，并用它做双向旋转和比特分配。HZ-PTQ 在 YAQA 基础上加入激活误差。NariQ 在生产中直接采用 YAQA 式的两侧舍入（几乎所有模块都用两侧） |

真正新的部分有三点：

- 第一个端到端误差界：误差上界由 Hessian 近似与真实 Hessian 的余弦相似度控制。
- 用这个界推出 Kronecker 分解是“对的”近似形式，而不是拍脑袋选出来的。
- 两个近最优的 sketch（A：幂迭代；B：逐序列外积）。

两侧舍入算法本身和 BoA 是同一族（平行工作，v3 未互引）。

## 实验与工程可落地性

**主结果**（表 1，QTIP 量化器 + incoherence processing，无微调，Wiki2 KL）：

| 模型 | bit | LDLQ | GuidedQuant | YAQA-A | YAQA-B |
|---|---|---|---|---|---|
| Llama 3.1 70B Inst | 2 | 0.497 | 0.383 | 0.378 | **0.335** |
| Llama 3.1 70B Inst | 4 | 0.045 | 0.035 | 0.036 | **0.030** |
| Llama 3.1 8B Inst | 2 | 0.356 | 0.317 | 0.284 | **0.241** |
| Llama 3.1 8B Inst | 4 | 0.019 | 0.018 | 0.015 | **0.013** |

- **加上 recovery finetuning 后（表 4）**：差距缩小，但 KL 仍比 LDLQ 低约 10–20%。这说明 YAQA 用到的跨层信息，recovery FT 只能补回一部分。
- **量化器无关**：表 2 用普通 INT4，表 6 不做 incoherence processing，YAQA 依然领先。所以它可以接在 INT4/FP4 组量化后面，替换 GPTQ 这一步，不绑定 QTIP 的 trellis kernel。
- **校准成本可调，不是硬门槛**（附录 A.2、表 9）：
  - 需要整模型的前向加反向传播。70B 量级的反向传播要多卡。
  - 论文的满配设置：10B 模型上 Sketch A 约 20 GPU·h（20M token，≤3 轮幂迭代），Sketch B 约 30 GPU·h（64K × 2K token）。
  - 但序列数可以大幅减少。表 9（Qwen 3 8B，2 bit）：Sketch B 只用 2K 序列、约 1 GPU·h，KL 为 0.227；LDLQ 用 4K 序列、1.5 GPU·h，KL 为 0.285。从 2K 加到 64K 序列，KL 只再降到 0.205。所以低配 YAQA 的校准成本和 LDLQ 同一量级。
  - Hessian 存储约为 LDLQ 的 2 倍（ $`H_I`$ 为 $`O(n^2)`$ ， $`H_O`$ 为 $`O(m^2)`$ ），且必须用 FP32，TF32 会失去正定性。
  - 舍入求解本身约为 LDLQ 的 2 倍耗时（论文口径，按顺序步数算）。GPTQ-2D 报告的 70B 需要 8.6 天，按的是总计算量口径，两者不可直接比较。
- **推理侧零开销**：产出的仍是普通量化权重，部署路径（含 AMD 上的 INT4/MXFP4 kernel）不用改。
- **对 Quark 的意义**：可以作为 GPTQ 的高精度替代 rounding 后端，适合离线、一次性产出要发布的低比特 checkpoint（2–3 bit 时收益最大，4 bit 时 KL 绝对值已经很小）。
- **理论界的局限**（见 [reading.org](reading.org)）：“端到端”误差界每次只扰动一层，其他层假设不变。界里含有舍入误差 Δ 本身，只能事后评估。“可证明优于 LDLQ”比较的是两个上界，并要求 $`H_O`$ 足够低秩。
- **待核实**：论文没有报 MoE 或 >70B 的结果，也没有和 W4A4/激活量化的组合实验。

## 趋势定位

“把输出侧曲率 $`H_O`$ 带回舍入”这条线在 2026 年明显升温：

- [TurboBoA](../TurboBoA-2602.04929/README.md)（2026-02，score 9）
- [KronQ](../../digests/2026-07-13.md#p-2607-07964)（2026-07，COLM 2026，score 6）
- [BaKron](../../digests/2026-08-06.md#p-2608-06291)（2026-08，score 6）

此外还有 GPTQ-2D（2026-07）、HZ-PTQ（2026-10，score 7）和 NariQ（2026-11）。除 TurboBoA 外都直接以 YAQA 为出发点，主攻“降低 $`H_O`$ 的估计和求解成本”。YAQA 是这条线的理论锚点，值得精读。

反方向的证据：[SLQ 2605.02404](../../paper-river/SLQ-2605.02404.org) 认为 YAQA 达不到 “DL 标准”，而且系统复杂度更高，用更简单的方法加上正确的定义来对标它。

证据范围只限于 radar 归档中显式提到 YAQA 的条目，没有做全网引用检索。

## Triage 结论

尚未 triage（不在 `seeds.yaml`，也不在 `rejected.jsonl`）。由于不在 radar 抓取窗口内，它也从未出现在 digest 里。
