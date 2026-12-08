# SOAR — Scale Optimization for Accurate Reconstruction in NVFP4 Quantization

arXiv:2605.12245 · Chengzhu Bao, Xianglong Yan, Zhiteng Li, Guangshuo Qin, Guanghua Yu, Yulun Zhang（SJTU / Tencent Hunyuan）· cs.LG · 2026-05-12
[abs](https://arxiv.org/abs/2605.12245) · [pdf](https://arxiv.org/pdf/2605.12245v1) · [代码](https://github.com/steven-bao1/SOAR)（摘要称将开源，仓库地址可访问，未核实内容是否已放出）

一句话：NVFP4 的 FP32 全局 scale 和 FP8(E4M3) 块 scale 一直用 max 规则选。SOAR 做两件事：(1) CJSO，固定 FP4 取值 Q 后重建误差对 scale 是二次函数，直接解出全局 scale 和块 scale 的闭式更新，交替迭代；(2) DSS，把"决定 FP4 落点的量化端 scale Δq"和"存进 FP8 字段的反量化端 scale Δd"拆成两个变量，Δd 只在最近的 2 个 FP8 邻居里取，Δq 在 [0.5, 1.5] 倍范围内以 0.01 步长网格搜索，按块重建 MSE 选最小。产物仍是标准 NVFP4 payload，不增加显存，不改推理。

## 导航
- [中文翻译（全文复述）](translation_zh.md)：arXiv 非独占许可，所以是逐节复述，不是逐句翻译
- [中文精读](reading.org) · [原理与故事](paper.org)
- paper-river 溯源：[zh](../../paper-river/SOAR-2605.12245.org) · [en](../../paper-river/SOAR-2605.12245_en.org)
- radar 数据：[data/summarized/2026-05-12.json](../../data/summarized/2026-05-12.json)；digest：[2026-05-12](../../digests/2026-05-12.md) 第 3 条；周/月/半年榜均有收录

## Radar-native 分析 (D)

**Triage 状态**：未 accept / reject，未进 seeds。radar 评分 composite 9/10（topic 5、practicality 4），bucket = ptq，没有触发 <7B 硬门槛。

**核心结论（已对照正文）**
- 模型：LLaMA-3.1-8B、LLaMA-3.2-1B/3B、Qwen3-4B/8B，共 5 个，最大 8B，无 MoE，无 70B。radar 里"largest model tested: unknown"现在补上：8B。
- 设置：主表 Table 1 是 W4A4，但激活用的是标准 NVFP4 在线量化，SOAR 只改权重 scale；W4A16 在附录 Table 6。基线只有 NVFP4 默认、4over6、RaZeR。
- Qwen3-8B W4A4 五个 zero-shot 平均：NVFP4 68.75 / 4over6 69.15 / RaZeR 70.12 / SOAR 70.68。MMLU+GSM8K 平均 75.00 / 76.29 / 76.86 / 77.02。
- 校准成本：SOAR 本身无需校准数据；GPTQ 组合用 WikiText-2 的 128×2048。量化耗时 1B 6.66 min、3B 16.65、4B 21.64、8B 36.29–36.51 min（A800），不算"闭式、很便宜"那一类。
- 内存：与 NVFP4 完全一致（Δq 只在优化时用，不存储）。

**需要警惕的点**
- 摘要的 "consistently outperforms" 偏强。对最强基线 RaZeR 的 Table 1 平均分差：LLaMA-3.1-8B +0.04（72.57 vs 72.53）、Qwen3-4B +0.07（65.86 vs 65.79）、LLaMA-3.2-1B +0.28、3B +0.81、Qwen3-8B +0.56。五行里有两行在噪声量级，单次运行，无 seed、无置信区间。
- W4A16（附录 Table 6）里 SOAR 并非处处领先：LLaMA-3.1-8B 平均 73.42，低于 4over6 的 73.97 和 RaZeR 的 73.96；LLaMA-3.2-1B 58.95，低于 RaZeR 的 59.06。正文只挑了 3B 和 Qwen3-4B 来讲。
- 头条的 "+1.93（相对 NVFP4）" 主要来自 NVFP4 基线在 Qwen3-8B 上的 ARC-E = 73.27（SOAR 79.42）。4over6 同一格是 79.25、RaZeR 78.41，说明这个基线格子本身偏低，不是 SOAR 独有的增益。同一行 HellaSwag 也是 73.27，两格数字相同，疑似录入重复；该模型 W4A16 下 NVFP4 的 ARC-E 是 80.22（据 paper.org 核对 Table 6 的结果，我没有单独复核），这一格在 +1.93 里占 6.15 个点（五项合计差 9.65）。对 RaZeR 的 +0.56 才是比较公平的数字。
- DSS 的"解耦"在论文自己的目标函数下没有理论收益（reading.org 的推导，我复核了逻辑）：式 (7)(8) 是逐元素 MSE，固定 Δd 后重建点集合就是 {c·αΔd}，最优分配是最近邻，对应 Δq = Δd。所以 Δq ≠ Δd 不可能让块内 MSE 更低；若 DSS 有增益，来自对 Δd 的搜索（等价于在 FP8 邻居里选更好的 scale），或下游精度与 MSE 不一致。论文没有"强制 Δq = Δd"的对照实验。reading.org 里的 toy 模拟（i.i.d. 高斯块，重实现的 Algorithm 1，不是官方代码）给出两者差到小数点后第 4 位，只能当旁证。
- 迭代 ablation（Table 7，Qwen3-8B）：1 次迭代 70.39，5 次 70.55，15 次 70.68。也就是 NVFP4 基线 68.75 → 70.39 的大头一轮就拿到了。
- 与 GPTQ 组合（Table 3）：平均分 +0.23 / +0.08 / +0.40，PPL 持平或略差（LLaMA-3.2-1B Wiki2 14.17→14.21，3B 11.57→11.61）。收益很小。
- CJSO / DSS 单独 ablation 只做了 LLaMA-3.2-3B 一个模型（Table 4）：+CJSO 65.64、+DSS 65.50、合起来 66.00，两者增益大致相加。Wiki2 PPL 上 +CJSO 反而略差（11.98→12.04）。
- 表格有排版错误：Table 5 里 MXFP4 的一个行标成 "LLaMA-3.1 1B-Instruct"；LLaMA-3.2-3B 的 FP16 WinoGrande 在 Table 1 是 66.83，在 Table 5 是 68.59。引用具体数字前建议回 PDF 核对。
- 论文与 RaZeR 对比时，RaZeR 沿用自己的激活量化方案，SOAR 用标准 NVFP4 激活，W4A4 下两者的激活侧不同，不是严格控制变量。
- 论文把 "4over6 只有二选一" 当作主要对立面，但没有对比 ScaleSearch（2605.12464，同一天挂出）、Four Over Six 之后的 SoScale、H-Scale、Replay the Curvature，也没有 ScaleSweep（后出）。"领先现有方法" 只对 4over6 和 RaZeR 成立。
- paper-river 里写"每一步都让 MSE 严格下降"：Q 重取最近点、scale 最小二乘更新各自单调，但块 scale 投影到 FP8 之后不保证，Fig. 4 只展示了曲线，没有单调性证明。

**同类对比 / novelty**（同为 NVFP4/MXFP4 scale 选择，来自 radar 摘要与已入档解读）
- 2605.12464 *Search Your Block Floating Point Scales!*（ScaleSearch）：同日出现，在 mantissa 位上细搜 scale。方向最接近，论文未对比。
- 2512.02010 *Four Over Six*：SOAR 的直接前作与基线。SOAR 把二选一换成闭式 + 连续网格。
- 2606.07618 *ScaleSweep*（已入档，[解读](../ScaleSweep-2606.07618/README.md)）：只在 FP8 码点邻域里搜，给出可证明的搜索窗口。SOAR 的 DSS 里 Δd 也只取最近 2 个 FP8 邻居，思路相近；ScaleSweep 不引入连续的 Δq。
- 2611.16426 *SoScale*（已入档，[解读](../SoScale-2611.16426/README.md)）、2608.28113 *H-Scale*：Hessian 加权选 scale，需要激活统计。SOAR 是纯权重 MSE。
- SOAR 的独特点只有一个：Δq ≠ Δd。它等价于"量化时的舍入阈值可以偏离重建用的 scale"，相当于在每个块里做一次免费的裁剪/舍入偏移搜索，不需要改格式。CJSO 本身就是对标量做最小二乘，新意有限。

**趋势 / timing**：NVFP4/MXFP4 scale 选择从 2025-12 的 Four Over Six 起，到 2026-05 的 SOAR、ScaleSearch，再到 2026-06 之后的 ScaleSweep、SoScale、H-Scale、Replay the Curvature，一直是 bucket 里最密的一条。SOAR 在这条线里属于较早一批，后续工作大多改走"加 Hessian"或"给界"，说明纯权重 MSE 的空间已被吃掉大半，本文的增益大部分在 8B 以下小模型上是 0.1–0.8 点。

**工程可落地性**
- 产物是标准 NVFP4（FP4 权重 + FP8 块 scale + FP32 全局 scale），推理侧零改动，这点是真的。
- 校准一次，8B 约 36 分钟，在 A800 上跑的 PyTorch 实现。扩到 70B/MoE 的耗时没有数据；DSS 每块 2×101 个候选，量化时间大概随参数量线性增长，这是我的推断，论文没给 8B 以上的点。
- AMD / Quark：MI355 原生支持的是 MXFP4（E8M0 块 scale、块 32、无全局 scale），我认为不原生支持 NVFP4，没有核实。因此可迁移的是 DSS：Table 5 在 MXFP4 上给 LLaMA-3.2-3B +0.86、Qwen3-4B +0.47、LLaMA-3.1-8B +1.02（正文）。MXFP4 的 Δd 是 2 的幂，"最近 FP8 邻居"要改成相邻指数，Δq 的连续搜索照用。CJSO 的全局 α 在 MXFP4 里不存在，不能直接搬。
- 待 PDF/代码核查：Table 5 的 DSS 在 MXFP4 上具体怎么限制 Δd；Table 1 Qwen3-8B NVFP4 基线 ARC-E 与 HellaSwag 数字相同是否是录入问题；官方仓库是否已放出代码。
