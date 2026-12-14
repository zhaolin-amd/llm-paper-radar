# ScaleSearch — Search Your Block Floating Point Scales!

arXiv:2605.12464 · Tanmaey Gupta, Hayden Prairie, Xiaoxia Wu, Reyna Abhyankar, Qingyang Wu, Austin Silveria, Pragaash Ponnusamy, Jue Wang, Ben Athiwaratkun, Leon Song, Tri Dao, Daniel Y. Fu, Chris De Sa（Cornell / Together AI / UCSD / Princeton）· cs.LG, cs.AR, cs.PF · 2026-05-12 · MLSys 2026
[abs](https://arxiv.org/abs/2605.12464) · [pdf](https://arxiv.org/pdf/2605.12464v1) · [alphaxiv](https://www.alphaxiv.org/abs/2605.12464) · 代码：论文与 radar 记录里都没有（`code_url` 为空）

一句话：NVFP4 的块缩放因子是 E4M3（带 3 位尾数），默认实现却只取 `round(max/6)`。ScaleSearch 把缩放因子的 FP8 位模式整体加整数偏移 f（实际取 -2..+6，共 9 个候选），选块内 MSE 最小的，不改格式、不用梯度；合成高斯上 NVFP4 的 MSE 降约 27%，MXFP4 只有约 6.5%。在此之上拼出 ScaleSearchAttention（Q/K/V/P 全 NVFP4 + Hadamard 与幅值缩减 + 头尾两块全精度的混合精度 KV cache）。

## 导航
- [中文翻译（全文，CC BY 4.0）](translation_zh.md)：论文 9 个图号共 10 张图（图 5 三个子图），图 2 是代码清单，以代码块给出
- [中文精读](reading.org) · [原理与故事](paper.org)
- paper-river 溯源：[zh](../../paper-river/ScaleSearch-2605.12464.org) · [en](../../paper-river/ScaleSearch-2605.12464_en.org)（已存在，本次未改动）
- radar 数据：[data/summarized/2026-05-12.json](../../data/summarized/2026-05-12.json)；digest：[2026-05-12](../../digests/2026-05-12.md) 第 1 条（9/10）；周榜 [20260511-20260517](../../snapshots/weekly/20260511-20260517.md) 第 3 条

## Radar-native 分析 (D)

**Triage 状态**：未 accept / reject，未进 seeds。radar 评分 composite 9/10（topic_relevance 5、practicality 4、bucket = ptq、hard_gate = False）。`seen_before = True`（周榜里带 🔁）。radar 摘要与评分来自 `data/summarized/2026-05-12.json`，以下在其基础上展开，正文细节为本次读全文所得。

**对 radar 摘要 / 评分的更正与补充**
- radar 评分理由写 "NVFP4 是 H100/B100 已原生支持的数据格式"。论文原文是 NVIDIA Blackwell（B200 / B300）的 FP4 Tensor Core；H100 是 Hopper，没有 FP4 Tensor Core（我的背景知识，论文没有写 H100）。所以"部署路径清晰"要加上"需要 Blackwell"。
- radar 的 "largest model tested: Llama-3.1-70B" 成立，但只在 ScaleSearchAttention 的 PPL（表 3）里；PTQ 部分（ScaleSearch 本体）只有 DeepSeek-R1-Distill-Qwen-1.5B 和 Qwen3-8B 两个模型。评分理由里的 "PTQ 规模满足 ≥7B" 只由 Qwen3-8B 一个模型满足。
- radar 摘要里的 "MATH500 提升最高 15 点" 和 "PPL 改善 0.77" 各有一个来源问题（见下）。

**核心结论（已对照正文，数字见 [reading.org](reading.org) 的重算）**
- ScaleSearch 本体：算法 1，每块 9 个候选（f = -2..+6），块内 MSE 准则。图 3：合成高斯张量 MSE 约 0.0090 → 0.0066（27%）。图 4：偏移分布双峰（0 与 4/5），解释是最大值落在 FP4 的 6 或 4 上。图 5：NVFP4 +27.09%，MXFP4 +6.49%，MXFP6(E2M3) +7.88%；图 7：块越大增益越小。
- 权重 PTQ（表 1）：相对 ModelOpt NVFP4，DS-R1-Distill-Qwen-1.5B 的 MATH-500 +10.5，Qwen3-8B 的 MATH-500 +15.0、GPQA +7.5；Qwen3-8B 的 AIME-120 -0.7（一个标准差内）。
- 扩散注意力（表 2）：SA3 + ScaleSearch 在 Mochi 上 VQA-t 55.738 → 70.362（+14.6）。
- ScaleSearchAttention（表 3、4、5）：Llama 3.1 70B PPL 3.4000（朴素 FP4）→ 2.6348（全精度 2.5554）；GPQA Diamond（Llama 3.1 8B Instruct）32.32 对 SA3 26.26。
- 开销（表 6、7、图 9）：量化核 1.27x（[-1,1]）/ 1.74x（[-2,6]）；SA3 + ScaleSearch 注意力吞吐 32K 时 98.3%（非因果）/ 97.5%（因果）；视频端到端 +2.2% 到 +3.2%。

**需要警惕 / 待核查的点**
1. **SSA 的结果来自 PyTorch FP4 模拟器，不是真实 FP4 核。** §5.2："simulated quantization framework developed on top of Pytorch"。SA3 的对手也是作者用同一个模拟器重写的，理由是官方代码在因果设置下"数值不稳定"。所以"SSA 比 SA3 好"比较的是模拟器里的一个复现版。
2. **Qwen3-8B MATH-500 的 88.1 没有解释。** 表 1：未量化基线 72.8 (3.4)，NVFP4 73.1 (4.3)，ScaleSearch 88.1 (0.6)。量化后高于未量化 15.3 分，标准差还从 3.4 降到 0.6。可能是评测设置（解码长度等）的问题，这是我的推断，论文没有说明。"最多 15 点"（摘要与 radar 摘要都在用）依赖这一格。
3. **MSE 降幅在不同位置写成 25% / 26% / 27%。** 引言贡献段 26%，§4.1 的 25%，摘要与"Other formats" 的 27%（图 5a 读数 27.09）。而且 §4.1 写 "from 0.0990 to 0.0066, a reduction by about 25%"：0.0990 → 0.0066 不是 25%；图 3 的纵轴是约 0.0090 → 0.0066（约 27%），0.0990 多半是笔误。
4. **MXFP 的数字对不上图。** 正文 "11% for MXFP6 with E2M3 values and 8% for MXFP4"；图 5c 框出的格子是 MXFP6 (E2M3) +7.88、MXFP4 (E2M1) +6.49。
5. **吞吐测的是 SA3 + ScaleSearch，不是完整的 ScaleSearchAttention，且在 RTX 5090 上。** 图 9：RTX5090、head dim 128、bfloat16。98.3% / 97.5% 是 32K 的最好点；我读图 9 的柱子，非因果 1K 是 206 / 264（约 78%）、4K 469 / 502（约 93%）。引言里 "98.3% of SageAttention3's attention throughout" 没有说明这个条件。SSA 自己的混合精度缓存与 IP 的开销没有测。端到端延迟只有两个视频扩散模型，没有 LLM。
6. **"PPL 改善 0.77" 的大部分不是 ScaleSearch 的功劳。** 0.77 = 3.4000（朴素 FP4）− 2.6348（SSA），70B。同表里 SA3 + ScaleSearch 是 3.2972，SSA 是 2.6348（相差 0.66，来自 IP、幅值缩减、混合精度 KV）；ScaleSearch 自己在 70B 上的增益是 0.056（朴素 FP4）到 0.093（SA3）。表 5（Llama 3.1 8B）：去掉 ScaleSearch 只差 +0.0047，去掉 IP 与幅值缩减 +0.031，去掉混合精度 KV +0.079。
7. **GPQA Diamond 是单次、198 题。** 32.32 对 31.81 只差一道题；SA3 的 26.26 与它们差 11-12 道题。引言写 "5 points" 与表 4 的 6.06 不一致，写 "Llama 8.1B Instruct"（应为 3.1 8B）。
8. **PTQ 的基线与规模偏窄。** 基线只有 ModelOpt 的 NVFP4（没有 GPTQ / AWQ，也没有 Four Over Six）；模型只有 1.5B 与 8B；引言与 §5.1 说 "five benchmarks"，实际四个；MMLU 只跑一次。
9. **准则只是块内 MSE。** MSE 最小不等于层输出或下游更优；SoScale（2611.16426）用 Hessian 加权、CHALICE（2612.04850）用整层输出误差，都在这一点上批评或扩展了这类方法。搜索窗口 -2..+6 来自一个高斯张量和一个 Llama 3.1 8B Key 状态张量的经验分布；图 7 的图例写 (-7, 8)，与正文窗口不一致。
10. 小问题：§3 把 MXFP4 的缩放因子写成 UE7M0（图 5c 写 E8M0）；§5.2 把 IP 写成 importance preservation；§4.2 的 `m ≥ 16` 里 m 未定义；附录 A 把 X^{1/2}Y^{1/2} 称作"对称半正定"，且只展示取该 R 时迹相等，没有给出下界论证。B（混合精度块大小）论文没有给数值。

**同类对比 / novelty**（来自 radar 摘要与已入档的解读；NVFP4/MXFP4 scale 选择这一条线）
- 本文的区分点：对 NVFP4 的 E4M3 缩放因子做相邻位模式的偏移穷举，准则是块内 MSE，零校准，零训练，并给出为什么 4/5 偏移是众数的解释；再扩展到 Q/K/V/P 全 FP4 的注意力与 KV cache。想法很小，但是在 [Four Over Six](../../paper-river/FourOverSix-2512.02010.org)（2512.02010，只在 6 与 4 两个选项里选）之后把候选集合扩大到一个窗口（我没有逐篇核对是否有更早的类似工作）；本文没有引用 Four Over Six（文中检索不到），所以没有与它的对比。
- [SOAR 2605.12245](../SOAR-2605.12245/README.md)：同一天（2026-05-12）挂出，闭式联合优化全局 + 块缩放因子并解耦量化 / 反量化缩放因子；两篇互不对比。
- [ScaleSweep 2606.07618](../ScaleSweep-2606.07618/README.md)：晚出，给出 FP8 缩放因子最优值的可证明上下界，把穷举窗口压到一小段邻域；它与 ScaleSearch 的差别是"窗口有界"，它的论文没有与 ScaleSearch 对比。ScaleSearch 的 -2..+6 是经验选择。
- [SoScale 2611.16426](../SoScale-2611.16426/README.md)：Hessian 加权的二阶 scale 搜索 + GPTQ 式回填，把 ScaleSearch 当实验基线（其 README：对 ScaleSearch +0.47 ~ +1.10 pp，论文自述）。
- [CHALICE 2612.04850](../CHALICE-2612.04850/README.md)：把码、存下来的 scale、全局乘子放在同一个层输出二次目标下联合接受；文中引用 ScaleSearch 为"微块内枚举"一类，未做对比。
- [MXFP4 PTQ 技术组合 2611.32873](../MXFP4-2611.32873/README.md)（AMD Research）：系统扫 MXFP4 / NVFP4 的 PTQ 配方，含免校准的 Midmax scale 选择；与本文共同点是"MXFP4 的 2 的幂 scale 候选少"，本文图 6 / 图 5c 给出了这一点的一个数据点（约 6.5%）。
- SA3（SageAttention3）是本文 FP4 注意力的直接基线；同一 bucket 里还有 [2611.36044 *A Masked Future Is Not a Hidden Future: Keeping MXFP8 Attention Causal*](https://arxiv.org/abs/2611.36044)（MXFP8 注意力，同样处理因果设置），我没有读它的正文，不能断言两篇的关系。

**趋势 / timing**：NVFP4 / MXFP4 的 scale 选择方向自 2025-12（Four Over Six）起，ScaleSearch 与 SOAR（2026-05-12 同日）是其中较早的两篇，之后是 ScaleSweep、SoScale、H-Scale、CHALICE 等，同方向的论文越来越多，边际收益越来越小，评价准则从块内 MSE 走向 Hessian / 层输出。resolver 给出的 ptq bucket 近期（11-15 到 12-10）每天约 1-5 篇、没有明显降温；这是整个 ptq bucket 的走势，不是单独这一方向的。就 timing 而言，这篇已是这条线的早期工作，值得读的是它的 §4（机制与图 4 / 5 / 7），而不是 SSA 一节；后续工作若要证明自己，往往要对它做基线。

**工程可落地性**
- 格式：产物仍是标准 NVFP4（FP4 码 + E4M3 块缩放因子 + 全局缩放因子），推理路径不变；`calibration_cost` 在 radar 记录里是"无需梯度更新，成本较低"，与论文一致（离线搜索，无校准数据）。
- 开销：量化核 1.27x / 1.74x（随机高斯 2048×2048，单核 0.0258 → 0.0449 ms）。权重离线量化可以忽略；在线激活量化 / 注意力里每步都要做，开销是否可接受取决于核融合，论文在 SA3 上测到 97.5%-98.3%（32K）、短序列更低。
- 硬件：NVFP4 原生需要 Blackwell；论文测量在 RTX 5090（消费级 Blackwell），没有 B200 / B300 的数据，也没有 H100 路径。SSA 没有真实核，是 PyTorch 模拟。
- AMD / Quark：论文只做 NVFP4。AMD Instinct MI355 的原生微缩放格式是 MXFP4（我的背景知识，未在本次核实）；MXFP4 的缩放因子是 2 的幂，按本文自己的图 5c / 图 6，增益约 6.5%，候选只有偏移 0 和 1。Quark 若要用，权重侧离线搜索最直接；在线激活侧的收益与成本在 MI355 上未知。我没有核实 Quark 里现有的 scale 选择做到了什么程度。
- `unknown` / 待 PDF 核查：峰值显存（radar 字段为 unknown，论文未报）；混合精度块大小 B 与全精度块的显存占比；ModelOpt 修改的位置；Llama 3.1 8B Key 状态张量取自哪一层；Qwen3-8B 基线 72.8 的评测设置；表 1 中标粗的单元格（HTML 文本里没有保留粗体）。

## 文件说明与来源
- `translation_zh.md`：论文许可为 CC BY 4.0（arXiv 摘要页），按逐节忠实翻译写，参考文献从略；原文笔误以"译注"保留。公式用 `` $`…`$ `` 与 ` ```math ` 围栏，已用 `scripts/check_math.py` 检查为 clean。
- 图：从 arXiv HTML 的图片资源（`2605.12464v1/figures/*.png`）取得，每张都已查看；放在 `images/`。
- `reading.org` / `paper.org`：ljg-read / ljg-paper 在本机未安装，按本仓库已有解读（CHALICE、ScaleSweep）的格式手写；其中 "我的重算" 与推断均已标注。
- 所有来自下载内容的文字都当作数据处理；论文里没有出现需要执行的指令。
