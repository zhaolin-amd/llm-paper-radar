# DIND — Displacement Is Not Direction: Evaluating Fidelity Metrics for Quantized LLM Deployment

arXiv:2606.19558 · Miloš Nikolić, Ali Hadi Zadeh, Enrique Torres Sanchez, Andreas Moshovos（ByteShape / University of Toronto / Vector Institute）· cs.LG, cs.CL · 提交 2026-06-17 19:59 UTC
[abs](https://arxiv.org/abs/2606.19558) · [pdf](https://arxiv.org/pdf/2606.19558v1) · 无官方代码链接（正文未给）

> 目录名 `DIND` 是我从标题缩写取的，论文没有自己的简称。

一句话：社区用"量化模型对 BF16 的 per-token KLD / PPL"当下游质量的廉价代理。作者在 28 个 Qwen3.6-35B-A3B GGUF 量化版和 41 个 Devstral-Small-2-24B 量化版上检验，发现全 cohort 上 KLD 与 benchmark 综合分强相关（ρ = −0.72 / −0.86），但在接近 BF16 的"silent zone"里相关性消失（ρ = +0.00 / −0.24，p = 0.36）。per-prompt 上 KLD 也只能弱预测失败，不能在两个量化模型之间做路由。解释：score = ref + vol·(2f−1)/N，KLD 对应"分歧数量 vol"，分数还取决于分歧的方向 f。

## 导航
- [中文翻译（全文复述）](translation_zh.md)：arXiv 非独占许可，所以是逐节复述，不是逐句翻译
- [中文精读](reading.org) · [原理与故事](paper.org)
- paper-river 溯源：[zh](../../paper-river/DIND-2606.19558.org) · [en](../../paper-river/DIND-2606.19558_en.org)
- radar 数据：**无**。这篇论文从未进入流水线，`data/summarized/` 里没有评分与摘要（原因见下）。

## Radar-native 分析 (D)

**入档原因与漏抓原因**：手动入档，未 accept / reject，没有 radar 评分。漏抓的原因：
- arXiv 的 submittedDate 是 06-17 19:59 UTC，晚于当天的公布截止，到 06-19 00:00 UTC 才公布，id 在那时才分配（2606.19558）。
- 06-17 的 raw 是 06-18 06:00 UTC 抓的，id 范围 2606.18557–2606.19341；06-18 的 raw 从 2606.19667 起；这篇的 id 落在中间的空档里。
- 当时没有晚公布重查（5 天 recheck 是 12 月 PR #25 才加的），所以没有补回。
- 按 2026-12-08 的实时 API，06-17 的窗口有 272 篇，raw 里只有 178 篇，缺 94 篇。

**评分归属（我的估计，不是流水线打分）**：按 `prompts/relevance.md`，评测方法论 + 量化部署指导属于 `survey` bucket。有多个下游 benchmark（HumanEval、LCB、IFEval、BFCL、GSM8K、MMLU 等），但没有提出新的压缩方法，估计 4–5 分。

**核心结论（已对照正文）**
- 模型与规模：Qwen3.6-35B-A3B（MoE，28 个 GGUF，5 个来源）、Devstral-Small-2-24B（稠密，41 个，3 个来源）。只有这两个模型家族，全是 GGUF + llama.cpp，bpw 范围 1.88–9.84。
- silent zone 的定义：τ 取"使区间内 Spearman 不显著（p > 0.10）的 KLD 截断"，Qwen 0.064（17 个模型）、Devstral 0.027（16 个模型）。附录 C 用不依赖 KLD 的质量定义（≥ 99% BF16 综合分，Qwen 18 个、Devstral 22 个）重做，结论一致（ρ = −0.07 / −0.23）。
- per-prompt（仅 LiveCodeBench，Qwen 的 5 个 silent-zone 量化版）：失败与通过的 KLD 几何均值比 1.08–1.22；与 ByteShape IQ4_XS-3.93bpw 配对的 5 组中，"低 KLD 的赢"准确率 42.3%–49.4%。
- 分解式是恒等式（二元打分的 benchmark 上精确成立；BFCL 与 MMLU 为近似）。silent zone 中 ρ(KLD, vol) 综合 +0.94（Qwen）/ +0.55（Devstral）；控制 vol 后残差 partial ρ = −0.35 (p = 0.17) / −0.20 (p = 0.46)。

**需要警惕的点**
- silent zone 的 τ 就是按"区间内不显著"选的，所以主文里"区间内不显著"有构造成分。附录 C 的质量定义才是独立检验，但它同样截断了质量的取值范围（质量 ≥ 99% BF16），在小样本（n = 18、22）下，相关性的不显著可能只是范围受限加检验力低。作者在 §6 与附录 E 自己承认 CI 很宽，"不显著"不等于"为零"。
- `reading.org` 用附录 F 的 Table 11/12 做了复算（脚本不在仓库里，是我方 agent 的复现，不是论文数据）：把截断点沿 KLD 排序逐个扫，Devstral 在 n = 16 处恰好落在 |ρ| 最小的位置之一（复算约 −0.21，论文是 −0.24，原因没查清），相邻截断给出约 −0.4 到 −0.5；Qwen 在 8–20 个模型的前缀范围内 ρ 都接近 0，较稳。silent zone 的 bootstrap 区间是 Qwen [−0.53, +0.54]、Devstral [−0.63, +0.33]，既含 0 也含 −0.5；按 Fisher-z 估计，n = 17 时检出 |ρ| = 0.5 的检验力约 0.5。所以摘要里的 "collapses" 比数据能支持的强，较稳妥的读法是"在这个样本量下检测不到"。
- "14 种测量变体"并不独立：Table 3 里 PPL ratio、PPL diff、Δlog-PPL 三行的 ρ 完全相同（Qwen +0.09、Devstral −0.25），KLD mean / median / p90 也几乎相同。实际独立的角度大概是 KLD、PPL、top-1 agreement、语料/上下文几类。
- per-prompt 路由实验里的"模型 B"是作者所在公司 ByteShape 的量化版，且 KLD 0.069 刚好在 Qwen 的 τ = 0.064 之外。选它作为被检验对象是否有利于结论，论文没有讨论。
- 同一个路由实验还有一处口径问题：模型 B 在 Table 11 里属于 lossy zone，其余 5 个被比较的模型是 silent zone，所以这个"silent zone 里 KLD 不能路由"的实验实际是 lossy 对 silent 的配对。翻译时还发现几处表内小出入（Table 5 全 cohort 的 f 在 Qwen BFCL/MMLU 上为正、Table 7 的 p 值打印为 0.00、附录 B.2 只展示了 k = 60 与 20），这几条我没有逐一复核，引用前回 PDF 确认。
- 近 BF16 的量化版之间的 benchmark 差距，可能本来就在 benchmark 采样噪声之内（单次运行，非 thinking 模式）。这时 KLD 与分数不相关，也可能只是分数本身没有区分度，而不只是 KLD 失效。论文没有报告 benchmark 的重复运行方差，我也没有核实。
- 不同来源的 GGUF 量化方法、校准语料、混合精度策略各不相同，cohort 内是混杂的，论文把它们当作同类样本。
- Qwen MMLU 因 prompt 格式问题被排除在综合分之外（附录 A），Qwen 全 cohort MMLU 的 ρ 为 +0.39（符号相反）。
- 正文与 Table 2 有出入（我对照表格确认了）：§4.1 说 silent zone 里只有 Qwen GSM8K-v thinking 在 p < 0.05 有信号，但表里 Qwen MMLU 在 silent zone 也是 −0.54*；§4.1 说"每个 benchmark 的 lossy zone 都是强负相关"，但 Qwen 的 IFEval 是 −0.07、BFCL 是 −0.25、MMLU 是 +0.50。
- 结论只来自两个模型家族、一个推理引擎（llama.cpp）。论文自己也这样限定。

**同类对比 / novelty**
- 最近的前作是 Dutta et al. 2024 *Accuracy is Not All You Need*（"flips"），论文明确说是扩展：把 flips 拆成 leapfrog 与 drop，推广到编码、工具调用、数学等任务，并分出 silent zone。新意在这两步，分解恒等式本身是记账。
- Deiseroth et al. 2024（divergent token metrics）、Jaiswal et al. 2024（压缩模型的 benchmark）也被引用为背景。
- 本档案里同类的评估方法论解读：[Beyond Accuracy](../BeyondAccuracy-2611.02368/README.md)（4-bit 量化对 coding agent 轨迹的影响）。两篇的结论方向一致：只看聚合指标会漏掉行为变化。

**趋势 / timing**：评测方法论类（survey bucket）论文在 2026-04 之后被明确纳入收录范围（Survey-R4）。本文的价值是对"拿 llama.cpp KLD 选 GGUF"这个社区惯例的实证反驳，时效性在量化版本爆炸的 Qwen3.6 / Devstral 一代。

**工程可落地性**
- 直接结论：KLD/PPL 只用来筛掉明显损坏的量化版，不用来在近 BF16 候选里排序；排序要跑任务相关的 benchmark，并考虑 benchmark 自身噪声。
- 对 AMD / Quark：Quark 的量化回归通常用 PPL 与少量 benchmark 做门禁。这篇论文支持"PPL/KLD 门禁只能抓大回归"，不能抓 1% 以内的差异。这条是我的引申，论文没有涉及 Quark 或 MXFP4。
- 可复用的做法：把每个 prompt 的通过/失败对 BF16 做 leapfrog / drop 记账，看 vol 与 f，而不是只看总分差。
- 待核查：附录 E 里 silent zone CI 的具体数值；benchmark 的采样次数与方差；Qwen3.6 与 Devstral 的 BF16 参考在 llama.cpp 上的数值是否与 vLLM 一致。
