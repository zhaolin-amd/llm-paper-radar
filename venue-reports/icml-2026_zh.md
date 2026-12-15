# ICML 2026 — LLM 推理优化趋势报告

*共 366 篇范围内论文，筛选自 6,341 篇 ICML 2026 录用论文（关键词预过滤 → 对 762 篇候选做 LLM 分类 → 366 篇被判定为在范围内；见[方法](#方法与分布)）。范围被有意**放宽**，超出了"可部署到 vLLM 的系统工作"，纳入了算法层面的推理效率研究——否则 ICML 的真正贡献就会消失。在这 366 篇中，我完整阅读了四个最大聚类（投机解码、KV cache、量化、高效注意力，共 202 篇）的全部摘要，其余论文则根据标题加抽样阅读来归纳；文中链接了代表作和突出工作，但由于语料规模较大，报告**并未链接全部 366 篇**——数量是精确的，引用只是示例。所有数字均为作者自报的最佳结果。分析：Claude Opus 4.8，直接阅读（未使用子 agent 扇出）。*

## 核心结论

**ICML 是 LLM 推理的算法引擎室，其规模也印证了这一点：约 366 篇范围内论文——大约是 MLSys 2026（57 篇）的 6 倍、ASPLOS 2026（29 篇）的 12 倍。** 系统类会议是在固定引擎上围绕固定模型做优化；ICML 则改变模型、数值格式、注意力算子，乃至生成范式本身。它与系统类会议有两点区别，对通读三份报告的读者而言都至关重要：

1. **它为系统类会议靠启发式完成的事情提供了理论基础。** KV 驱逐有了 Optimal Brain Damage / 信息瓶颈的理论依据（[OBCache](https://openreview.net/forum?id=f58VZpG6ls)、[统一的信息论目标](https://openreview.net/forum?id=2fPbFUJ87k)）；量化有了 SQNR 分解和信息几何（[Dissecting Quantization Error](https://openreview.net/forum?id=7BoFyTPqMr)、[SHARP-Q](https://openreview.net/forum?id=Xn9Eu2x7Hw)）、一条 [QAT scaling law](https://openreview.net/forum?id=fXr3uPr1G5)，以及一项 [INT 与 FP 格式的对比研究](https://openreview.net/forum?id=1GIYHWO9S5)；serving 有了[排队论稳定性分析](https://openreview.net/forum?id=7X91AAKL5B)和[在线 LP 路由](https://openreview.net/forum?id=a51bLzOy1u)；线性注意力有了[可证明的表达能力层级](https://openreview.net/forum?id=JPnA2BI6U5)。如果说 MLSys/ASPLOS 回答的是"能不能跑得更快"，那么 ICML 回答的是"为什么，以及极限在哪"。

2. **它掌握着系统类会议只是"消费"的范式押注。** 扩散 / 非自回归解码以及线性 / 亚二次注意力都**诞生**于此；MLSys 和 ASPLOS 各只有一两篇扩散 drafter 论文，ICML 则有几十篇。

**最大的单一信号是 diffusion-LM 的激增。** 扩散 / 并行解码语言模型已不再是一种新奇事物——它们遍布投机解码聚类（占其大多数），并重现于 KV 缓存（[dLLM-Cache](https://openreview.net/forum?id=guLrgDb2jB)）、注意力（[DiffuMamba](https://openreview.net/forum?id=hLizFuTBsA)）、serving（[Mosaic](https://openreview.net/forum?id=ky9RAeT6ie)）、MoE 和量化。这是与自回归之间真正的范式之争，其动机完全出自*推理*（并行生成 token）。它在 2026 年的系统类会议上几乎没有出现——这是一个值得关注的先行指标：算法层面的押注，比能够为之提供服务的系统工作早了整整一个会议周期。

**一个跨越三份报告、现已得到实证确认的会议分流事实：** MLSys 报告推测，独立的权重量化之所以"衰落"，只是因为纯算法量化被投到了别处。在这里得到了验证——48 篇量化论文，深入 2-bit / 三值 / 1-bit / **亚 1-bit** 领域，外加整套线性注意力文献——这些在 MLSys 一篇都没有。"这个领域已经离开了量化"是错误的；它只是换了*会议*。

**范围上的坦白（这是唯一重要的保留意见）：** 由于范围被放宽到算法层面，这里的"推理优化"与"高效架构"之间界限模糊。许多线性注意力、MoE 路由和 diffusion-LM 论文属于新的*模型设计*，其动机是推理效率，但它们**需要训练，不能直接替换**——这与 MLSys/ASPLOS 默认的"可接入 vLLM"恰恰相反。请把这份报告理解为"ICML 在部署上游贡献了什么"，而不是"明天就能打开使用什么"。

## 1. 投机解码与并行解码——以及 diffusion-LM 的激增（59 篇）

重点不是更快的 draft-and-verify，而是**扩散 / 非自回归生成已成为 ICML 攻克解码延迟的主导方式**，把"投机解码"从系统技巧重新定位为建模范式问题。该聚类中大约一半是 diffusion-LM 解码：让 dLLM 真正胜过优化过的 AR 引擎（[WeDLM](https://openreview.net/forum?id=QwtmbKAOZU) 恢复了因果注意力 / KV cache 兼容性；[d3LLM](https://openreview.net/forum?id=rzBAQT2Fkg)、[Efficient-DLM](https://openreview.net/forum?id=ynRnOqI2W8) 做 AR→dLM 转换），或把 block-diffusion drafter 变成投机引擎（[DFlash](https://openreview.net/forum?id=Oz335dV48X)，6× 无损，超过 EAGLE-3；[Trajectory-Level Speculative Decoding](https://openreview.net/forum?id=pMY15tVUTT)）。经典的 AR-drafter 路线并行延续——超越 KL 的 draft 训练目标（[LK losses]，直接优化接受率）、在线 / RL 适配的 drafter（[When RL Meets Adaptive Speculative Training](https://openreview.net/forum?id=1U0lhpW0VL))、开放的训练基础设施（[SpecForge](https://openreview.net/forum?id=CQOEbxy0tE)）——并且投机解码正在扩散到图像 / 视频 AR 生成（[Speculative Coupled Decoding](https://openreview.net/forum?id=ea4sx1kxDz)）。一个说明成熟度的标志：ICML 现在有了一个*基准*，用来审计 SD 的收益能否在真实引擎中保持（[SPEED-Bench](https://openreview.net/forum?id=Rl2uQlCoQX)）——这与 MLSys 的 "Performance or Illusion?" 所体现的现实检验本能如出一辙，如今也出现在这里。

## 2. KV cache——ICML 为系统启发式提供理论基础的地方（49 篇）

与 MLSys 面对同一个"反派"（KV 的内存 / 带宽主导长解码），但 ICML 的贡献是**用有原则的重要性度量取代启发式**：基于 Optimal Brain Damage 的驱逐（[OBCache](https://openreview.net/forum?id=f58VZpG6ls)）、信息瓶颈（[统一的信息论目标](https://openreview.net/forum?id=2fPbFUJ87k)），或学习 / RL 的未来效用（[Learning to Evict](https://openreview.net/forum?id=0OevIlRMYN)、[ForesightKV](https://openreview.net/forum?id=znV8JHv8b8)）——这直接回应了 MLSys 报告指出的"四种互不兼容的启发式立场"这一未解决的空白。第二个驱动力是**推理模型**：一个很大的子聚类专门针对长 CoT 的 KV（[BeaconKV] 中的 thought-revisiting token、ArborKV 中的树搜索 KV、推理 head 发现），印证了推理是跨会议的工作负载引力中心。除驱逐之外：跨层 / 低秩压缩（[xKV](https://openreview.net/forum?id=XDb69lykA8)、[STAR-KV](https://openreview.net/forum?id=lJjH1q6RwY)）、KV 的亚 1-bit 向量量化（[GSRQ](https://openreview.net/forum?id=HoRGEhSUdN)、[PatternKV](https://openreview.net/forum?id=ozV2cpEgnZ)）、跨请求 / agent 复用（[RelayCaching](https://openreview.net/forum?id=1tbhBSXcyX)）、GPU 原生检索（[ParisKV](https://openreview.net/forum?id=wxD4wTYQXt)），以及——又一次——diffusion-LM 缓存（[dLLM-Cache](https://openreview.net/forum?id=guLrgDb2jB)）。给从业者的判断：如果你想要的是*最佳*的 KV 驱逐规则，而不是"够快"的规则，这里有原则的打分器胜过 serving 引擎中自带的 recency / attention 权重启发式——但大多数会增加每 token 的计算，而这正是引擎设计时想要避免的。

## 3. 量化——依然活跃、深入，并且进入亚 1-bit（与 MLSys 相反）（48 篇）

**这个聚类是对"量化已经衰落"的实证反驳：** 48 篇论文，前沿远低于 4-bit——三值（[CAT-Q](https://openreview.net/forum?id=9uZJLXt7fq)，用少 100,000× 的训练 token 达到 BitNet 的水平）、1-bit（[1-Bit Wonder](https://openreview.net/forum?id=6EGpWhH2yx)）和亚 1-bit（[LittleBit-2](https://openreview.net/forum?id=9TMdlXCn79)）。三条主线：(a) 通过保持函数不变的变换处理**离群值**（[FPTQuant](https://openreview.net/forum?id=2jpCo5lnSZ)，旋转 / 置换 / Sinkhorn——[SINQ](https://openreview.net/forum?id=XQjgmQ8P1n)）；(b) **理论**——用 SQNR 集中-对齐解释变换为何有效（[Dissecting Quantization Error](https://openreview.net/forum?id=7BoFyTPqMr)）、Fisher 几何 PTQ（[SHARP-Q](https://openreview.net/forum?id=Xn9Eu2x7Hw)）、一条 [QAT scaling law](https://openreview.net/forum?id=fXr3uPr1G5)，以及一项 [INT 与 FP 格式的研究](https://openreview.net/forum?id=1GIYHWO9S5)，该研究*反对*硬件在细粒度上走向 FP4 的趋势；(c) 与 ASPLOS 所针对的同一类 MX/NVFP4 硬件的**格式协同设计**（[MixFP4](https://openreview.net/forum?id=dSjVTpQyIk)）——两个会议在此交汇，但 ICML 问的是"哪种格式在信息论上更优"，ASPLOS 问的是"什么数据通路来运行它"。推理模型的量化自成一条线（[ReQAT](https://openreview.net/forum?id=aKY52fnzgc)：FP4 在低熵的数字 / 运算符上失效，恢复了 BF16 的推理精度）。跨会议的解读：ICML 掌握*格式与算法*的前沿，系统类会议掌握*kernel 与芯片*——MLSys 报告给量化贴上的"会议伪象"标签完全正确。

## 4. 注意力本身——重新设计算子，而不只是调度它（46 篇）

**MLSys/ASPLOS 把注意力视为固定不变，只围绕它优化内存 / kernel，而 ICML 直接攻克算子本身的成本**——这是结构上最具 ICML 特色的聚类，分为三个方向。(a) 将**线性 / 亚二次注意力**作为一等公民架构：带理论的近线性（[WildCat](https://openreview.net/forum?id=lfqyLp4hZm)）、delta/Kalman/Bayesian-filter 递归（[Kalman Linear Attention](https://openreview.net/forum?id=9h7sSJe4jN)、[Dynamic Linear Attention](https://openreview.net/forum?id=RH7Ft0pVDP)）、以 Mamba 为骨干的扩散 LM（[DiffuMamba](https://openreview.net/forum?id=hLizFuTBsA)），以及引人注目的结论——[带 KV 绑定的测试时训练其实就是线性注意力](https://openreview.net/forum?id=MpBeXMurIb)——外加针对线性-全注意力混合的[可证明表达能力层级](https://openreview.net/forum?id=JPnA2BI6U5)。(b) 偏重效率 / 硬件的**稀疏注意力**（[TileSparse](https://openreview.net/forum?id=lK2AzLDJal) 感知算术强度、[Faster Than Flash](https://openreview.net/forum?id=r8YhlMRUR2)）。(c) 为其他一切提供养料的**机理理论**：attention sink 和 massive activation 的起源（[Anatomy of Massive Activations](https://openreview.net/forum?id=VUiMZBfHBe)、[Structural Origin of Attention Sink](https://openreview.net/forum?id=dAWFE1gPmJ)）——也就是量化和 KV 论文所引用的"离群值为何存在"的解释。判断：线性注意力是整个集合中天花板最高、风险也最高的推理押注——它改变的是模型，因此不能直接放进已部署的 checkpoint，而且其收益大多仍只在中小规模上得到验证。

## 5. Serving——连 ICML 的系统工作也偏分析（34 篇）

**ICML 确实有一个真正的 serving 聚类，但它的比较优势在这里同样显现：MLSys 带来的是工程，ICML 带来的是分析。** 面向 KV 受限推理的[排队论稳定性框架](https://openreview.net/forum?id=7X91AAKL5B)和[在线 LP 多目标路由](https://openreview.net/forum?id=a51bLzOy1u)，在 MLSys 里你只会看到它们以启发式的形式出现。熟悉的系统主题再次出现——prefill/decode 复用与解耦（[DuetServe](https://openreview.net/forum?id=bu2Pcce6Rq) 自适应 GPU 复用、[HexGen-3](https://openreview.net/forum?id=fVG57FKBNp)、[Not All Prefills Are Equal](https://openreview.net/forum?id=RW23qIUb5f)）、基于输出长度预测的调度（[uncertainty-aware](https://openreview.net/forum?id=I5IMkvVKd7)）、GPU 收割（[ConServe](https://openreview.net/forum?id=eKfWG67mZB)）——以及两个前瞻性的角度：LLM 驱动的 kernel 优化（[KernelBand](https://openreview.net/forum?id=d8e2jBfMpE)，在 kernel 上做 bandit——与 ASPLOS 的 FlashInfer-Bench 同样是"LLM 写 kernel"的押注）和 **agentic serving**（面向多 agent 系统的工作流感知 batching / 调度）。Diffusion-LM serving 也出现在这里（[Mosaic](https://openreview.net/forum?id=ky9RAeT6ie)，为 dLLM 提供 30× 上下文）。判断：与 MLSys 的重叠是真实的，但很浅——需要生产 trace 验证的 serving 想法，更值得信任来自系统类会议的版本；ICML 在 serving 上的价值在于分析性的框架，而不是部署层面的证据。

## 6. MoE——一个路由 / 算法设计空间，而非 serving 税（27 篇）

**MLSys/ASPLOS 把 MoE 当作 serving 税（通信、专家卸载），而 ICML 把路由本身作为研究对象**——基于专家特征向量的免训练路由器（[Eigenvectors of Experts](https://openreview.net/forum?id=H1mxs9qGQX)）、最优传输 MoE 化（[DOT-MoE](https://openreview.net/forum?id=WrXyXq11Yc)）、无需重训的 batch 感知路由（[Opportunistic Expert Activation](https://openreview.net/forum?id=bSLIDztFwx)），以及稠密→MoE 转换。贴近系统的工作依然存在——通过无损压缩实现端侧 MoE（[ZipMoE](https://openreview.net/forum?id=QUL7jp4QDQ)）、专家合并 + 位打包（[PuzzleMoE](https://openreview.net/forum?id=D7pFsC7UAr)）、投机式专家预取（[SpecMD](https://openreview.net/forum?id=hjmbstLYc9)）——此外还有效率-精度 scaling 问题（[Revisiting Efficiency–Accuracy Scaling](https://openreview.net/forum?id=iQRy0io4sb)）。判断：这里持久的贡献是更好的*路由*，它处于系统类会议所构建的每一项 serving 优化的上游——在算法层面解决路由不均衡，ASPLOS/MLSys 所付出的 MoE "serving 税"就会消失一半。

## 7. 较小的算法聚类：长上下文记忆、剪枝、early-exit（43 篇）

**这是 ICML 针对 KV cache 和稠密前向传播提出架构替代方案的地方——这些押注一旦成功，会让系统类会议的整个子领域失去意义。** 长上下文（14 篇）以*循环 / 记忆架构*为主，完全绕开不断增长的 KV cache（[Artificial Hippocampus Networks](https://openreview.net/forum?id=FlJnOeuN8C)、[GradMem](https://openreview.net/forum?id=hoLdhnkP0P) 中的测试时梯度记忆写入、[InftyThink+](https://openreview.net/forum?id=tyul8kXaJU) 中的无限视野推理）——这是与"压缩 KV cache"根本不同的答案。剪枝 / 蒸馏（18 篇）是标准的结构化剪枝 + 低秩（[A3 解析低秩注意力](https://openreview.net/forum?id=aeeo8ZAftQ)、[确定性可微结构化剪枝](https://openreview.net/forum?id=64Kj8z626A)），并偏向推理蒸馏（[Select to Think](https://openreview.net/forum?id=9AIG4VatqI)）。Early-exit / 动态深度（11 篇）包含对哪些层可以跳过的理论（[Skip-It?](https://openreview.net/forum?id=DqcPyN2gjD)）和感知推理的退出（[SpecExit](https://openreview.net/forum?id=5RMsiXvUqS)）。判断：记忆架构这条线是潜伏的黑马——如果循环 / 海马式记忆在长上下文上能匹配注意力的质量，那么整个 KV cache 压缩产业（本报告和 MLSys 报告中各占约三分之一）都将沦为过渡性技术。

## 8. 成熟度：实用性 vs 研究性

**这是 ICML 与系统类会议相反的地方，也是依据以上任何内容采取行动时最重要的保留意见。** MLSys/ASPLOS 偏向已部署或可部署的系统；ICML 则强烈偏向研究原型，并且——关键在于——很大一部分**需要训练或改变架构**，所以根本无法直接替换：

- **不经训练无法部署**（最大的一组）：所有线性注意力架构、大多数 diffusion-LM 工作、QAT 方法、MoE 路由改动、记忆架构。它们的推理效率主张是真实的，但前提是你能训练或转换模型——这与"在 vLLM 里打开开关"的成本基础不同。
- **免训练、可直接替换**（可部署的那一部分）：大多数 KV 驱逐和 PTQ 方法、免训练稀疏注意力、免训练路由（[Eigenvectors of Experts](https://openreview.net/forum?id=H1mxs9qGQX)、[Opportunistic Expert Activation](https://openreview.net/forum?id=bSLIDztFwx)）。这些是 serving 团队可以直接使用的论文，集中在 KV + PTQ——恰好是与系统类会议的重叠部分。
- **现实检验 / 基准**（健康的迹象）：用于投机解码的 [SPEED-Bench](https://openreview.net/forum?id=Rl2uQlCoQX)、[INT 与 FP 研究](https://openreview.net/forum?id=1GIYHWO9S5)、[QAT scaling law](https://openreview.net/forum?id=fXr3uPr1G5)——ICML 像系统类会议一样，也在审计自己的主张。

结论：天花板最高的*想法*在这里（线性注意力、diffusion LM、有原则的压缩），但*可直接使用*的子集是免训练的 KV/PTQ 部分；其余一切都是对未来某次训练的押注。

## 方法与分布

**筛选。** ICML 2026 在 OpenReview 上约有 6,341 篇录用论文。一个以召回为导向的关键词预过滤（inference/serving/KV/attention/quantization/MoE/decoding/long-context 相关词）将其缩减为 762 篇候选；LLM 分类器（Claude Sonnet，放宽的推理优化范围）判定其中 366 篇在范围内。这个两阶段漏斗是 venue-trend 流水线针对非 OpenReview 规模的改编——之所以必要，是因为用 LLM 对全部 6,341 篇分类不成比例。

**366 篇的分布（分类器的子领域，并列时取最大桶）：**

| 聚类 | 篇数 | 聚类 | 篇数 |
|---|---|---|---|
| 投机 / 并行解码 | 59 | serving 系统 | 34 |
| KV cache | 49 | MoE 推理 | 27 |
| 量化 | 48 | 剪枝 / 蒸馏 | 18 |
| 高效注意力 | 46 | 长上下文 / 记忆 | 14 |
| （杂项"其他"） | 59 | early-exit / 动态深度 | 11 |
| 测试时扩展 | 1 | | |

**偏差，坦率说明。** (1) 关键词预过滤可能漏掉推理角度没有出现在标题 / 摘要关键词中的论文——召回并不完美，所以 366 是下界。(2) 范围被**放宽**以纳入算法 / 架构层面的推理效率工作（线性注意力、diffusion LM、MoE 路由），因此这 366 篇中有一部分不经训练无法部署——见 §8。(3) ICML 是算法类会议，所以这是"ICML 录用了什么"，远在部署上游；与 MLSys 2026 / ASPLOS 2026 的跨会议比较基于三份报告，但反映的是会议选择，而非全领域的计数。(4) 我完整阅读了四个最大的聚类（202 篇），其余 164 篇根据标题加抽样阅读来归纳——数量是精确的，但前四大聚类之外的逐篇论断置信度较低。
