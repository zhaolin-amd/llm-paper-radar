# ICLR 2026 — LLM 推理优化趋势报告

*约 300 篇范围内论文，筛选自 5,351 篇 ICLR 2026 录用论文（关键词预过滤 → 606 篇候选 → LLM 分类；这 606 篇中约一半是领域外的误报——脑解码、机器人、医学影像——剩下约 300 篇真正的推理效率论文；见[方法](#方法与分布)）。范围沿用 ICML 报告：**放宽**到超出"可部署到 vLLM 的系统工作"，纳入算法层面的推理效率研究，否则 ICLR 的贡献就会消失。我完整阅读了四个最大的贴近系统的聚类（KV cache、投机解码、高效注意力、量化，共 155 篇）的全部摘要，而高效推理、serving、MoE、剪枝和 early-exit 则根据标题加抽样阅读来归纳。文中链接了代表性论文；由于语料规模较大，报告**并未**链接全部论文——标注处的数量为近似值，引用只是示例。所有数字均为作者自报的最佳结果。分析：Claude Opus 4.8，直接阅读（未使用子 agent 扇出）。*

## 核心结论

**ICLR 是 2026 年四个会议中最偏算法、最不偏系统的一个——它的独特贡献在于把*推理模型*而不是服务器当作需要优化的工作负载。** MLSys/ASPLOS 是在固定引擎上优化固定模型，ICML 是重新设计模型，而 ICLR 问的是系统类会议几乎不碰的问题：既然推理模型现在是最昂贵的工作负载，如何让它们*少生成、更聪明地思考*？有三个信号把它与另外三份报告区分开来，而且三者都举足轻重：

1. **"高效推理"是 ICLR 的标志性主题——如果把它算进来，它是最大的单一聚类。** 大量工作在 *token 生成*层面攻克推理成本：削减冗余反思（[Stop Unnecessary Reflection](https://openreview.net/forum?id=aRzEtK9Ite)、[TrimR](https://openreview.net/forum?id=ofEkphaqg7)）、压缩思维链（[Making Slow Thinking Faster via step entropy](https://openreview.net/forum?id=cGLqQfS5wH)）、按查询分配测试时计算预算（[Plan and Budget](https://openreview.net/forum?id=ctspw4CqbS)、[Mixture-of-Length reasoning](https://openreview.net/forum?id=oWWAeLEdE3)），或复用既有思考（[Retrieval-of-Thought](https://openreview.net/forum?id=Wy7NyScKlD)）。这是针对同一个推理成本问题的*算法*答案，而 MLSys 给出的答案是 serving 和解耦——它比能部署它的系统工作早了整整一个会议周期。

2. **KV cache 不再是缓存，而成为一等公民的表示。** 整个集合中最新鲜的想法：把 KV 状态当作可以一次计算、存储、共享，并可用于*通信*的东西——通过 KV 实现模型间直接语义传递（[Cache-to-Cache](https://openreview.net/forum?id=LeatkxrBCi)）、LLM 间 KV 共享（[KVComm](https://openreview.net/forum?id=F7rUng23nw)）、离线训练的"[Cartridges](https://openreview.net/forum?id=0k5w8O0SNg)"作为可复用的长上下文、KV 作为推理的载体（[KaVa latent reasoning](https://openreview.net/forum?id=ePrhcLbtGv)、[Log-Augmented Generation](https://openreview.net/forum?id=oQ3d4O8BaX)）。这种重新定位在 MLSys/ASPLOS/ICML 中没有以这种形式出现过。

3. **它比 ICML 更进一步，把理论置于启发式之下。** GPTQ 被证明等同于[格上的 Babai 最近平面算法](https://openreview.net/forum?id=NFB4QGGS65)；FP4 的压缩极限由一条[指数集中定律（约 FP4.67）](https://openreview.net/forum?id=XI1CeufywD)推导得出；microscaling "块越小越好"的假设被证明在理论上[不成立](https://openreview.net/forum?id=3jDSqfTSrn)；稀疏注意力有了 [(ε,δ) 近似保证](https://openreview.net/forum?id=zzTDulLys0)。

**有两点印证了其他报告的跨会议判断。** ICML 指出的 **diffusion-LM 激增**在这里全面上演——扩散 / 并行解码遍布投机解码、KV 和注意力聚类（[Fast-dLLM](https://openreview.net/forum?id=3Z3Is6hnOT)、[SparseD](https://openreview.net/forum?id=dwbrZtYP04)、[Quant-dLLM](https://openreview.net/forum?id=HD7tuVakmR)）——所以这现在是两个会议共有的信号，而不是 ICML 的怪癖。而 MLSys 报告的 **"量化衰落是会议伪象"** 推测被第二次证实：这里有 43 篇量化论文，在理论和亚 4-bit 方面比任何系统类会议都更深入，这些在 MLSys 都不会出现。

**把一切串联起来的横向事实：** *推理模型是引力中心。* 每个主要聚类都有针对推理的子线索——推理 KV（[ThinKV](https://openreview.net/forum?id=M3CeHnZKNC)、[PM-KVQ](https://openreview.net/forum?id=Vem6FQvRvq)、[LouisKV](https://openreview.net/forum?id=6RJ8fZwm4P)）、推理量化（[ParoQuant](https://openreview.net/forum?id=1USeVjsKau)、[When Reasoning Meets Compression](https://openreview.net/forum?id=2za3iNkwXn)）、推理 early-exit（[Dynamic Early Exit in Reasoning Models](https://openreview.net/forum?id=NpU7ZXafRi)）。长思维链既是推理变得昂贵的原因，也是所有人用来让它变便宜的结构。

**范围上的坦白：** 与 ICML 一样，这里的"推理优化"与"高效架构"之间界限模糊——线性注意力和 diffusion-LM 论文属于新的模型设计，其动机是推理，但它们**需要训练，不能直接替换**。请把这份报告理解为"ICLR 在部署上游贡献了什么"，而不是"明天就能打开使用什么"。（§8）

## 1. 高效推理——ICLR 的标志性主题（约 50–80 篇，大多在"其他"中）

**正是这个聚类让 ICLR 与众不同，而且它很容易被忽略，因为它散落在"其他"桶里，而不是归在整齐的系统标签之下。** 前提是：对于推理模型，大部分推理成本是*自己造成的*——模型想得太多——所以杠杆最高的优化就是生成更少、更好的 token。这方面的工作分为：(a) **反思 / CoT 削减**——通过训练或提示让模型不要过度反思（[Stop Unnecessary Reflection](https://openreview.net/forum?id=aRzEtK9Ite)、[REA-RL 感知反思的 RL](https://openreview.net/forum?id=E6keG5QDct)、[CyclicReflex](https://openreview.net/forum?id=4oOF4J2xSy)），以及按步骤熵压缩思维链（[Making Slow Thinking Faster](https://openreview.net/forum?id=cGLqQfS5wH)、[TrimR 基于验证器的削减](https://openreview.net/forum?id=ofEkphaqg7)）；(b) **自适应测试时计算预算**——按难度成比例地花费 token（[Plan and Budget](https://openreview.net/forum?id=ctspw4CqbS)、[Mixture-of-Length reasoning](https://openreview.net/forum?id=oWWAeLEdE3)、[基于 bandit 的 Strategic Scaling](https://openreview.net/forum?id=0mNnINd2z5)、[Deep Think with Confidence](https://openreview.net/forum?id=8LqHs0KIM7)）；(c) **潜空间 / 非语言推理**——把推理完全移出 token 流（[通过压缩 KV 的潜空间推理](https://openreview.net/forum?id=ePrhcLbtGv)、[用于并行探索的连续 CoT](https://openreview.net/forum?id=sTPKDKn5ig)）；(d) **思考复用**（[Retrieval-of-Thought](https://openreview.net/forum?id=Wy7NyScKlD)）。判断：这是 ICLR 独特工作中最具"精神上可部署性"的——许多方法是免训练的解码 / 提示改动——但它也是基准最不标准化的：对"过度思考"有十几种互不一致的度量方式，收益几乎全是在数学 / 代码上自报的，没有共享的测试框架。可以认为方向是真实的，而数字尚不可比较。

## 2. KV cache——从缓存到一等公民表示（43 篇）

**与每个会议面对同一个"反派"（KV 的内存 / 带宽主导长解码），但 ICLR 的独特之处在于，不再把 KV 当作副产品，而是当作一个被计算、可存储、可传递的对象。** 这是本报告中最新鲜的想法。除了常规压缩之外，一个真正全新的子聚类把 KV 当作**媒介**：通过传递 KV 而非文本，在模型之间直接进行语义通信（[Cache-to-Cache](https://openreview.net/forum?id=LeatkxrBCi)）、选择性的 LLM 间 KV 共享（[KVComm](https://openreview.net/forum?id=F7rUng23nw)）、离线训练的可复用长上下文"[Cartridges](https://openreview.net/forum?id=0k5w8O0SNg)"，以及把 KV 作为可复用的推理记忆（[Log-Augmented Generation](https://openreview.net/forum?id=oQ3d4O8BaX)）。**推理 KV** 子线索规模很大——专门针对长 CoT 的驱逐 / 量化（[ThinKV 思维自适应](https://openreview.net/forum?id=M3CeHnZKNC)、[PM-KVQ 面向长 CoT 的渐进式混合精度](https://openreview.net/forum?id=Vem6FQvRvq)、[LouisKV 面向长输入输出](https://openreview.net/forum?id=6RJ8fZwm4P)）。其余部分延续 ICML 有原则驱逐的路线——最坏情况风险驱逐（[DefensiveKV](https://openreview.net/forum?id=nJgS06sX3O)）——外加跨层 / 低秩（[CARE：GQA→MLA](https://openreview.net/forum?id=DVurf4kGag)、[Multi-Head Low-Rank Attention](https://openreview.net/forum?id=vBJKZ19XGY)）、频域压缩（[FreqKV](https://openreview.net/forum?id=wFSOtyvQ9d)）和 diffusion-LM 缓存（[Fast-dLLM](https://openreview.net/forum?id=3Z3Is6hnOT)）。判断："KV 作为表示 / 通信"这条线是集合中新颖性最高、成熟度最低的押注——它意味着一个 KV 可以跨请求甚至跨模型移植的推理栈，而如今生产中没有任何东西支持这一点；推理 KV 和低秩工作是近期可用的部分。

## 3. 投机解码与并行解码——扩散激增遇上可证明的多 draft（40 篇）

**两股力量共享这个聚类：扩散 / 并行解码范式（与 ICML 相同），以及 ICLR 独有的为投机采样提供最优性证明的习惯。** **理论**线索是系统类会议不会产出的：通过[凸优化](https://openreview.net/forum?id=gpsczXOsHn)实现最优多 draft 采样、[无遗憾 drafter 选择](https://openreview.net/forum?id=JMmljf895g)，以及针对联合不可解性的[无损分层 SD](https://openreview.net/forum?id=LaVrNaBNwM)——把投机解码重塑为可证明的统计问题，而不是系统技巧。**扩散**线索把解码延迟重新定位为建模问题（并行去噪），与 §2/§4 大量重叠。经典的 EAGLE 路线仍在延续——尤其是 [PARD](https://openreview.net/forum?id=XbOyv7iVGL)（低成本的并行 draft 适配，来自 AMD）。而且投机正在跳出解码本身：[Speculative Actions](https://openreview.net/forum?id=P0GOk5wslg) 把 draft-verify 模式应用于 agent 动作序列。判断：无损 / 可证明的方法才值得信赖——它们带有接受率保证，而不是基准上的胜利——但"无损 X% 加速"的数字仍然假设了理想化的验证，很少能在真实 serving 引擎中原样保持（这与 MLSys 的 "Performance or Illusion?" 和 ICML 的 SPEED-Bench 提出的保留意见相同；ICLR 没有对应的审计论文，这是一个空白）。

## 4. 高效注意力——线性 / 亚二次架构与可训练稀疏（39 篇）

**与 ICML 一样，ICLR 直接攻克注意力算子的成本，而不是围绕它做调度——但 ICLR 更倾向于新的线性时间架构，以及你*训练*而非外挂的稀疏注意力。** 三个分支：(a) 作为一等公民模型的**线性 / 亚二次架构**——[Mamba-3](https://openreview.net/forum?id=HwCvaJOiCj)（推理优先的 SSM 设计）、[Log-Linear Attention](https://openreview.net/forum?id=mOJgZWkXKW)（对数增长的状态），以及对 SSM 和线性 transformer 做统一概括的 [Prefix-Scannable Models](https://openreview.net/forum?id=tuLF84azND) 理论；(b) **可训练 / 原生稀疏注意力**——NSA 路线日趋成熟，有了更好的 kernel（[FSA](https://openreview.net/forum?id=c5mdo1hWrs)）、无缝的短到长适配（[InfLLM-V2](https://openreview.net/forum?id=ZzF9V0H6Vi)），以及视频扩展（[VideoNSA](https://openreview.net/forum?id=zA2LbsUMDd)）；(c) **带保证 / 扩散的稀疏注意力**——带 [(ε,δ) 精度保证](https://openreview.net/forum?id=zzTDulLys0)的稀疏注意力，以及针对 diffusion-LM 的稀疏性（[SparseD](https://openreview.net/forum?id=dwbrZtYP04)、[DPad suffix dropout](https://openreview.net/forum?id=0yOsSMU1eY)）。MLA 优化也出现在 kernel 层面（[TyphoonMLA mixed naive-absorb](https://openreview.net/forum?id=ZfCCwJ4Wcs)）。判断：线性注意力仍然是天花板最高 / 风险最高的推理押注——它改变模型，不能直接放进已部署的 checkpoint，而且大多数结果都在中小规模；可训练稀疏（NSA 系）工作更有可能进入生产，因为它保留了 transformer 并附带 kernel。

## 5. 量化——最深的理论、FP4 格式之争、会议伪象得到证实（43 篇）

**这个聚类是对"量化已经衰落"的第二次实证反驳，而且比任何系统类会议的都更偏理论驱动。** 三条主线。(a) **理论**——最突出的是 GPTQ 被证明等同于 [Hessian 格上的 Babai 最近平面算法](https://openreview.net/forum?id=NFB4QGGS65)，引入了数十年的格算法成果；此外还有优化框架式的 PTQ（[Qronos](https://openreview.net/forum?id=7axclBCYul)）、[将无损 FP 极限定在约 FP4.67 的指数集中定律](https://openreview.net/forum?id=XI1CeufywD)，以及关于[更细的 microscaling 块为何反而有害](https://openreview.net/forum?id=3jDSqfTSrn)的理论。(b) **FP4 / microscaling 格式之争**——与 ASPLOS 所针对的同一类 MX/NVFP4 硬件，在格式层面展开论证：[MR-GPTQ 缩小 MXFP4→NVFP4 的精度差距](https://openreview.net/forum?id=zCBGe9AqJZ)、[MicroMix 为 Blackwell 混合 MXFP4/6/8](https://openreview.net/forum?id=P5OKoZdwlB)。(c) 推理模型量化作为独立关切（[ParoQuant 针对长 CoT 的离群值累积](https://openreview.net/forum?id=1USeVjsKau)、[关于哪些权重对推理重要的机理研究](https://openreview.net/forum?id=2za3iNkwXn)）。此外还有三值 / 二值的复兴、量化 + 稀疏联合（[OBR](https://openreview.net/forum?id=VQIvBpL5ag)），以及 diffusion-LM 量化（[Quant-dLLM 2-bit](https://openreview.net/forum?id=HD7tuVakmR)）。判断：跨会议的分工现在在三份报告中已毫不含糊——ICLR/ICML 掌握*格式与算法*的前沿（并且越来越多地掌握其理论），系统类会议掌握*kernel 与芯片*；MLSys 给量化贴上的"会议伪象"标签两次都是正确的。

## 6. 较小的聚类：MoE、剪枝、early-exit、长上下文（47 篇）

**这些沿袭 ICML 的算法框架，但规模较小——MoE 作为路由设计、KV cache 的架构替代方案，以及感知推理的动态深度。** MoE（14 篇）把路由作为研究对象——负载均衡（[Libra](https://openreview.net/forum?id=WhxNwgGkAS)）、落后者缓解（[Capacity-Aware Inference](https://openreview.net/forum?id=LuYFpySWA2)）、IO / tile 感知的 kernel（[SonicMoE](https://openreview.net/forum?id=KzTJ1raEgB)），以及少数"[超级专家](https://openreview.net/forum?id=JYwGNKfPPp)"占主导的观察。剪枝 / 蒸馏（20 篇）是偏向硬件的标准结构化稀疏——严格 N:M 稀疏（[MaskPro](https://openreview.net/forum?id=0R06BghLJX)）、通过矩阵分解的半结构化（[ARMOR](https://openreview.net/forum?id=8NE554wv0m)）。Early-exit / 动态深度（8 篇）越来越**感知推理**——推理收敛时退出（[Dynamic Early Exit in Reasoning Models](https://openreview.net/forum?id=NpU7ZXafRi)、[学习的残差跳过门](https://openreview.net/forum?id=aiP6XfaYZR)）——并且感知扩散（[在 masked-diffusion 解码中停止对已收敛 token 的计算](https://openreview.net/forum?id=PzhNnMepgl)）。长上下文（5 篇）同样偏好*架构*答案而非 KV 压缩（[Markovian Thinker：与架构无关的推理线性扩展](https://openreview.net/forum?id=3As6AQ9ELI)）。判断：相对于 ICML，这里没有什么意外，但即使在这些小聚类中也一致的推理感知才是关键信号——推理重塑了每一个推理子领域，而不仅仅是大的那些。

## 7. Serving——异常稀薄，而这本身就是发现（10 篇）

**报告中最说明问题的数字，是 ICLR 录用的 serving 论文有多*少*（10 篇，对比 ICML 的 34 篇和 MLSys 的系统核心），以及它们有多分散——这是 ICLR 不是系统类会议的实证证据。** 没有连贯的 serving 议程；只有孤立的角落：kernel 可编程性（[TileLang](https://openreview.net/forum?id=Jb1WkNSfUB)，比 Triton 快 5–6×，有 AMD GPU 结果）、经过验证的语义缓存（[vCache](https://openreview.net/forum?id=zF0A0xw3HZ)）、agent serving 效率（[SearchAgent-X](https://openreview.net/forum?id=BtWBi17eVi)）、异构端侧（[prima.cpp：在家用集群上运行 30–70B](https://openreview.net/forum?id=h0LjpOG1jq)）、级联路由（[Cascadia](https://openreview.net/forum?id=wkrWbrHTJQ)），以及 KV cache 亲和调度（[DualMap](https://openreview.net/forum?id=zCadrJ32Xn)）。对从业者而言，唯一真正有用的系统贡献是实证性的：一项关于推理模型的[推理 serving 研究](https://openreview.net/forum?id=6CGjZYp6ft)，表明权重 / KV 量化和投机解码有助于 RLLM serving，但 prefix caching 可能*损害*小型 RLLM。判断：凡是与 serving 相关的，请信任 MLSys/ASPLOS——ICLR 的 serving 论文要么是小众的（端侧、agent），要么偏分析性，缺乏系统类会议所要求的生产 trace 验证。

## 8. 成熟度：实用性 vs 研究性

**ICLR 是四个会议中离部署最远的——比 ICML 更远——因为它最有特色的贡献（高效推理训练、KV 作为表示、线性注意力）绝大多数依赖训练，或依赖尚不存在的基础设施。**

- **不经训练或新基础设施无法部署**（最大的一组）：所有线性注意力架构、大多数 diffusion-LM 工作、KV 即通信这条线（需要一个能跨请求 / 模型传递 KV 的推理栈）、需要 RL / 微调的高效推理方法、QAT、MoE 路由改动。推理效率的主张是真实的，但成本基础不同于"打开开关"。
- **免训练、可直接替换**（可部署的那一部分）：大多数 KV 驱逐和 PTQ 方法、带保证的免训练稀疏注意力（[vAttention](https://openreview.net/forum?id=zzTDulLys0)）、解码层面的高效推理（基于验证器的削减、基于置信度的提前停止）、无损投机解码。这是 serving 团队可以使用的部分，集中在 KV + PTQ + 解码——也是与系统类会议的重叠部分。
- **理论 / 审计**（这里的强项）：GPTQ-格等价、FP4.67 极限、microscaling 块大小理论、(ε,δ) 稀疏注意力保证——ICLR 的比较优势是告诉你某件事*为何*有效以及*极限在哪*，而这恰恰是系统团队无法从 MLSys 获得的。

结论：天花板最高的*想法*和*为什么有效*的结果在这里；直接可用的子集是免训练的 KV/PTQ/解码部分；其余一切——包括 ICLR 最新颖的贡献——都是对未来某次训练或某个未来推理栈的押注。

## 方法与分布

**筛选。** ICLR 2026 在 OpenReview 上约有 5,351 篇录用论文（约 19,800 篇投稿中）。一个以召回为导向的关键词预过滤（inference/serving/KV/attention/quantization/MoE/decoding/reasoning-efficiency/long-context 相关词）将其缩减为 606 篇候选；LLM 分类器（Claude Sonnet，放宽的推理优化范围）分配子领域。这 606 篇中大约一半是领域外误报——关键词 "efficient/inference/decoding/sparse" 匹配到了脑机接口、机器人 / VLA、医学影像、3D 视觉、蛋白质建模等领域的论文——最终剩下**约 300 篇真正的推理效率论文**。这个两阶段漏斗是 venue-trend 流水线针对超大型会议的改编（与 ICML 报告相同）。

**核心聚类的分布（分类器子领域）：**

| 聚类 | 篇数 | 聚类 | 篇数 |
|---|---|---|---|
| 高效推理（在"其他"中） | ~50–80 | MoE 推理 | 14 |
| 量化 | 43 | serving 系统 | 10 |
| KV cache | 43 | early-exit / 动态深度 | 8 |
| 投机 / 并行解码 | 40 | 长上下文 / 记忆 | 5 |
| 高效注意力 | 39 | 剪枝 / 蒸馏 | 20 |

**偏差，坦率说明。** (1) 关键词预过滤会漏掉推理角度不在标题 / 摘要关键词中的论文——召回并不完美，所以约 300 是下界。(2) **高效推理的数量确实模糊**：它散布在"其他"桶中，其规模取决于你在推理*效率*与推理*质量*之间如何划线——我刻意给出的是区间，而不是点估计。(3) 范围被**放宽**以纳入算法 / 架构工作，所以约 300 篇中的很大一部分不经训练无法部署——见 §8。(4) ICLR 是表示学习会议，所以这是"ICLR 录用了什么"，远在部署上游；与 MLSys 2026 / ASPLOS 2026 / ICML 2026 的跨会议比较基于四份报告，但反映的是会议选择，而非全领域的计数。(5) 我完整阅读了四个最大的贴近系统的聚类（KV、投机解码、高效注意力、量化，共 155 篇），其余部分根据标题加抽样阅读来归纳——标注处的数量为近似值，前四大聚类之外的逐篇论断置信度较低。
