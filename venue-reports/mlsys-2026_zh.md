# MLSys 2026 — LLM 推理部署优化趋势报告

*在约 135 篇录用论文中，有 57 篇的主要贡献是 LLM serving。所有数字均为作者自报的最佳结果（"最高 X"，通常是微基准）——是上限，而非预期值。单一系统类会议，自动筛选的集合——见[论文分布](#论文分布)。分析：Claude Opus 4.8，直接阅读全部 57 篇摘要（未使用子 agent 扇出）。*

## 核心结论

几乎一切都由两股相互独立的力量驱动，而它们不相上下本身就是发现：**2026 年没有任何单一技术占主导**，因此优化 LLM 推理的团队无法靠买一个修复方案解决问题——量化、驱逐、解耦和新硬件同时处于活跃状态，选择哪一个取决于使用者自己的流量，而不是某种已收敛的最佳实践。**工作负载：** 推理模型把成本中心从 prefill 移到了受内存限制的 decode，而 agent / RAG / 多轮对话打破了服务器设计时所依赖的"请求相互独立"这一假设。**硬件：** 新一代 NVIDIA 拉大了计算与内存 / 互连之间的差距，而异构性（AMD、GH200、客户端 GPU、手机）已从边缘情况变成设计需求——推动了最大的类别，即 kernel / 编译器，其中没有一项与 KV 有关。

它们在 **KV cache** 处交汇（57 篇中约 15–20 篇，是争夺最激烈的单一对象，但不占多数）——而值得注意的不是它有争议，而是**有四种互不兼容的答案在争夺同一个对象，且没有统一**：量化它、驱逐它、通过计算复用避免触碰它，或把它作为持久状态进行复制 / 传输（四者的细节见 §1）。这是该领域技术现状中真实存在的空白，而不是本次调研造成的伪象——从业者必须根据自己工作负载的冗余模式来下注，而不是遵循一个公认的方案。

对塑造一切的约束（冻结的权重 + 既有引擎）的一种解读：算法上唾手可得的成果基本已被摘完，所以现在能发表的是围绕固定模型和固定引擎的系统级编排——这也解释了为什么独立量化在这里几乎消失（§5），尽管它作为研究主题在别处并未消失（是会议效应，而非领域效应）。而在这两个根本力量中，只有一个能自我复利：硬件不对称是周期性的——厂商最终会回应本集合所记录的那种 kernel 编写之痛——而工作负载这股力量不会自我修正：更好的推理模型每个请求产生更多 token，每个新的 agent 框架都在请求之间共享更多上下文。**[推测]：** 三年后，仍在主导议程的是工作负载这股力量，无论谁的 GPU 胜出。

## 1. Decode 变成了受内存限制，KV cache 是主战场

今年针对 KV 的防御分成四种无法安全组合的立场——两种有损、两种无损——所以叠加多种方案的团队，在计算叠加的内存节省之前，应先审计精度损失是否也在叠加。每个 token 都要重新读取不断增长的 KV cache，因此长 decode 受 IO 限制（[MAC-Attention](https://openreview.net/forum?id=b6HBRCejb7)、[SpecGen](https://openreview.net/forum?id=yeqrwcWjPu)）——推理长度的输出放大了这一点，而非造成了它。**缩小**（有损）——[Kitty](https://openreview.net/forum?id=r3mQiuYKIN) 通过按敏感度排序的 Key 通道实现 2-bit KV（约 8× 内存）；**跳过**（有损）——[FlexiCache](https://openreview.net/forum?id=GgX6dPJx9M) 卸载时间上稳定的 head 的冷页（GPU 内存 −70%）、[OPKV](https://openreview.net/forum?id=EB5bgzv4qA) 在分页 KV 上做可召回的稀疏、[BLASST](https://openreview.net/forum?id=6INSBXTQ4x) 通过阈值剔除整块注意力；**复用计算**（无损）——[MAC-Attention](https://openreview.net/forum?id=b6HBRCejb7) 对相似的 query 复用注意力（命中时每 token 成本恒定）；**视为持久状态**（无损——值得注意的转变，KV 成为被复制、可传输、容错的数据）——[GhostServe](https://openreview.net/forum?id=xKjYiUgeOK) 对其做纠删编码、[RaidServe](https://openreview.net/forum?id=5pl9fdbEkq) 循环放置 + 备份、[fabric-lib](https://openreview.net/forum?id=SjVa05wEiY)（Perplexity，生产环境）可移植的 RDMA KV 传输。

## 2. 工作负载变了：长推理输出与共享上下文

**[推测]：** 如今各应用各自的缓存补丁——针对 RAG、针对 agent——看起来是过渡阶段；预计 serving 引擎最终会暴露一个通用的、感知交换律的缓存 API，而不是不断累积一次性补丁，正如本节最后一篇论文所主张的那样。**长推理：** [SkipKV](https://openreview.net/forum?id=0EsV9SIm8p) 以句子而非 token 粒度驱逐 KV——token 级驱逐会让 CoT 模型为恢复被丢弃的内容而重新生成；[Locality-Aware Beam Scheduling](https://openreview.net/forum?id=dTo8jAXm9K) 针对测试时 beam search，其中消费级 GPU 的瓶颈是 KV 而非权重。**共享上下文**（复用优于重算）：[ContextPilot](https://openreview.net/forum?id=RnKvDy1jv2) 跨用户 / 跨轮次的上下文索引、[FlashAgents](https://openreview.net/forum?id=m14PPUfgEc) agent 间 token 流式传输 + radix 前缀缓存、[BatchLLM](https://openreview.net/forum?id=IuVHde07l6) 面向离线 batch 的全局前缀共享（LRU 会丢掉可复用的前缀）、[Stream2LLM](https://openreview.net/forum?id=FuRo7Ur5Ib)/[TeleRAG](https://openreview.net/forum?id=YsOyCpMUYD) 把 RAG 检索隐藏在计算之后。最锐利的：[Span Queries](https://openreview.net/forum?id=qcGGSXpFcM) 把聊天 / RAG / agentic 统一为一棵带交换律标注的调用树，并以通用方式优化缓存局部性（对 vLLM 仅 492 行改动）——这是上述推测的依据。

## 3. Prefill 和 decode 需要不同的机器——解耦走出炒作期而趋于成熟

只做 prefill 与 decode 解耦而不同时构建弹性重新调配的团队，很可能只获得该聚类所报告收益的一小部分——静态的实例比例近乎零结果，而不是亮点。PD 解耦如今已是默认基线；今年的主题是精炼 + 现实检验。[Beyond the Buzz](https://openreview.net/forum?id=NqC5tcBsa0)（在 Dynamo 上对数十万个设计点的研究）是这一警告的来源——它发现解耦只有在 prefill 密集的流量 + 大模型 + 动态速率匹配时才有收益，并非免费。[PLA-Serve](https://openreview.net/forum?id=dzjCkSEDyG) 按 prompt 长度在 prefill *内部*做解耦；[TriInfer](https://openreview.net/forum?id=nNovi8fvGN) 为多模态增加了第三个 encode 阶段（不是纯文本 LLM）。

## 4. MoE 打破了稠密模型的 serving 手册

这里发现的、取决于阶段的不均衡排除了任何单一、静态的 MoE 负载均衡策略：为 prefill 调优的放置方式会系统性地误服务 decode，所以"均衡专家"必须是按阶段调节的旋钮，而不是一次性的布局决定。稠密模型的优化在 MoE 上会适得其反。[Demystifying the MoE Serving Tax](https://openreview.net/forum?id=lELxqcgrsN) 是这一发现的来源——MoE 的 serving 表现比 FLOP 等价的稠密模型差 2–3×，且负载不均衡会损害 prefill 却有利于 decode。三个修复层面：[Layered Prefill](https://openreview.net/forum?id=yyDbI3HXco) 按层组重新调度（chunked prefill 会重新加载专家权重，流量 +39%）；[CRAFT](https://openreview.net/forum?id=zdRvzU9ZCe) 成本感知的专家复制（现有方案复制过度）；[FarSkip-Collective](https://openreview.net/forum?id=ruOpvLzsGV) 加入架构上的跳跃连接（自蒸馏到损失 <1%，≤109B）以重叠 all-to-all——这是唯一需要重训的论文，抬高了采用门槛。

## 5. 投机解码：从计算侧攻克同一个瓶颈

对该聚类中扩散 drafter 的结果，应当理解为有前景而非已证明：大多数只报告相对基线的峰值，且只有一篇论文是在真实的、批处理的生产引擎上做测量——这正是本报告"自报上限"这一保留意见最有分量的地方。通过猜测-验证来填充 decode 时闲置的计算。[PRISM](https://openreview.net/forum?id=cvU2HuuxEf) 跨步骤解耦 drafter 容量与成本；[SpecGen](https://openreview.net/forum?id=yeqrwcWjPu) 通过稀疏注意力做自我投机（无需独立 drafter）。扩散作为非 AR drafter 登场：[SpecDiff-2](https://openreview.net/forum?id=o42VU86ZsV) 把扩散 drafter 校准到 AR 验证器、[TiDAR](https://openreview.net/forum?id=onfxEjoE4L) 在一次前向中融合二者、[CDLM](https://openreview.net/forum?id=eB8yjR6alL) 让扩散 LM 兼容缓存。现实检验：[Performance or Illusion?](https://openreview.net/forum?id=fzkqtezFEi) 表明在生产 batch size 下，实测 SD 加速远低于理论值。

## 6. 硬件变了；软件层在拼命追赶

**[推测]：** 如果 kernel 生成本身被自动化并持续做基准测试——这里已有一篇论文在尝试这个方向——竞争优势将从谁手写出最快的 kernel，转向谁掌握"生成-基准-部署"闭环，这比任何单一 DSL 都是更持久的护城河。最大的聚类（16/57），是与 KV 一样大的第二个故事。**重新平衡的片上瓶颈：** [FlashAttention-4](https://openreview.net/forum?id=mN5RtvuYl3) 为 Blackwell 的非对称 scaling 重建流水线（异步 MMA、软件模拟 exp）；[TokenWeave](https://openreview.net/forum?id=rh2Ylffkq6) 通过 NVSHARP 在 2–8 个 SM 中融合 AllReduce–RMSNorm；[SuperInfer](https://openreview.net/forum?id=RuslSHdIHa) 针对 GH200 NVLink-C2C 做调度；[ScaleSearch](https://openreview.net/forum?id=innqECyZPK) 修复了 NVFP4 的默认 scale。**异构性：** [HipKittens](https://openreview.net/forum?id=xxSSrndQrI) 让 AMD 成为真正的目标（已随 AITER 发布）；[ParallelKittens](https://openreview.net/forum?id=Cv5e5uRXFb) 把多 GPU 重叠打包成 8 个原语（互连 < 计算）；[db-SP](https://openreview.net/forum?id=XgKteNxNe0) 对块稀疏序列并行做负载均衡（在 DiT 上，可推广）。**应对之道——提高抽象层级**，使没有人需要为每种（芯片 × 注意力变体 × 形状）手写 kernel：DSL [Wave](https://openreview.net/forum?id=gcXV1E8HRH)/[Flashlight](https://openreview.net/forum?id=lboOMA8XWr)、动态 megakernel 编译器 [Event Tensor](https://openreview.net/forum?id=PJqFhAbUHa)、调度解耦的重叠 [DynaFlow](https://openreview.net/forum?id=i0yqC9954S)，以及 [FlashInfer-Bench](https://openreview.net/forum?id=IyryZno8Hh)——针对 LLM 编写 kernel 的"生成→基准→热替换"闭环，也就是上述推测背后的依据。

## 7. 目标函数拓宽了：能耗、边缘、成本、可靠性

能耗作为*协同优化*的目标出现，而不是事后补充，这表明推理成本核算开始把功耗与延迟和吞吐量并列定价——仍只汇报 tokens/sec 的团队已经落后于下列论文。**能耗**（一条真正的横向线索）：[BEAM](https://openreview.net/forum?id=BfNBXM8CCT) 把 SLO 余量花在能耗上（−51%）、[CORE](https://openreview.net/forum?id=PSyHQ8kVUT) 协调手机 CPU/GPU/内存频率、[Layered Prefill](https://openreview.net/forum?id=yyDbI3HXco) 每 token −22%。**边缘 / 客户端：** [IntAttention](https://openreview.net/forum?id=CPCRITwAaP) 在 Arm 上的整数 softmax、[VRAM-Constrained xLM](https://openreview.net/forum?id=VKqQYg6JPb) 面向 NVIDIA 客户端 SDK 的 CPU-GPU 分片。**成本 / 运维 / 可靠性：** [BOute](https://openreview.net/forum?id=ZVQb92umqX) 贝叶斯路由 + 放置、[OptiKIT](https://openreview.net/forum?id=om4H7AI2hc) 面向非专家的优化、[MorphServe](https://openreview.net/forum?id=PDu13oOl4G) 把量化作为运行时旋钮、[HELIOS](https://openreview.net/forum?id=CV52m9NJFK) 把深度作为运行时旋钮、[FaaScale](https://openreview.net/forum?id=jgL8LuOVyT) serverless 冷扩容、[AIRS](https://openreview.net/forum?id=g1RWik4Gy1) Google 的评级流水线、[Breaking the Ice](https://openreview.net/forum?id=eoEobeKTNZ) vLLM 冷启动剖析。两个个例：[Attribution-based Sparse Activation](https://openreview.net/forum?id=gJFigZeb5D)（跳过低归因的 FFN 神经元）和 [Shannonic](https://openreview.net/forum?id=NhMxI0GbB8)（用于传输的无损张量压缩）。

值得注意的是，**独立的权重量化已收缩为小众**——只有 [MixLLM](https://openreview.net/forum?id=VBbMRQ4VOc)（按输出特征重要性做混合精度）、Kitty（KV）和 ScaleSearch（BFP scale）作为主论点出现；除此之外，量化只是运行时旋钮（MorphServe）。不过应将此理解为会议分流效应——纯量化算法投向 NeurIPS/ICML，而不是系统类会议——而非整个领域的衰落。

## 8. 成熟度：实用性 vs 研究性

- **大规模部署（经验报告）：** [Meta 部署配置](https://openreview.net/forum?id=gEbKQeIdxB)（Llama，约 10 亿 MAU）、[LinkedIn SLM](https://openreview.net/forum?id=re82zZczHj)（百万级 QPS）、fabric-lib（Perplexity）、HipKittens（AMD AITER）、AIRS（Google）、OptiKIT——可信，但与具体工作负载相关。
- **工业级、真实工具：** FlashAttention-4、TokenWeave、BatchLLM、Beyond the Buzz / FlashInfer-Bench（基于 Dynamo/SGLang/vLLM）。
- **研究原型（多数）：** 大多数 KV / 投机解码 / MoE 算法论文——开源代码，经基准验证；"最高 X"最不适合外推（[Performance or Illusion?](https://openreview.net/forum?id=fzkqtezFEi)）。

想法在 KV + 投机解码中最密集；经过生产验证的工作集中在调度、kernel、通信。

## 论文分布

| 子领域 | 篇数 | 子领域 | 篇数 |
|---|---|---|---|
| compiler_kernel_fusion | 11 | multi_gpu_heterogeneous | 5 |
| scheduling_batching | 8 | moe_inference | 4 |
| long_context_pd_disaggregation | 7 | quantization | 2 |
| kv_cache | 7 | other（8 个单篇） | 8 |
| speculative_decoding | 5 | | |

*机械的分类器标签；上述分析是按研究关切而非标签组织的。筛选：由 LLM 分类器（`pipeline/venue_filter.py`）从约 135 篇录用论文中自动筛出 57 篇，严格排除非推理部署类工作。两点偏差——少数保留的论文并非纯文本 LLM（db-SP、TriInfer、diffusion-LM），并且 MLSys 预先选择了系统类工作，所以请将其理解为"MLSys 录用了什么"，而不是"整个领域做了什么"。*
