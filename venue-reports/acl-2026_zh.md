# ACL 2026 — LLM 推理效率趋势（中文翻译）

> English version: [acl-2026.md](acl-2026.md)。本文是英文版的直接翻译，结构、数字与链接一一对应；论文标题、方法名、benchmark 名保留英文。

分析了 344 篇相关论文，来自 4,613 篇研究类 accepted（主会 2,296 + Findings 2,163 + Industry 154；投稿约 12,148 篇，接收率 18.9%/17.8%）。口径是**算法层面的推理效率**——ACL 不是系统会议，它在效率上的贡献是上游算法，而不是 serving 栈（放宽口径，见"方法"）。*下文每个加速/削减数字都是作者自报的最好结果（"up to X"），通常是有利配置；ACL 会预先筛选 NLP 算法类工作，所以这是"该会议收了什么"，而不是"领域做了什么"——见"方法"。分析：Claude Opus 4.8（1M context），直接通读全部 344 篇摘要（未分给 sub-agent）。*

## 核心判断

ACL 2026 的效率工作围绕一个系统会议几乎看不到的瓶颈展开：**推理模型自己的 chain-of-thought。** 近三分之一的相关论文（103/344）在对付"overthinking"——大推理模型（DeepSeek-R1、Qwen3、o1 风格）输出了比答案所需更多的 token。这重新定义了 MLSys 2026 提出的推理成本问题。在那里，主导对象是 KV cache——需要压缩、驱逐或搬迁的数据。在这里，主导成本是*模型选择输出多少 token*，这个量由生成策略决定，而不是由 serving 栈决定。杠杆从运行时移到了模型的解码行为里。

两股力量塑造了整个集合。第一，推理模型让**输出长度**成为首要推理成本，每个相邻的簇都部分地从长*输入*转向长*输出*：36 篇 KV cache 论文中有 13 篇、31 篇投机解码论文中有 8 篇、28 篇长上下文论文中有 9 篇，明确围绕推理链或解码期增长来表述贡献。第二——这是 ACL 相对系统会议最独特的一步——相当一部分论文（39 篇：23 篇 diffusion/非自回归 + 16 篇线性/混合注意力）不是在优化自回归，而是试图*取代*它。MLSys/ASPLOS 把 AR transformer 当作固定前提、围绕它做协同设计，ACL 则仍在争夺生成范式本身。系统会议那套"冻结模型、training-free、即插即用"的约束在这里也成立——但它与这个更激进的架构赌注并存。

## 1. Overthinking 是瓶颈，而且各种解法叠起来并不免费

高效推理簇是最大的单一关注点，占相关论文的 29.9%。它的方法分三族，实践者不应盲目叠加——每一族在不同环节用准确率换 token，组合起来准确率风险会叠加，而显存/延迟收益只是相加。**训练侧**用 RL 做长度塑形，是最大的子族（103 篇中 42 篇提到 GRPO/RLVR/reward）：LC-R1（[2026.acl-long.146](https://aclanthology.org/2026.acl-long.146/)）用压缩奖励把序列长度砍掉约 50%，准确率损失约 2%；DOT（[2026.acl-long.1047](https://aclanthology.org/2026.acl-long.1047/)）报告在 AIME-24 上 token 减少 78%；LEASH、Step-GRPO、AttnPO、MUTO（1.5B 上 87%）、PACE 和 Shorten-After-You're-Right 都设计了只在正确 rollout 上生效的长度惩罚。**推理侧**的 early-exit 是 training-free 的，且与前者正交：ThinkBrake（[2026.findings-acl.1095](https://aclanthology.org/2026.findings-acl.1095/)）在 `</think>` 的 log-prob 差距收窄时停止；NEAT、DTSR、SyncThink、RCPD、TRACE 和 REFRAIN 都从内部信号检测推理完成点。**采样侧**剪掉并行/self-consistency 的推理链：DeepPrune（[2026.findings-acl.656](https://aclanthology.org/2026.findings-acl.656/)）发现 80% 以上的并行推理链得到相同答案，剪掉 65–88%；VecCISC、ReASC、STEP 和 Confidence-Weighted Token Set Cover 削减采样预算。最有价值的是现实检验类论文："When More Thinking Hurts"（[2026.findings-acl.1199](https://aclanthology.org/2026.findings-acl.1199/)）显示推理 token 的边际收益会变*负*；ThinkBrake 的 oracle 停止实验在砍掉 72% 思考 token 的同时还提升 8% 准确率——也就是说，这个簇报告的"效率提升"很大部分只是*不再 overthinking*，而不是推理变聪明了。采用这些方法的团队应把 oracle 停止的差距当作真实上限，并预期在第一种方法上再叠第二种时收益递减。

## 2. KV cache 从 prompt 转向了推理链

KV cache 簇（36 篇）仍是第二大关注对象，但压力点已从长*输入*转到长*解码*——所以一个在 prompt 为主的 benchmark 上调好的压缩器，可能在推理负载上悄悄失效，这个簇自己的审计论文也这么说。LazyEviction（[2026.acl-long.1683](https://aclanthology.org/2026.acl-long.1683/)）发现"token 重要性复现"——在长推导中，有些 token 在很多步之后重新获得高注意力，而面向 prompt 的驱逐策略会过早丢弃它们；ZoomR、MixKVQ、DELTA 和 Zipage（[2026.findings-acl.381](https://aclanthology.org/2026.findings-acl.381/)，开篇即写"推理正在成为生成范式"）都明确针对推理模型解码期的 cache。最突出的警示是"The Pitfalls of KV Cache Compression"（[2026.acl-long.1926](https://aclanthology.org/2026.acl-long.1926/)）：在多指令 prompt 下，激进压缩会导致某些指令被*完全忽略*，并演示了系统提示泄露这一具体失效——这提醒我们，簇里其他论文的"几乎无损"数字只对特定 benchmark 成立。技术覆盖驱逐（ContrastKV、ReAL、HeteroCache、StructKV）、低比特 KV 量化（VecInfer 在 2-bit 上约等于 FP；SpectrumQuant 处理 RoPE 振荡；"Quantize What Counts" 为 key 4-bit / value 2-bit 提供理论依据），以及量化+驱逐混合（HqeKV）。还有一条不小的多模态支线（HybridKV、RetentiveKV、MM-ShiftKV、HERMES）针对视觉 token 带来的 KV 爆炸——已标注为非核心的文本 LLM 工作。

## 3. 投机解码已成熟；前沿是鲁棒性，而非峰值加速

这个簇（31 篇）是本会议最接近生产可用的效率技术，因为它天生无损——但要仔细读数字：报告"比自回归快 up to N×"的论文，远弱于击败 EAGLE-3 或在批量 serving 下测量的论文，而只有一部分做了后者。HCSpec（[2026.acl-long.353](https://aclanthology.org/2026.acl-long.353/)）和 HeteroSpec（[2026.acl-long.589](https://aclanthology.org/2026.acl-long.589/)）明确击败 EAGLE-3（端到端高 15–30%；4.24×）；Speculative Verification（[2026.findings-acl.1809](https://aclanthology.org/2026.findings-acl.1809/)）是少数在*大 batch* 下做压力测试的，而大 batch 下被拒绝 token 的开销通常会抹掉投机解码的收益。真正的进展在于移除投机解码的部署约束：TokenTiming（[2026.acl-long.1983](https://aclanthology.org/2026.acl-long.1983/)）用动态时间规整去掉了共享词表的要求（任意现成的 draft/target 组合都能用）；SSSD 和 UniSpec 是 training-free 的，并对领域/语言漂移鲁棒；LongSpec 和 SpecExtend 修复了投机解码在长上下文下悄悄退化的问题。两个结构性赌注：步级*推理*投机（ConfSpec、SCoT、From-Tokens-to-Steps）把 draft-and-verify 用在 CoT 步骤而非 token 上；diffusion drafter（DiffuSpec，[2026.findings-acl.1048](https://aclanthology.org/2026.findings-acl.1048/)）用 DLM 一次提出多 token 候选——把这个簇与 §4 连了起来。

## 4. 放弃自回归——ACL 独特的赌注，尚未追平

这 39 篇重新思考生成原语的论文（23 篇 diffusion/非自回归 + 16 篇线性/混合注意力）是 ACL 与系统会议的分水岭，后者把 AR transformer 当作既定前提来优化——但这个簇里诚实的论文表明，这个范式是希望而非已追平，所以应把加速看作以一个尚未弥合的质量差距为条件。这里的大多数 diffusion LM 工作并非新架构，而是**解码校准**，让并行解码真正并行：dLLM 在置信度允许提交之前好几步就已预测出正确 token，于是 CreditDecoding（[2026.acl-long.509](https://aclanthology.org/2026.acl-long.509/)，通过累积的"trace credit"达到 5.48×）、DecoCal、Ada-DLM、AHD 和 SchED 都利用置信度轨迹来更早地 unmask。现实检验是明确的："Parallelism and Generation Order in MDLMs"（[2026.findings-acl.357](https://aclanthology.org/2026.findings-acl.357/)）评估了 8 个最大到 100B 的 MDLM，发现它们仍落后于同等规模的 AR 模型，因为并行建模削弱了 token 间依赖。在注意力一侧，赌的是次二次方复杂度：Lizard（[2026.acl-long.1613](https://aclanthology.org/2026.acl-long.1613/)）把预训练 transformer 线性化，几乎无损恢复；NHA 和 FlowHN 是原生的线性/全注意力混合；一条不小的块稀疏注意力支线（RRAttention、S2O、TriangleMix 的 prefill 注意力 15.3×、面向 MLA 的 RoBSA）保留 AR，但攻击二次项。SDAR（[2026.findings-acl.1110](https://aclanthology.org/2026.findings-acl.1110/)）是务实的折中：分块的 AR-diffusion 混合，兼容 AR 的 serving，块内并行。

## 5. 这里的量化是算法层面的，并在追逐新的数值格式

量化（23 篇）数量不少，但这是一个值得点名的 *venue artifact*：在 MLSys/ASPLOS，量化是和 kernel 与芯片协同设计出现的，而 ACL 的量化是纯算法——所以部署团队应把这个簇当作为系统管线供给的上游研究，而不是即插即用的 serving 收益。[venue artifact] 重心已转向硬件原生的低比特*格式*：ARCQuant（[2026.acl-long.388](https://aclanthology.org/2026.acl-long.388/)）针对 NVFP4，Bit-by-Bit 做 MXFP microscaling，突出的 benchmark 论文"PTQ under Microscaling FP"（[2026.acl-long.1854](https://aclanthology.org/2026.acl-long.1854/)）系统地发现 MXFP8 近乎无损而 MXFP4 仍然困难——这是在回应 Blackwell/昇腾一类的格式。这个领域明显在从"能不能做"走向"什么会坏"：两篇论文剖析 2-bit *为何*崩溃（"Signal Degradation vs Computation Collapse"，[2026.findings-acl.1162](https://aclanthology.org/2026.findings-acl.1162/)，表明 training-free 修复对前者有效、对后者无效），一篇推导出按任务分层的 scaling law，显示推理对精度关键、而记忆对校准敏感（[2026.findings-acl.1165](https://aclanthology.org/2026.findings-acl.1165/)），一篇显示量化会损害公平性/安全性，在非英语上尤甚（[2026.findings-acl.993](https://aclanthology.org/2026.findings-acl.993/)）。极低比特仍在（Sherry 1.25-bit 三值、BTC-LLM sub-1-bit、BWLA 1-bit 权重），但现在以端侧部署为叙事框架。

## 6. 结构瘦身正在区分阶段并原生面向 MoE

剪枝（19）、MoE 效率（11）和蒸馏（9）——经典的模型瘦身工具箱，共 39 篇——单看都是增量工作，但读者应追踪的一个持久转变是：剪枝决策现在以 **prefill 与 decode 的不对称**为条件，而这正是这些算法方法与 serving 层交汇的地方。POP（[2026.findings-acl.291](https://aclanthology.org/2026.findings-acl.291/)）只在 prefill 阶段剪掉深层（对上下文编码冗余，对 decode 关键）；PDTrim（[2026.acl-long.1842](https://aclanthology.org/2026.acl-long.1842/)）为 PD 分离的 serving 按阶段剪枝。MoE 工作已超越整专家删除，转向激活预算控制（Alloc-MoE、ASET、通过跳过专家获得 10–78% 吞吐提升的 Faster-MoE）和面向端侧的专家管理（LightMoE、COMPEL）。蒸馏现在几乎完全被改用于**推理链压缩**（P-ALIGN 前缀对齐、DRP、Concise-Math DAD、SmartAD agent 蒸馏），而不是通用模型压缩——这是 §1 的又一个下游效应。一条横跨的工业支线主张硬件应支持超越今天 2:4 权重稀疏的灵活 N:M *激活*稀疏（8:16、16:32）（[2026.acl-industry.17](https://aclanthology.org/2026.acl-industry.17/)、[2026.acl-industry.66](https://aclanthology.org/2026.acl-industry.66/)）。

## 7. 成本成为一等目标：路由、级联与每次查询价格的前沿

分散在解码和"其他"桶里（约 20 篇）的是一条本质上关于经济性而非延迟的线索：把每个查询——或每轮对话、每个推理步——路由给足够胜任的最便宜模型，优化的是每次查询成本与质量的 Pareto 前沿，而非原始速度。这是 ACL 的效率工作与部署预算交汇之处，由 agent/多轮负载驱动。FLARE（[2026.acl-long.1018](https://aclanthology.org/2026.acl-long.1018/)）做长度感知的异构路由（延迟 −68%，成本 −75%）；X-Router 把检索需求与推理需求解耦；GlimpRouter（[2026.findings-acl.885](https://aclanthology.org/2026.findings-acl.885/)）按推理步*第一个 token* 的熵来路由；Tandem 和 TrigReason 在小推理模型与大推理模型之间分工；EvoRoute 和 MTRouter 在 agent 轨迹的各轮之间路由（成本 −58–80%）。QUARTZ（[2026.findings-acl.1888](https://aclanthology.org/2026.findings-acl.1888/)）和 H-MAS 是少有的真正 serving 层论文（感知 TTFT-SLO 的路由、SGLang/vLLM 上的多租户调度），提醒我们大多数"系统"工作仍投往 MLSys，而不是这里。注意：解码桶还吸收了一个忠实性/对比解码子集（CoDA、DCO、RCA、CFB、C³D），其效率角度只是附带的——标注为边缘相关，不计为 serving 优化。

## 成熟度：实用 vs 研究

- **已部署 / 工业级（有具名系统、真实工具链）：** Industry track（13 篇相关）——MobileLLM-Flash（端侧 350M–1.4B，兼容 Executorch）、Galaxy S24/S25 上 INT4 + 自投机解码的多 LoRA（显存/延迟 4–6×）、MoHGE 和 FlowHN 生产级 MoE/混合架构、QUARTZ/H-MAS serving 层路由，以及 N:M 激活稀疏的硬件论证。投机解码（§3）天生无损，因此可直接用于生产。
- **工业级算法，即插即用但只在 GPU 上测过：** 大部分 KV 压缩（§2）、量化（§5）和区分阶段的剪枝（§6）——training-free 或只需轻量校准，可插入固定的预训练模型，但数字是在研究 benchmark 上自报的，而审计类论文（Pitfalls-of-KV、2-bit 崩溃）揭示了失效模式。
- **研究原型 / 有希望但未证实：** 高效推理簇（§1）——几十个 RL 长度塑形变体，用的是同一批 DeepSeek-R1-Distill/Qwen3 backbone 和数学 benchmark，而 oracle 停止论文暗示其中大部分收益是上限造成的假象；以及范式赌注（§4）——diffusion LM 和线性化，诚实的评估仍显示与 AR 有质量差距。

## 论文分布

| 子方向 | 篇数 | | 子方向 | 篇数 |
|---|---|---|---|---|
| efficient_reasoning | 103 | | non_autoregressive | 23 |
| kv_cache | 36 | | quantization | 23 |
| efficient_decoding | 34 | | pruning_sparsity | 19 |
| speculative_decoding | 31 | | efficient_attention | 16 |
| long_context_efficiency | 28 | | moe / distillation / small-edge / peft-serving / other | 11 / 9 / 4 / 4 / 3 |

*这些是分类器给出的机械标签（上面的分析按研究问题组织）。筛选：对 4,613 篇研究/Industry accepted 做关键词预筛 → 1,457 篇候选 → 用放宽的算法层推理效率标准（`prompts/inference_relevance_acl.md`）做 LLM 相关性分类 → 344 篇相关。两个偏差：(a) 约 24 篇保留论文（7%）是多模态/视觉-语言而非纯文本 LLM，已在文中标注；(b) ACL 预先筛选 NLP 算法，所以这里的量化/剪枝处在系统会议的上游（在系统会议它们与 kernel 协同设计）——这是"ACL 收了什么"，而不是"推理部署领域做了什么"。全部 344 篇摘要都直接读过；每篇论文的结论基于摘要而非全文；论文是代表性链接，而非穷举。*

## 方法

ACL 2026 运行在 ACL Rolling Review 上，是一个**commitments venue**（`commitments_venue=True`，`public_submissions=False`），因此 OpenReview 不公开 accepted 论文集——venue-trend 的 OpenReview 路径返回 0。accepted 论文取自 **ACL Anthology XML**（`2026.acl.xml`、`2026.findings.xml`），其中每篇论文都带完整摘要和 URL。语料 = long + short + Findings + Industry（4,613 篇，去掉 demo/SRW/tutorial）。这是 mega-venue 漏斗路径（参见 `venue-reports/icml-2026.md`）在非 OpenReview 数据源上的改编。口径从面向部署的 MLSys 标准放宽到算法层推理效率，因为 ACL 是 NLP 会议——默认标准会把它大部分效率工作挡在门外。

---

## 附录 —— 本 repo 关注方向论文清单（量化 · KV cache · 剪枝/低秩 · MoE 压缩 · 蒸馏）

ACL 2026 中落在本 radar 关注桶里的全部相关论文，按子主题分组；子主题是在分类器簇基础上手动划分的。对 Anthology 全部 4,813 条做了标题级召回检查，发现关键词预筛漏掉了一篇主会关注方向论文（JW-SVD），已补在下方；只出现在 demo/SRW track 的论文按语料设计排除。★ = 已在 [`interpretations/`](../interpretations/) 解读；◆ = 每日 radar 已收录过（`digests/`，按标题匹配）；*(VLM)* = 非文本 LLM。

### 量化（23 篇）

**硬件浮点格式（NVFP4 / MXFP / HiFloat）** (3)

- [ARCQuant: Boosting NVFP4 Quantization with Augmented Residual Channels for LLMs](https://aclanthology.org/2026.acl-long.388/) ★ ◆ — [解读](../interpretations/ARCQuant-2601.07475/)
- [Benchmarking Post-Training Quantization of Large Language Models under Microscaling Floating Point Formats](https://aclanthology.org/2026.acl-long.1854/) ◆
- [Unleashing Low-Bit Inference on Ascend NPUs: A Comprehensive Evaluation of HiFloat Formats](https://aclanthology.org/2026.acl-industry.57/) ◆

**PTQ 求解器、混合精度、校准** (10)

- [SCVQ: Sparse-Compensated Vector Quantization for Large Language Models](https://aclanthology.org/2026.acl-long.403/)
- [Theory-optimal Quantization Based on Flatness](https://aclanthology.org/2026.acl-long.1767/) ◆
- [Fast and Accurate Fisher-Guided Quantization via Efficient Kronecker Factorization](https://aclanthology.org/2026.acl-long.1805/)
- [ACBQ: Adaptive Cross-Block Quantization of Large Language Models](https://aclanthology.org/2026.acl-long.1971/)
- [Layer-Wise High-Impact Parameter Ratio Optimization in Post-Training Quantization for Large Language Models](https://aclanthology.org/2026.acl-long.2092/) ◆
- [CoopQ: Cooperative Game Inspired Layerwise Mixed Precision Quantization for LLMs](https://aclanthology.org/2026.findings-acl.373/)
- [Exploring Layer-wise Information Effectiveness for Post-Training Quantization in Small Language Models](https://aclanthology.org/2026.findings-acl.771/)
- [FAQ: Mitigating Quantization Error via Regenerating Calibration Data with Family-Aware Quantization](https://aclanthology.org/2026.findings-acl.1079/) ◆
- [Profiling-Free Mixed-Precision Quantization for MoE LLMs via Fuzzy Rule Interpolation](https://aclanthology.org/2026.acl-long.982/)
- [Break Through the Compression Bottleneck: From Theory to Practice](https://aclanthology.org/2026.findings-acl.1557/)

**极低比特与 QAT（≤2-bit、三值、二值）** (6)

- [Sherry: Hardware-Efficient 1.25-Bit Ternary Quantization via Fine-grained Sparsification](https://aclanthology.org/2026.acl-long.513/) ◆
- [BWLA: Breaking the Barrier of W1AX Post-Training Quantization for LLMs](https://aclanthology.org/2026.acl-long.880/) ◆
- [BTC-LLM: Efficient Sub-1-Bit LLM Quantization via Learnable Transformation and Binary Codebook](https://aclanthology.org/2026.acl-long.1066/)
- [LBLLM: Lightweight Binarization of Large Language Models via Three-Stage Distillation](https://aclanthology.org/2026.acl-long.1640/) ◆
- [pQuant: Towards Effective Low-Bit Language Models via Decoupled Linear Quantization-Aware Training](https://aclanthology.org/2026.findings-acl.1566/) ◆
- [Bit-by-Bit: Progressive QAT Strategy with Outlier Channel Splitting for Stable Low-Bit LLMs](https://aclanthology.org/2026.acl-long.1020/) ◆

**失效分析、scaling law、公平/安全、易量化架构** (4)

- [From Signal Degradation to Computation Collapse: Uncovering the Two Failure Modes of LLM Quantization](https://aclanthology.org/2026.findings-acl.1162/) ◆
- [Task-Stratified Knowledge Scaling Laws for Post-Training Quantized Large Language Models](https://aclanthology.org/2026.findings-acl.1165/)
- [Preserving Fairness and Safety in Quantized LLMs Through Critical Weight Protection](https://aclanthology.org/2026.findings-acl.993/) ◆
- [Softpick: No Attention Sink, No Massive Activations with Rectified Softmax](https://aclanthology.org/2026.findings-acl.905/)


### KV cache（36 篇）

**驱逐 / 选择 / 稀疏检索** (15)

- [ContrastKV: Robust KV Cache Eviction via Contrastive Signal Fusion for Multi-Query Generalization](https://aclanthology.org/2026.acl-long.417/)
- [Question Tells You Where the Answer Is: Intention-aware Long-Context KV Cache Compression](https://aclanthology.org/2026.acl-long.1250/)
- [REAL: REtrieval-reAsoning and Logic-constructed Attention Behaviors for Long-Context KV Cache Compression](https://aclanthology.org/2026.acl-long.1811/)
- [LazyEviction: Lagged KV Eviction with Attention Pattern Observation for Efficient Long Reasoning](https://aclanthology.org/2026.acl-long.1683/)
- [HeteroCache: A Dynamic Retrieval Approach to Heterogeneous KV Cache Compression for Long-Context LLM Inference](https://aclanthology.org/2026.acl-long.1999/) ◆
- [StructKV: Preserving the Structural Skeleton for Scalable Long-Context Inference](https://aclanthology.org/2026.findings-acl.621/) ◆
- [ReFreeKV: Towards Threshold-Free KV Cache Compression](https://aclanthology.org/2026.findings-acl.1541/) ◆
- [FastKV: Decoupling of Context Reduction and KV Cache Compression for Prefill-Decoding Acceleration](https://aclanthology.org/2026.findings-acl.1610/)
- [Adaptive Layer Selection for Layer-Wise Token Pruning in LLM Inference](https://aclanthology.org/2026.findings-acl.48/) ◆
- [EQUIP: EQUivariant preserving In-Place updates for Efficient Token Pruning](https://aclanthology.org/2026.acl-long.1210/)
- [BOSCH: Black-Box Binary Optimization for Short-Context Attention-Head Selection in LLMs](https://aclanthology.org/2026.acl-long.1877/)
- [Octopus: Gated Selective Attention for Memory-Bounded Long-Context Inference in Large Language Models](https://aclanthology.org/2026.acl-long.1631/)
- [Rectified Sparse Attention for Efficient Long-Sequence Generation](https://aclanthology.org/2026.findings-acl.348/)
- [LycheeCluster: Efficient Long-Context Inference with Structure-Aware Chunking and Hierarchical KV Indexing](https://aclanthology.org/2026.findings-acl.376/) ◆
- [ZoomR: Memory Efficient Reasoning through Multi-Granularity Key Value Retrieval](https://aclanthology.org/2026.acl-long.76/) ◆

**KV 量化 / 低秩 / 分页压缩** (7)

- [MixKVQ: Query-Aware Mixed-Precision KV Cache Quantization for Long-Context Reasoning](https://aclanthology.org/2026.acl-long.326/) ◆
- [VecInfer: Efficient LLM Inference with Low-Bit KV Cache via Outlier-Suppressed Vector Quantization](https://aclanthology.org/2026.acl-long.1454/)
- [Resonating with RoPE: Spectral Quantization for High-Fidelity Key Cache Compression](https://aclanthology.org/2026.acl-long.1732/)
- [Quantize What Counts: More for Keys, Less for Values](https://aclanthology.org/2026.findings-acl.1314/)
- [HqeKV: Towards Hybrid Quantization and Eviction for KV Cache in Long-Context LLM Inference](https://aclanthology.org/2026.findings-acl.201/)
- [OjaKV: Context-Aware Online Low-Rank KV Cache Compression](https://aclanthology.org/2026.findings-acl.494/)
- [Zipage: Maintain High Request Concurrency for LLM Reasoning through Compressed PagedAttention](https://aclanthology.org/2026.findings-acl.381/)

**跨请求 / agent 复用** (5)

- [When KV Cache Reuse Fails in Multi-Agent Systems: Cross-Candidate Interaction is Crucial for LLM Judges](https://aclanthology.org/2026.acl-long.327/)
- [SpecCache: Speculative KV Cache Reuse for Efficient RAG Serving](https://aclanthology.org/2026.acl-long.859/)
- [AdapShot: Adaptive Many-Shot In-Context Learning with Semantic-Aware KV Cache Reuse](https://aclanthology.org/2026.acl-long.1990/)
- [FlashMem: Distilling Intrinsic Latent Memory via Computation Reuse](https://aclanthology.org/2026.findings-acl.230/)
- [CondenseFlow: Scalable Latent Space Collaboration via Semantic Compression for Multi-Agent Systems](https://aclanthology.org/2026.findings-acl.669/)

**审计类** (2)

- [The Pitfalls of KV Cache Compression](https://aclanthology.org/2026.acl-long.1926/)
- [Anchoring the Cache: Mitigating Contextual Hallucination in KV-Compressed Long-Context Summarization](https://aclanthology.org/2026.acl-long.1542/)

**架构层面** (1)

- [Latent-Condensed Transformer for Efficient Long Context Modeling](https://aclanthology.org/2026.acl-long.1176/)

**Diffusion LM 缓存** (1)

- [Mask Tokens as Prophet: Fine-Grained Cache Eviction for Efficient dLLM Inference](https://aclanthology.org/2026.findings-acl.170/)

**多模态 KV** (5)

- [HERMES: KV Cache as Hierarchical Memory for Efficient Streaming Video Understanding](https://aclanthology.org/2026.acl-long.381/) *(VLM)*
- [HybridKV: Hybrid KV Cache Compression for Efficient Multimodal Large Language Model Inference](https://aclanthology.org/2026.acl-long.594/) *(VLM)*
- [RetentiveKV: State-Space Memory for Uncertainty-Aware Multimodal KV Cache Eviction](https://aclanthology.org/2026.findings-acl.934/) *(VLM)*
- [Reducing Peak Memory Usage for Modern Multimodal Large Language Model Pipelines](https://aclanthology.org/2026.findings-acl.1422/) *(VLM)*
- [MM-ShiftKV: Decode-Aware Prefill-Stage KV Selection for Multimodal Large Language Models](https://aclanthology.org/2026.findings-acl.1447/) *(VLM)*


### 剪枝、低秩与稀疏（19 篇，另召回补充 1 篇）

**结构化 / 层剪枝** (8)

- [Two-Stage Regularization-Based Structured Pruning for LLMs](https://aclanthology.org/2026.acl-long.136/)
- [OCP: Outlier-Centric Probing for Dynamic Structured Pruning of LLMs](https://aclanthology.org/2026.acl-long.276/)
- [GRASPrune: Global Gating for Budgeted Structured Pruning of Large Language Models](https://aclanthology.org/2026.acl-long.491/)
- [LaCo: Layer-wise Compensation for Pruned Large Language Models](https://aclanthology.org/2026.acl-long.1342/)
- [From Local to Global: Revisiting Structured Pruning Paradigms for Large Language Models](https://aclanthology.org/2026.acl-long.1653/)
- [EOP-LLM: Energy Oriented Pruning for Large Language Models](https://aclanthology.org/2026.findings-acl.367/)
- [Lightweight Haar Wavelet Subband Pruning for LLMs](https://aclanthology.org/2026.findings-acl.798/)
- [TELL-TALE: Task Efficient LLMs with Task Aware Layer Elimination](https://aclanthology.org/2026.findings-acl.1136/)

**区分 prefill/decode 阶段的剪枝** (2)

- [PDTrim: Targeted Pruning for Prefill-Decode Disaggregation in Inference](https://aclanthology.org/2026.acl-long.1842/)
- [POP: Prefill-Only Pruning for Efficient Large Model Inference](https://aclanthology.org/2026.findings-acl.291/) ◆

**低秩 / 参数共享 / 子空间** (4)

- [IMPACT: Importance-Aware Activation Space Reconstruction](https://aclanthology.org/2026.acl-long.183/)
- [SharVeT: Similarity-aware Parameter Sharing with Vector-based Tuning for Efficient LLM Compression](https://aclanthology.org/2026.acl-long.2213/)
- [Beyond Variance: Knowledge-Aware LLM Compression via Fisher-Aligned Subspace Diagnostics](https://aclanthology.org/2026.acl-long.2214/)
- [Beyond Uniform SVD: Dual-Level Optimization across Columns and Modules for LLM Compression](https://aclanthology.org/2026.findings-acl.912/)

**激活稀疏与 N:M 稀疏** (3)

- [Dual Activation-Weight Sparsity: A Training-Free Framework for Efficient Large Language Model Compression](https://aclanthology.org/2026.acl-long.378/)
- [Motivating Next-Gen Accelerators with Flexible N:M Activation Sparsity via Benchmarking Lightweight Post-Training Sparsification Approaches](https://aclanthology.org/2026.acl-industry.17/)
- [From 2:4 to 8:16 sparsity patterns in LLMs for Outliers and Weights with Variance Correction](https://aclanthology.org/2026.acl-industry.66/)

**MoE 神经元剪枝** (1)

- [TENP: Trapezoidal Expert Neuron Pruning For Mixture-of-Experts](https://aclanthology.org/2026.findings-acl.1049/)

**压缩下的公平性（边缘相关）** (1)

- [Fairness Evaluation and Inference Level Mitigation in LLMs](https://aclanthology.org/2026.findings-acl.1452/)

**召回补充 —— 关键词预筛漏掉** (1)

- [JW-SVD: Bridging the Cross-Modal Mismatch in Post-Training MLLM Compression](https://aclanthology.org/2026.acl-long.1977/) *(VLM)*


### MoE 效率与压缩（MoE 簇 11 篇中的 6 篇）

**专家激活预算 / 剪枝 / offload / 重构** (6)

- [Alloc-MoE: Budget-Aware Expert Activation Allocation for Efficient Mixture-of-Experts Inference](https://aclanthology.org/2026.acl-long.437/) ◆
- [Faster MoE LLM Inference for Extremely Large Models](https://aclanthology.org/2026.findings-acl.2140/)
- [LightMoE: Task-Aware Expert Availability Management for Memory-Efficient MoE-LLM Inference](https://aclanthology.org/2026.findings-acl.1062/)
- [COMPEL: Compensated Mixture-of-Experts Pruning with Expert-Layer distribution](https://aclanthology.org/2026.findings-acl.1521/)
- [Analytical FFN-to-MoE Restructuring via Activation Pattern Analysis](https://aclanthology.org/2026.acl-long.218/)
- [Mixture of Heterogeneous Grouped Experts for Language Modeling](https://aclanthology.org/2026.acl-industry.20/)


### 蒸馏（9 篇）

**大多是能力/推理链蒸馏，而非通用压缩** (9)

- [Multi-Granularity Semantic Revision for Large Language Model Distillation](https://aclanthology.org/2026.acl-long.212/)
- [Long-Chain Reasoning Distillation via Adaptive Prefix Alignment](https://aclanthology.org/2026.acl-long.822/)
- [MTA: Multi-Granular Trajectory Alignment for Large Language Model Distillation](https://aclanthology.org/2026.acl-long.1507/) ◆
- [SRA: Span Representation Alignment for Large Language Model Distillation](https://aclanthology.org/2026.acl-long.1522/)
- [Calibrated Progressive Distillation: Co-Designing Curriculum and Target Mixing for Knowledge Distillation of Large Language Models](https://aclanthology.org/2026.findings-acl.335/)
- [Failures are Treasures: Constructing a Pedagogical Bridge for Agentic Strategy Distillation](https://aclanthology.org/2026.findings-acl.938/)
- [SmartAD: Capacity-Aligned Agent Distillation for Small Language Models](https://aclanthology.org/2026.findings-acl.1349/)
- [Cognitive-Uncertainty Guided Knowledge Distillation for Accurate Classification of Student Misconceptions](https://aclanthology.org/2026.findings-acl.1498/)
- [Stable On-Policy Distillation through Adaptive Target Reformulation](https://aclanthology.org/2026.findings-acl.2094/)


### 相关：delta 压缩、小模型 / 端侧

- [D-QRELO: Training- and Data-Free Delta Compression for Large Language Models via Quantization and Residual Low-Rank Approximation](https://aclanthology.org/2026.findings-acl.1081/) ◆
- [EfficientLLM: Unified Pruning-Aware Pretraining for Auto-Designed Compact Language Models](https://aclanthology.org/2026.acl-long.355/)
- [MobileLLM-Flash: Latency-Guided On-Device LLM Design for Industry Scale Deployment](https://aclanthology.org/2026.acl-industry.51/)
- [VocabTailor: Dynamic Vocabulary Selection for Downstream Tasks in Small Language Models](https://aclanthology.org/2026.findings-acl.1418/)
- [Unlocking the Edge deployment and ondevice acceleration of multi-LoRA enabled one-for-all foundational LLM](https://aclanthology.org/2026.findings-acl.2106/) ◆

