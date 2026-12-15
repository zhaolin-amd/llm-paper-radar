# NeurIPS 2026 — LLM 推理优化趋势报告（中文翻译）

> English version: [neurips-2026.md](neurips-2026.md)。本文是英文版的直接翻译，结构、数字与链接一一对应；论文标题、方法名、benchmark 名保留英文。

*NeurIPS 2026 主会共 7,895 篇 accepted（7,491 poster / 291 spotlight / 113 oral），其中 560 篇纳入分析。筛选流程是两轮关键词召回 + LLM 分类器，分类口径放宽到算法层面（详见[方法](#方法与分布)）。与 ICML / ICLR / NeurIPS-2025 报告一致，范围**放宽**到"能直接插进 vLLM"之外的算法层推理效率工作，所以约 22%（122 篇）是多模态或视觉生成，而非纯文本 LLM 推理。文中数字都是作者自报的最好结果，通常是有利配置下的 "up to X"。这是单个会议、自动筛选的集合，所谓"领域在做什么"其实是"NeurIPS 收了什么"。最后一节列出本 repo 关注方向（量化、KV cache、剪枝/低秩、MoE 压缩）的全部论文。分析：Claude Opus 5.5 直接通读第一轮全部 520 篇摘要及第二轮中与关注方向相关的摘要（未分给 sub-agent）。*

## 核心判断

**NeurIPS 2026 上，diffusion language model（dLLM）不再只是一种解码技巧，开始长出自己的推理优化栈；与此同时，经典的自回归栈把力气花在长"输出"（推理链、agent）带来的显存压力上，而不是长输入。** 560 篇里大部分可以用两股几乎不重叠的力量解释：

1. **解码范式之争。** 投机/并行解码簇的 100 篇里有 54 篇是 diffusion 或并行出 token 的 LM。更说明问题的是它周边出现的东西：dLLM 专用的 KV cache（[Polestar](https://openreview.net/forum?id=AsdJ0sPsgT)、[EntropyCache](https://openreview.net/forum?id=QX9lXOB8FY)、[Flash-dLLM](https://openreview.net/forum?id=UsksaoFwxx)），dLLM 稀疏注意力（[MAGE](https://openreview.net/forum?id=qf4h7O2aYi)、[Step-dLLM](https://openreview.net/forum?id=5sFFGPtDy2)），以及 dLLM 感知的 MoE 路由（[Dynamic Expert Sharing](https://openreview.net/forum?id=5jLBdUevsd)、[dMoE](https://openreview.net/forum?id=OMfRyEM1p5)）。一个范式需要自己的 KV、注意力和 MoE 论文时，说明它在搭 serving 栈，而不是在做零散实验。ICML 2026 报告把它称作"领先指标"，这里能看到后续落地。
2. **长输出给自回归栈带来的显存压力。** KV cache 仍是最大的单一对象（86 篇），但重心已经移动。摘要里点名的工作负载是推理链、agent 轨迹、多 agent 交接和 RL rollout。两个信号：KV cache 越来越被当作可以活过单个请求的产物（17 篇做跨请求、跨 agent 甚至跨模型复用）；压缩技术开始被审计它对推理*长度*和*安全性*的影响，而不只是准确率。

全场的约束不像系统会议那样统一。KV、token 压缩和采样器这几块仍以 training-free 为主（560 篇里有 123 篇明说 "training-free" 或 "plug-and-play"）。但量化、线性注意力、dLLM 转换、基于 RL 的高效推理都需要一次训练。所以**这份报告应读作"NeurIPS 在部署上游贡献了什么"，而不是一份明天就能打开的开关清单**（§9）。

原始数量不能和 NeurIPS 2025 报告（5,286 篇里 198 篇）直接比。今年的筛选更偏召回、做了两轮，所以 560 对 198 主要反映方法差异，而不是领域增长。*[venue artifact / method artifact]*

## 1. Diffusion LM 长出自己的推理栈（解码约 54 篇，另有 KV/注意力/MoE 外溢）

**dLLM 的加速几乎都是跟*没加速过*的 dLLM 比（通常是半自回归的 LLaDA/Dream baseline），而不是跟优化过的自回归引擎比。"10×–70×" 应理解为范式内部的进步；真正对比 AR serving 的论文屈指可数。** 这个簇有四条支线：

- **并行时该提交哪些 token。** 这是核心问题：逐位置的边缘分布忽略了位置间依赖。做法包括依赖预测器（[DEMASK](https://openreview.net/forum?id=aGLo39lNPa)，Dream-7B 上 1.7–2.2×；[DAWN](https://openreview.net/forum?id=NbRKV16cev)，1.8–8.06×）、mean-field 协调（[Mean-Field Parallel Decoding](https://openreview.net/forum?id=YewDrMrsZb)）、注意力折扣重排（[ADAS](https://openreview.net/forum?id=jRWyysR7NV)，低 NFE 下 +9–10 pp）、置信度分布规则（[Fast-dLLM++](https://openreview.net/forum?id=BTfatNCwhE) 吞吐 +37%；[PACE-dLLM](https://openreview.net/forum?id=sWWqM0EZOQ) 最高 8.52×；[STDec](https://openreview.net/forum?id=qBcBs3bMwp) MBPP 上 14.17×），以及基于闭包的提交（[SCCE](https://openreview.net/forum?id=YSIZqo8hoL)）。这个簇也有了第一批可证明的结果：[熵和解码可证明高效](https://openreview.net/forum?id=XuU9i7BWKK)；[有限自动机上的约束解码](https://openreview.net/forum?id=ssAyzXEqoT)是精确的（BFCL-Live 采样准确率从 22.3% 升到 69.0%）。
- **自我纠错，让早期提交不再致命。** 例如 [ProSeCo](https://openreview.net/forum?id=D3SBs8maVe)、[Renoise Consistency](https://openreview.net/forum?id=Z2nVkaW60X)、[Corrective DLMs](https://openreview.net/forum?id=Gteb9OmhzF)、[ReDiff](https://openreview.net/forum?id=eOkoZ4QWa0)、[DMax](https://openreview.net/forum?id=RSM3ZqRlL2)。DMax 在 embedding 空间做软解码，两张 H200 上 batch 1 达到 1,338 TPS。
- **dLLM 内部的无损投机变体。** [FreeDave](https://openreview.net/forum?id=ICXpR98ax5) 在算法上无损，每次前向最多 5.48× token。还有 [PSD](https://openreview.net/forum?id=kRdp6aSiHL)、[SimSD](https://openreview.net/forum?id=NYqEuoKbxZ)（7.46×），以及 [MRP](https://openreview.net/forum?id=GneHMvQsU0)：它报告了 **SGLang 内**的 1.42× 无损加速，是少有的引擎级数字。
- **从 AR checkpoint 转出 dLLM，或者把它做成少步。** 转换：[NBDIFF](https://openreview.net/forum?id=VLjkAcK9fS) 用 block-size 课程；[FLARE](https://openreview.net/forum?id=jqyH7mRtP7) 转换混合注意力 LLM，发现*迁移数据质量*比 loss 或 mask 设计更重要。少步/一步：[轨迹自蒸馏](https://openreview.net/forum?id=bJzsxLzKK7)、[Flow Map LMs](https://openreview.net/forum?id=VqiKJfJ98m)（一步胜过 8 步离散 diffusion）、[Coupling Models](https://openreview.net/forum?id=GrxkmHsKwU)。

桥接类论文保留冻结的 AR 模型，再加一个 diffusion 视角。[Orthrus](https://openreview.net/forum?id=fwaVRSuVPd) 报告最高 7.8× *无损*、额外 cache 为 O(1)；block-diffusion drafter 也被用来给 AR 验证喂草稿（[BASTION](https://openreview.net/forum?id=bggNOfjAjb)，6.61×；[D-PACE](https://openreview.net/forum?id=QrjZX92zUN)）。簇里最有用的是两篇"现实检验"：[Re-evaluating Confidence Remasking](https://openreview.net/forum?id=2QJmHBOmiB) 发现 WINO/Saber/COVER 只在长 block 下才胜过朴素 Fast-dLLM，结论是"瓶颈在 dLLM 本身，不在 remasking 规则"；[Why Deterministic PRM Guidance Underperforms](https://openreview.net/forum?id=xogwvIhOYH) 显示，在相同前向预算下，PRM 引导去噪比独立采样 + ORM 低 10–12 pp。边缘但值得一提的是这个范式向 VLM 推理（[Diffusion Thinking](https://openreview.net/forum?id=lBRcoVJDrO)，比 AR 长 CoT 快 38–42×）和 TTS（[DELTA-TTS](https://openreview.net/forum?id=c4cM3P84zM)）扩展。*标注：非文本 LLM serving。*

## 2. 自回归投机解码 —— 管线成熟，长输出上的接受率成了问题（约 46 篇）

**这个簇最能直接落地的结论是：生成一长，drafter 的接受率就会崩。给推理模型做 serving 的团队，应该为 *drafter 在线适配*留预算，而不只是换一个更好的离线 drafter。** [Test-Time Speculation](https://openreview.net/forum?id=elwxI8Nne1) 显示 DFlash、EAGLE-3、PARD 在几千个输出 token 内接受长度都会掉到约 1；利用 verifier 免费提供的信号做在线蒸馏，接受长度最多恢复 +72%（平均 +41%）。[Attention Drift](https://openreview.net/forum?id=P9bn0DEION) 把部分原因归于 drafter 隐状态范数随链长增长，改一处 normalization 即可修复（模板扰动下接受长度最多 2×）。[P-EAGLE](https://openreview.net/forum?id=PlnpZsdFsg) 在 vLLM 内把 EAGLE 草稿并行化：比 EAGLE-3 快 1.10–1.36×，长推理上拉大到 1.46×；在 8K–16K prompt 下接受长度最多是 DFlash 的 2.55×。

drafter 训练正转向窗口级目标（[VAT](https://openreview.net/forum?id=qMv8q5WApK)、[D-PACE](https://openreview.net/forum?id=QrjZX92zUN)、RL 训练的 [PPOW](https://openreview.net/forum?id=jv3dCrUrFw)、面向 MLLM 的 [CATS](https://openreview.net/forum?id=AAzuOWs11n)）。树构造与验证则成了理论密集的小领域：

- 按预算自适应的树：[TALON](https://openreview.net/forum?id=bvEN7uoqUE)（5.16×）、感知 serving 状态的 [AdaTree](https://openreview.net/forum?id=NnEEkVzU8t)、多 drafter 的 [TreeGraft](https://openreview.net/forum?id=dRhBDs50Cm)，以及 [SpecBlock](https://openreview.net/forum?id=l6JgXCnnMq)（在 MetaX C500 上比 EAGLE-3 高 14–16%）。
- 高温采样的正确性：[Gumbo](https://openreview.net/forum?id=jLWQiUQcDp)（T=1 时 +20.5%）、[RheoSampling](https://openreview.net/forum?id=PgNNLmDUZe)。
- 基于最优传输的验证：[UniVer](https://openreview.net/forum?id=1bA7Ig2sVb)、[delayed tree expansion](https://openreview.net/forum?id=1oCU9PKaoy)。
- 纯理论的分离结果：[Speculative Decoding Is Per-Token, Not Path](https://openreview.net/forum?id=jumLplfWH0)。

两个系统结论与通常的认知相反。[Why SD Works Better Than Predicted on Sparse MoE](https://openreview.net/forum?id=fC3FzfodMG) 测了 10 个 MoE（30B–1T），发现对细粒度 MoE，预测中的"加速比先升后降"曲线不成立，因为草稿 token 之间的路由重叠和 L2 复用降低了验证成本。[STeP](https://openreview.net/forum?id=5ujmDrit5K) 用 verifier 的子网络作 GPU 常驻草稿，其余部分放 CPU 协同执行（24B–123B，比 SpecExec/SubSpec 最多快 2.2×）。

投机解码也被引入 **RL rollout**（目标策略一直在变）：[EfficientRollout](https://openreview.net/forum?id=82Gs00xK62) 用量化的自草稿（rollout 延迟 −24%），[LADDERS](https://openreview.net/forum?id=xMa3rFEald) 复用已有回答作为草稿（−56%）。它还出现在 serving 调度器（[AlmostDone](https://openreview.net/forum?id=UVkupZzqjJ)）、长上下文草稿 kernel（[FastDraft](https://openreview.net/forum?id=Sg8rYQS4Lz)，比 SGLang 快 1.86×）和低比特 backbone（[BitMTP](https://openreview.net/forum?id=BBFcLluA5v)，BitNet/Bonsai 上 2.1–2.4×）里。

## 3. KV cache —— 从"压小它"到"让它活过单个请求"（86 篇）

**KV 簇已经分成两半：压小单个请求的 cache（eviction + 量化，32 篇），和让 cache 跨请求、跨 agent、跨模型复用（17 篇）。引擎集成发生在复用这一半；只做 eviction 的团队，处在更拥挤、更难做出差异的那一半。**

**复用（17 篇）。**
- **vLLM 层面。** [MiniPIC](https://openreview.net/forum?id=bLPv1lSYrI) 用不到 100 行 vLLM 核心改动实现位置无关缓存：KV 里存未旋转的 K，RoPE 在注意力内部再施加（prefill 吞吐 +49%）。[HybridCache](https://openreview.net/forum?id=ZlPah7doRw) 和 [HyPIC](https://openreview.net/forum?id=SZ24HRIAMK) 把前缀缓存和位置无关缓存扩展到线性注意力/SSM 混合模型，这类模型的循环状态会破坏 token 粒度的复用。
- **选择性重算的 RAG 复用。** [KVFocus](https://openreview.net/forum?id=tTROr3ucO0) 如实报告了代价：TTFT 快 2.22×，换来比全量重算低 18% 的质量。[AgentKVShift](https://openreview.net/forum?id=5uRXWGrFvm) 用每段记忆一个偏移量修正*所有*复用 token，只需刷新 10–30%。[KV Packet](https://openreview.net/forum?id=Cr4h2QelRG) 通过训练过的 soft-token adapter 做到完全不重算。
- **跨模型、跨 agent 复用。** [跨模型 KV 迁移](https://openreview.net/forum?id=ImLkPKhbKo)用闭式 ridge 映射从 Qwen3-14B 迁到 32B，六组里有四组保留 71–98% 性能。[Parallel-Synthesis](https://openreview.net/forum?id=Og5N7tTV6X) 让汇总 agent 直接读 worker agent 的 cache（TTFT 快 2.5–11×）。[PBKV](https://openreview.net/forum?id=cY4gQCRJvN) 预测接下来会调用哪些 agent 并预取。[KV-PRM](https://openreview.net/forum?id=gdMVW6Iny8) 直接用已有 cache 打过程奖励（打分 FLOPs 最多降 5,000×）。[SplitZip](https://openreview.net/forum?id=tksnxsc1Fc) 以 613 GB/s 无损压缩 prefill 到 decode 的 KV 传输（TTFT 1.30×）。

**压缩（32 篇）。** 打分方式从注意力权重启发式转向感知输出或可证明的准则：
- 每个 token 分配 0–16 bit：[ODM-KV](https://openreview.net/forum?id=IZ1HIOsJHX) 平均 2 bit 即可追平均匀 4-bit。
- 层级、感知输出的打分：[LaProx](https://openreview.net/forum?id=IomgdYliGM)，只留 5% cache 仍保持性能。
- 常数因子近似保证：[DropKV](https://openreview.net/forum?id=UVbaJoD3Qa)。
- Coreset 合并：[SpectralKV](https://openreview.net/forum?id=ttixAKQvFd)，用 5–10% 的 cache 保住全 cache 98.1% 的性能。
- 一篇 minimax 理论论文：[The risk of KV cache compression](https://openreview.net/forum?id=IxNf37GZip) 证明，压缩要一致地胜过随机采样，只能靠利用未来 query 的信息。
- 学出来的 eviction：[Neural Garbage Collection](https://openreview.net/forum?id=WibVOPxZMf) 仅用任务奖励端到端学会驱逐（AIME 上峰值 KV 压缩 2–3×）；[KV-CAT](https://openreview.net/forum?id=igMG5UgMAj) 训练模型使其*更易被压缩*。

KV 量化已经到了可上线的程度。[OSCAR](https://openreview.net/forum?id=ByTqCb7VnS) 提供 INT2 KV 及适配 SGLang/vLLM 的融合 kernel，保留 paged 布局和前缀缓存（显存约 8×，吞吐最多 7.8×，在 Qwen3-32B 和 GLM-4.7 上与 BF16 持平）。[TriAxialKV](https://openreview.net/forum?id=0PStm4OPPJ) 按时近性、模态、语义角色为 computer-use agent 分配 INT2/INT4，准确率追平 SGLang BF16，容量 4.5×。[SnapMLA](https://openreview.net/forum?id=vkrSWou03u) 把 FP8 带到 DeepSeek MLA 解码（1.91×）。

警告和方法一样重要：
- [Alignment Collapse Under KV Cache Quantization](https://openreview.net/forum?id=iyno3PkrLm)：Mistral-7B 在困惑度只涨 1.03× 的情况下丢掉 15.2% 的拒答；在生产 vLLM 的 FP8 KV 上同样复现；不存在通用的安全 bit 宽。
- [VaSE](https://openreview.net/forum?id=R0GnMD9bkE)：驱逐少量大幅值的 value，会让推理模型陷入重复循环。
- [Eviction-Aware Training](https://openreview.net/forum?id=4YJpkRqrAO)：量化噪声会污染 eviction 所依赖的注意力分数，W4 叠加 50% eviction 后五任务均分从 38.4 掉到 29.0。

KV 簇约 25% 不是文本：12 篇针对视觉生成的 cache（AR 视频 diffusion、VAR），9 篇针对 VLM/视频理解的 cache。*已在附录中标注。*

## 4. 推理成本 —— 压缩改变的是模型想*多久*，不只是想得多好（专门 57 篇，另有 KV、量化、解码中的推理支线）

**只用逐 token 准确率评估量化或 KV 压缩后的推理模型，会漏掉一种成本倒退：几篇论文各自发现，压缩会让推理链*变长*，吃掉本该获得的加速。**
- [Quantized Reasoning Models Think They Need to Think Longer](https://openreview.net/forum?id=YulzlhXlgy)：最多 52% 的失败案例里，量化模型在推理中途其实已经得到正确答案，后来又把自己说服了。对 "wait/but/alternatively" 加 logit 惩罚，CoT 缩短 12–23%。*本 repo 已有解读：* [OverthinkPenalty](../interpretations/OverthinkPenalty-2606.00206/)。
- [AdaKVQ](https://openreview.net/forum?id=MaITgepVoU)：低比特 KV 导致准确率下降，*同时*生成更长。
- [ReSET](https://openreview.net/forum?id=devQEPcZzG)：NVFP4 会在低熵的符号类 token 上增加错误采样。
- [LAQuant](https://openreview.net/forum?id=ucUpvTmeQM)：端到端 QAT 保住了困惑度却掉了 AIME，因为它削弱了 KV 保真度（W3 下 AIME25 比 ParoQuant 高 15 pp）。

专门的高效推理簇从三个方向对付 overthinking：
- **Training-free 停止规则。** [TERMINATOR](https://openreview.net/forum?id=wjNvh6ASVx)（缩短 14–55%，延迟快 2× 以上）、[LYNX](https://openreview.net/forum?id=rSKYIHN4OX)（conformal 校准，token 少 30–70%，一个 head 跨领域可迁移）、[RPDI-EE](https://openreview.net/forum?id=5UKFuMgIQm)、[OS-Pruner](https://openreview.net/forum?id=cB7emUeNVr)、[Pandora's-box FPI](https://openreview.net/forum?id=orRObNupcB)。
- **RL 长度塑形。** [LEAD](https://openreview.net/forum?id=rztqc0ADFS)、[AES](https://openreview.net/forum?id=s9CM1Mf5CE)（长度 −52.9%，准确率 +3.7）、[CIB](https://openreview.net/forum?id=xN22FIniMr)、[TokenProbe](https://openreview.net/forum?id=hrWCDkWrpQ)（token −76%）、[MinPath](https://openreview.net/forum?id=97D6nGHhFK)。
- **隐式推理。** [LCP](https://openreview.net/forum?id=Iv6yJZqzWG)、[LatentRAG](https://openreview.net/forum?id=JWv9VTeebX)（延迟约 −90%）、[MIRAGE](https://openreview.net/forum?id=0M1aZJgLap)。

另一半是测试时算力分配。[HATS](https://openreview.net/forum?id=BhyoBRJYPG) 从 prefill 隐状态预测是否需要更多采样（样本 −48%）。[StepBack](https://openreview.net/forum?id=skhKf04svt) 只从第一个错误处重采样。[LatBP](https://openreview.net/forum?id=yLcpYgtJ0Z) 提出全局并行思考预算的"过度扩展诅咒"。覆盖面最广的数据点是 [Training Quality Determines Efficiency Boundaries](https://openreview.net/forum?id=fwB1MwSJVM)：50 个模型的准确率在约 1,000 token 处饱和；限制长度反而让 GSM8K *提高* 15.4 pp；同等规模下，训练方法差异带来 5–19× 的 token 效率差距。

**推理效率现在也是训练时的问题。** RL rollout 本身就是生成，所以 RL 论文在用 KV、投机、调度、FP4 等推理技巧（[DUET](https://openreview.net/forum?id=N80WSnmidb)、[HIVE](https://openreview.net/forum?id=oLEiPvaZRf)、[Canopy](https://openreview.net/forum?id=FPJ4b4JwEE) 比 verl 快 1.6–3.6×、[GCD](https://openreview.net/forum?id=GHjzEOgABS) 处理陈旧 KV 偏差、[CPA](https://openreview.net/forum?id=jCqn6PPPpi) 和 [HiF4-RL](https://openreview.net/forum?id=BDwmB9cg99) 做 FP4 rollout）。560 篇里有 56 篇提到 RL 或 rollout。

## 5. 量化 —— 4-bit 前沿由硬件格式定义（72 篇）

**这里最能部署的量化论文并没有发明新变换，而是在 NVFP4/MXFP4 格式和 Blackwell 执行模型里找冗余来利用。仍围绕 INT 网格和 FP16 旁路分支设计的方法，在优化一个硬件已经离开的目标。**

格式层工作（11 篇）：
- [RaZeR](https://openreview.net/forum?id=pnWgnXoHMP) 重新利用 NVFP4 多余的负零和缩放因子里没用到的符号位（weight-only 下困惑度损失比原生 NVFP4 少 34.6%）。
- [Grid Games](https://openreview.net/forum?id=M4Xj5w0EcJ) 让每个 micro-block 在两个及以上 4-bit 网格中选一个；提出的 SFP4 可在 TensorCore 上实现。
- [BiLoCo](https://openreview.net/forum?id=qC1Ogzw65q) 把 SVDQuant 式低秩修正存成 ±1 向量，在同一个 B300 融合 kernel 里让它在 CUDA core 上与 FP4 tensor-core GEMM *并发*执行；batch 1 时最多只比纯 FP4 慢 11%。
- [ReSET](https://openreview.net/forum?id=devQEPcZzG) 加了一个小 M 的 NVFP4 kernel（比 vLLM NVFP4 快 2.5×，端到端约为 BF16 的 2×）。
- FP4 训练在扩散：[昇腾上的 HiFloat4 预训练](https://openreview.net/forum?id=UhkVj158YU)不需要任何稳定化技巧，效果优于加满稳定化的 MXFP4；[Normalized Architectures are Natively 4-Bit](https://openreview.net/forum?id=dcb94zxXYq) 让 nGPT 不用 Hadamard、不用 per-tensor 缩放就能端到端 NVFP4 训练。

旋转有了理论支撑。[Provable Quantization with RHT](https://openreview.net/forum?id=xFz5PQluzT) 证明加 dither 的单个 Hadamard 达到随机旋转的 MSE（包括加 dither 的 TurboQuant）。[Two RHTs suffice](https://openreview.net/forum?id=rLkcrecPav) 证明两个 Hadamard 复合后每个坐标与高斯分布的距离在 O(d^-1/2) 以内。方法论文继续细化：针对巨大离群值的 [SignRot](https://openreview.net/forum?id=U5hyumUfdC)、用闭式 Procrustes 旋转的 [ConQuR](https://openreview.net/forum?id=cjdkWpDBIO)、[Kashin-DCT](https://openreview.net/forum?id=UrdhHjjT3j)。

PTQ 求解器继续细化 GPTQ 的误差传播：
- [CoreQ](https://openreview.net/forum?id=2OSsvaeOHi)、[CMPQ](https://openreview.net/forum?id=LmeQn4hd4y)、[MPQ](https://openreview.net/forum?id=zeReH3nsZq)（用 message passing 代替硬决策）、[DICEQuant](https://openreview.net/forum?id=zk0THf3od5)。
- 标量与向量量化的差距从两边收窄。[GSQ](https://openreview.net/forum?id=xPoqKULr74) 用 Gumbel-Softmax 做标量分配，在 2–3 bit 上补上了与 QTIP 的大部分差距，同时兼容 GGUF K-quant，并能扩展到 Kimi-K2.5。[Leech 格 LLVQ](https://openreview.net/forum?id=tRi401SBRQ) 直接超过 QTIP。
- 也有无损压缩：[NyoomFloat12](https://openreview.net/forum?id=OCT6Zc4IU0) 用固定 12-bit 的 BF16 格式（GEMV 比 cuBLAS 快 1.35×，省出的 KV 空间带来最多 2.67× 吞吐）。

第二条线：**"benchmark 准确率恢复了"不再被当作无损的证明。**
- [Tool-trigger contract](https://openreview.net/forum?id=7CU4DLB7yh)：W4A16 QAT 把 MMLU 恢复到差 0.3 分以内，但在 70B 模型上错误触发工具的比例高了约 4 pp。
- [ACQueReLlo](https://openreview.net/forum?id=9aiPOrUn3v)：感知对齐的 bit 分配。
- [Quantization-induced flips](https://openreview.net/forum?id=cxWrTgqwLx)：量化导致的预测翻转来自频谱特性，而非随机噪声。
- [Computational Depth Principle](https://openreview.net/forum?id=k2VA2TJFFL)：保真度随串行深度按 p̂ⁿ 衰减。

这个簇里有三篇本 repo 已解读过：[CMPQ](../interpretations/CMPQ-2611.39190/)、[FragCal-DC](../interpretations/FragCal-DC-2611.11079/)（[OpenReview](https://openreview.net/forum?id=yY3pWWSxW5)）、[GSQ](../interpretations/GSQ-2604.18556/)。MoE 量化论文 [AlphaQ](../interpretations/AlphaQ-2606.04980/)（[OpenReview](https://openreview.net/forum?id=gNcuTCbBdm)）也已解读，它按重尾谱特性分配 bit，不需要校准数据。[TriS-MoE](https://openreview.net/forum?id=OQDkkukEEU) 指出一个被低估的点：在 1 bit 左右，*元数据*（scale、bitmap）会把有效精度推回约 3 bit。

这个簇并非全是文本：8 篇量化 diffusion/视频 DiT（其中两篇在 AMD Instinct 上测：[KroQuant](https://openreview.net/forum?id=oBmgoOB66g) 在 MI350X，[LoRaQ](https://openreview.net/forum?id=2S5ArH5uJa) 在 MI355 上 3.19×），11 篇针对 VLM/VLA/ViT。MLSys 报告里"单独的权重量化在退潮"的说法，越来越像会议分流造成的假象。*[venue artifact]*

## 6. 注意力算子 —— 混合结构和快 kernel 可信，纯 kernelized 注意力不可信（55 篇）

**除非对比的是 FlashAttention-3/4，否则"线性/kernelized 注意力更快"的说法要打问号——本届自己的 benchmark 论文说通常并不更快。可信的方向是稀疏+全注意力的混合结构，以及更好的循环*kernel*，而不是直接线性化替换。** [The Kernel Reality Check](https://openreview.net/forum?id=tVaxhv0A2z) 发现，在大多数长度上 FlashAttention 的显存和实际耗时都优于最先进的 kernelized 方法（只有自回归显存是明确例外）；已报告的收益经常无法复现；2–10 分的质量差距不随规模缩小。反过来，[GPU Hierarchy Meets Structured Matrices](https://openreview.net/forum?id=m6QBIQ5qCZ) 修正了 Mamba-2/3、GDN、KDA 共用的 segsum mask 在速度与数值稳定之间的取舍，成为第一个在 prefill 关键的 2–4K 长度上胜过 FlashAttention-4 的线性时间层（比 Triton 版 Mamba-2 快 4.1×）。

稀疏注意力在向动态预算和少步转换收敛：
- [RTPurbo](https://openreview.net/forum?id=bR3PWtkIml)：全注意力 LLM 只需几百步训练就能变稀疏（1M 长度 prefill 9.36×）。
- [DashAttention](https://openreview.net/forum?id=axGCEGSg4a)（α-entmax，比 FA3 快 3.3×）、[SAS](https://openreview.net/forum?id=Wgm2AWIzrX)、[Prism](https://openreview.net/forum?id=L5vrlNwsCo)（128K 解码 3.4×）、按层路由的 [Flux Attention](https://openreview.net/forum?id=BfLKfkqbAC)。
- 不需要精确全局 Top-K 的分布式 DeepSeek Sparse Attention：[IDSA](https://openreview.net/forum?id=B2d9y3Xf62)，在 DeepSeek-V3.2 和 GLM-5 上验证。
- 兼容 chunked prefill、可接入引擎的变体：[CompactAttention](https://openreview.net/forum?id=H2kz1bJFuL)，以及 vLLM 内的 [UniPrefill](https://openreview.net/forum?id=VU9bHYAvdH)。

线性/混合架构持续改进：[Gated DeltaNet-2](https://openreview.net/forum?id=zdcl2dDW9a)、[Sparse Delta Memory](https://openreview.net/forum?id=8qEsjLzluv)、[M²RNN](https://openreview.net/forum?id=1BghQYvh91)、[Raven](https://openreview.net/forum?id=TAeR7iXyQR)、[Orthros](https://openreview.net/forum?id=Ggocm0VXS9)（线性 prefill + 全注意力 decode，prefill 21.9×）。如何 serving 它们也成了独立话题：[KVBuffer](https://openreview.net/forum?id=9sEutXZ2qj) 在 SGLang 里为 Qwen3.5/Nemotron-3 延迟状态更新（1.47×；投机解码下可承载 5× 请求）；一篇 NPU 论文把 [delta-rule 三角矩阵求逆](https://openreview.net/forum?id=fU54rMdv6G)加速 4.3×。另有 10 篇是视频 DiT 稀疏注意力，稀疏度最高 95–97%（[SpargeAttention2](https://openreview.net/forum?id=CHKbRr1YwB)、[SLA2](https://openreview.net/forum?id=mTASL9d9xh)、[MonarchRT](https://openreview.net/forum?id=uq5wy9i8fB)）。*标注：视觉生成，非 LLM。*

## 7. Token 与上下文压缩 —— 拥挤，且部分在测错东西（62 篇）

**视觉 token 剪枝是 NeurIPS 2026 最拥挤、最难做出差异的子领域。只在首 token 基准上验证过的 decode 阶段结论，应打折看待；[TwinPrune](https://openreview.net/forum?id=cmNvJykWg5) 证明那类基准根本看不到 decode 阶段的损伤。** 在 decode 时删掉*全部*视觉 KV，MMBench、POPE、ScienceQA 纹丝不动，TextVQA 和 MM-Vet 却暴跌几十分。62 篇里有 27 篇是 VLM/视频 LLM 的 token 剪枝，这条审计结论适用面很广。

有特色的工作：
- 可在后续层重新评估的剪枝：[SwiftVLM](https://openreview.net/forum?id=dxV7Vwadng)。
- 剪枝结合自投机来加速 decode：[FlashPruner + LoFT](https://openreview.net/forum?id=T7WbWqjpqm)。
- 用视频编解码域的信号代替 RGB 帧：[CoPE-VideoLM](https://openreview.net/forum?id=RvGMXiyXQI)（TTFT −86%）、[OneVision-Encoder](https://openreview.net/forum?id=PhUCpeOqyR)、[HIMMEL](https://openreview.net/forum?id=Xf9DEJzFEl)。

文本上下文这部分比它的规模更有意思：
- [Short-Context Dominance](https://openreview.net/forum?id=6waI39kcJc)：1–7K 文档中 75–80% 的 token 只需要最后 96 个 token 就能预测。
- [The LLM Scaling Paradox in Context Compression](https://openreview.net/forum?id=H9lFJNJ2so)：*更大*的压缩器还原上下文反而更不忠实，会用先验覆盖原文事实。
- 同时削减 FFN 成本的 prefill 剪枝：[CutAttn](https://openreview.net/forum?id=zCmAsPM9EI)、[FastPrefill](https://openreview.net/forum?id=AEnl58AdSd)。
- agent 侧压缩：多 agent 之间通过 cache 而非文本交接（[CacheMAS](https://openreview.net/forum?id=FKl2gcTSgN)，token 约少 3×）、自我演化的终端输出压缩（[TACO](https://openreview.net/forum?id=MMhankfnpV)）、循环记忆 agent（[MHM](https://openreview.net/forum?id=DSY0xstaO3)）。

DiT feature caching（[IdealCache](https://openreview.net/forum?id=3jq55sxmcq)、[FreqCa](https://openreview.net/forum?id=xRAhPVJ1wk)）也在这个簇。*标注：视觉生成。*

## 8. Serving、kernel 与 MoE —— 目标工作负载是 agent 和 RL，不是聊天（39 + 15 + 16 篇）

**NeurIPS 上的系统论文越来越多地建模 agent 和 RL rollout 负载，而不是聊天 trace。最值得先采用的是少数有生产证据的结果，而不是加速数字最大的那些。**

生产与真实 trace 证据：
- [Qrita](https://openreview.net/forum?id=4dnBXjV4Za)：基于 pivot 的 top-k/top-p 采样器，**已成为 vLLM 默认的 Triton 采样器**（吞吐最多 1.4×，显存减半）。
- [BalanceRoute](https://openreview.net/forum?id=6T70E9SD49)：在 144 卡 NPU 集群上用生产 trace 处理数据并行 decode 的负载不均。
- [The 1/W Law](https://openreview.net/forum?id=eQmwjbxAVA)：每瓦 token 数与 *serving 上下文窗口*成反比。在 Llama-3.1-70B 上相差 40×；按上下文长度路由能把集群 tok/W 提高 2.5×，比升级到 B200 的收益还大。

调度：
- 能在 vLLM 里跑的理论：[Smallest Volume First](https://openreview.net/forum?id=kyUowLfsTH) 把近似比从 48 降到约 3。
- 分支并行准入控制：[PACE](https://openreview.net/forum?id=s3hkn23fkN)，goodput 1.77×。
- token 级路由系统：[TokenRouter](https://openreview.net/forum?id=VCbatQAXJV)。
- agent 流分解：[AgentWeave](https://openreview.net/forum?id=bpk2nFIPmf)。
- 一个安全提醒：[Fill-and-Squeeze](https://openreview.net/forum?id=Mt7nS68ZZM) 攻击 vLLM 的*调度器*（耗尽 KV + 强制抢占，TTFT 劣化 75–742×）；而算法层的延迟攻击会被 continuous batching 消解。

kernel 工作现在大多是 *LLM 写的* kernel。[AVO](https://openreview.net/forum?id=MFTuhhh6v1) 让 agent 连续演化 7 天注意力 kernel，在 B200 上比 FlashAttention-4 最多快 10.5%；[DRTriton](https://openreview.net/forum?id=vIGiwZgJHT) 和 [QiMeng-MegaKernel](https://openreview.net/forum?id=NYcBKCjBjb)（比 vLLM 最多快 5.04×）走同一条路。[μCUTLASS + Speed-of-Light](https://openreview.net/forum?id=z71DjAr4OZ) 显示，没有完整性检查时，LLM 写的 kernel 报告的加速可能因"刷 benchmark"被夸大最多 1.9×——这条提醒适用于整个子领域。

MoE 工作主要在显存一侧：
- 专家剪枝与合并：[MoE-PBA](https://openreview.net/forum?id=3mjFgM0ciF)、[FlexMoE](https://openreview.net/forum?id=dTCZtqedSq)（Qwen2-57B 上剪掉 50% 路由专家参数仍保留 99.8% 性能）、[MAEP](https://openreview.net/forum?id=ycGTW508pr)、[LightMoE](https://openreview.net/forum?id=2khLPBzsDi)、[MoE→dense](https://openreview.net/forum?id=hmvlyb1yQu)。
- 端侧 offload：[CECAR](https://openreview.net/forum?id=UBnFBfqZgu) 在 16 GB 显存里跑 Qwen3-30B-A3B，专家从 SSD 读取，达到 12.5 tok/s；[MoE-SpAc](https://openreview.net/forum?id=PzDCaziC8F) 把投机解码当作预取的探针。
- [CHoRD](https://openreview.net/forum?id=OK9jVw9YBS) 是唯一一篇 chiplet 调度论文，在 4×MI210 上验证。

## 9. 成熟度：实用 vs 研究

**能直接部署的部分很小，集中在 KV 量化/复用、采样器和 kernel。方法里带 "native"、"pretrain" 或 "convert" 字样的，都要先花训练预算才能省下东西。**

- **已上线或有生产证据：**
  - [Qrita](https://openreview.net/forum?id=4dnBXjV4Za)，已合入为 vLLM 默认采样器。
  - [BalanceRoute](https://openreview.net/forum?id=6T70E9SD49)，基于 144 卡 NPU 的生产 trace。
  - [VHA](https://openreview.net/forum?id=6chRc0Xfxr)，在工业级 30B-A3B MoE 上验证，推理时可折叠回标准 GQA。
  - [SparDA](https://openreview.net/forum?id=ebgCEX65Tc)（NVlabs，已适配 GLM-5.1 754B）。
  - [IDSA](https://openreview.net/forum?id=B2d9y3Xf62)，在 DeepSeek-V3.2/GLM-5 上验证。
  - [ASP](https://openreview.net/forum?id=oskhumpV2y)，用于内部电信领域 RL 流程。
- **已集成进引擎、training-free（可以拿来实测）：**
  - KV：[OSCAR](https://openreview.net/forum?id=ByTqCb7VnS) 和 [TriAxialKV](https://openreview.net/forum?id=0PStm4OPPJ)（SGLang/vLLM 的 KV-INT2）、[MiniPIC](https://openreview.net/forum?id=bLPv1lSYrI)、[DisSparse](https://openreview.net/forum?id=zcxTKrFsxv)（vLLM 里的 top-p 稀疏注意力，batch 8×）、[SplitZip](https://openreview.net/forum?id=tksnxsc1Fc)。
  - 解码与注意力：[P-EAGLE](https://openreview.net/forum?id=PlnpZsdFsg)、[FastDraft](https://openreview.net/forum?id=Sg8rYQS4Lz)、[KVBuffer](https://openreview.net/forum?id=9sEutXZ2qj)、[UniPrefill](https://openreview.net/forum?id=VU9bHYAvdH)。
  - 权重：[NyoomFloat12](https://openreview.net/forum?id=OCT6Zc4IU0) 和 [GSQ](https://openreview.net/forum?id=xPoqKULr74)（兼容 GGUF）。
  - 这些延续了系统会议的 training-free 风格。
- **研究级、training-free：** 大部分 KV eviction 打分、大部分 dLLM 采样器、大部分 token 剪枝方法、推理的 early-exit/停止规则。试起来便宜，但 §3、§4、§7 的审计（KV 量化下的安全性、推理长度、只测 prefill 的基准）提醒：要在论文没测的那个维度上评估它们。
- **需要训练或转换：** dLLM 与 AR→dLLM 转换、线性/混合注意力、QAT 与 FP4 预训练、RL 高效推理、隐式推理、KV-CAT、NGC。上限最高，可迁移性最差。

## 方法与分布

**筛选。** OpenReview venue 为 `NeurIPS.cc/2026/Conference`（分页拉取 `/-/Submission`，保留 `venueid == venue` 的论文）。得到 7,895 篇 accepted，全部有摘要（公开的 note 共 8,189 条，其余 294 条是 `Rejected_Submission`）。
1. **第一轮。** 偏召回的关键词预筛：至少命中两个推理/压缩相关词，外加一个 LLM/transformer 相关词，得到 1,080 篇候选。LLM 分类器（Claude Sonnet 4.6，放宽的算法层推理效率口径，12 个子方向）判定 520 篇相关。
2. **第二轮。** 召回检查发现，第一轮漏掉了摘要里从不提 "LLM" 的量化/剪枝论文（例如两篇 Hadamard 证明论文）。对另外 322 篇命中量化/剪枝/稀疏/KV/投机/缓存等词的候选再做分类，新增 40 篇（量化 9、剪枝 4、KV 2、MoE 2）。

合计 560 篇。

**阅读覆盖。** 第一轮 520 篇摘要全部通读；第二轮通读了与 repo 方向和解码相关的 18 篇，其余 22 篇（路由、agent、视频选帧）只看了标题。与 ICML/NeurIPS-2025 报告不同，本报告每个簇都完整读过，但正文仍只链接代表性论文；下面的附录链接了 repo 关注方向的全部论文。

**560 篇的分布（分类器子方向）：**

| 簇 | 篇数 | 簇 | 篇数 |
|---|---|---|---|
| 投机 / 并行解码 | 100 | 剪枝 / 低秩 / 蒸馏 | 43 |
| KV cache | 86 | serving 系统 | 39 |
| 量化 | 72 | MoE 推理 | 16 |
| token / 上下文压缩 | 62 | kernel / 编译器 | 15 |
| 推理效率 | 57 | early exit / 动态计算 | 10 |
| 高效注意力 | 55 | 其他 | 5 |

*以上是分类器给出的机械标签，正文分析按问题组织。偏差说明：(1) 560 篇中 122 篇（约 22%）是 VLM/VLA/视频 LLM 或视觉生成论文，正文中出现时已标注，但仍计入各簇。(2) 分类器对视觉生成的判断不一致，部分 diffusion-DiT 加速论文被判为不相关，因此视觉生成的数量是下限。(3) 口径放宽，很多论文需要训练。(4) 这是"NeurIPS 收了什么"，不是"领域做了什么"；关键词召回意味着 560 仍是下限。*

---

## 附录 —— 本 repo 关注方向论文清单（量化 · KV cache · 剪枝/低秩 · MoE 压缩 · diffusion 模型压缩）

NeurIPS 2026 中落在本 radar 关注桶（`ptq`/`low_bits`/`qat`、`kv_cache`、`pruning_distill`、`diffusion`）里的全部论文，按子主题分组；子主题是我在分类器簇基础上手动划分的。★ = 已在 [`interpretations/`](../interpretations/) 解读；◆ = 每日 radar 已收录过（`digests/`，按标题匹配）；*(VLM)* / *(visual-gen)* = 非文本 LLM。

### 量化（72 篇，另加 MoE 簇中的 TriS-MoE）

**LLM 权重/激活 PTQ —— 求解器、旋转、混合精度、校准** (25)

- [DICEQuant: Distortion-Compensated Rounding with Dual-Ended Shrinkage for LLM Quantization](https://openreview.net/forum?id=zk0THf3od5)
- [MixNLQ: An Effective Post-Training Nonlinear Low-Bit Quantization Method for Large Language Models](https://openreview.net/forum?id=NAj1slTG0T)
- [GRINQH: Graded Input-dependent Quantization Hierarchy for Efficient LLM Generation](https://openreview.net/forum?id=DOTl7hxxnO)
- [When Calibration Data Matter in Sub-4-Bit Language Model Quantization](https://openreview.net/forum?id=yY3pWWSxW5) ★ ◆ — [解读](../interpretations/FragCal-DC-2611.11079/)
- [CMPQ: Compensatory Quantization via Input-Aware Hessian Damping](https://openreview.net/forum?id=LmeQn4hd4y) ★ ◆ — [解读](../interpretations/CMPQ-2611.39190/)
- [ScaleBITS: Scalable Bitwidth Search for Hardware-Aligned Mixed-Precision LLMs](https://openreview.net/forum?id=TpYhEftiHb) ◆
- [SignRot: LLM Quantization with Massive Outlier-Aware Sign-Adjusted Rotation](https://openreview.net/forum?id=U5hyumUfdC)
- [GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling](https://openreview.net/forum?id=xPoqKULr74) ★ ◆ — [解读](../interpretations/GSQ-2604.18556/)
- [Leech Lattice Vector Quantization for Efficient LLM Compression](https://openreview.net/forum?id=tRi401SBRQ) ◆
- [Fractional Power-of-Two Quantization for Efficient and Effective Multiplier-Free LLM Inference](https://openreview.net/forum?id=PZZZiYPLst) ◆
- [BiLoCo: Binary Low-Rank Corrections for Post-Training Quantization](https://openreview.net/forum?id=qC1Ogzw65q) ◆
- [ASQ: Agent-guided Semantic-aware Quantization for Large Language Models](https://openreview.net/forum?id=IJweSRZ9jh)
- [CoreQ: Mismatch-Corrected Successive Rounding for LLM Quantization](https://openreview.net/forum?id=2OSsvaeOHi)
- [ConQuR: Corner Aligned Activation Quantization via Optimized Rotations for LLMs](https://openreview.net/forum?id=cjdkWpDBIO) ◆
- [MoBiQuant: Mixture-of-Bits Quantization for Token-Adaptive Any-Precision LLM](https://openreview.net/forum?id=SztgGrvHcl)
- [D²Quant: Accurate Low-bit Post-Training Weight Quantization for LLMs](https://openreview.net/forum?id=Zx81NVkpZ2) ◆
- [MPQ: A Message-Passing View of Post-Training Quantization](https://openreview.net/forum?id=zeReH3nsZq) ◆
- [Structured Transforms for Low-Overhead Quantization of Language Models](https://openreview.net/forum?id=UrdhHjjT3j) ◆
- [Differentiable Bit-Widths: Co-optimizing Pruning and Quantization via SVD for Ultra-Efficient LLM Compression](https://openreview.net/forum?id=y5tDLoawiV) ◆
- [Coverage-Based Calibration for Post-Training Quantization via Weighted Maximum Coverage over Outlier Channels](https://openreview.net/forum?id=BsTRAPk0F8) ◆
- [Predicting Quantization Price for Selecting PTQ Configurations Before Deployment](https://openreview.net/forum?id=LWK4LetKST)
- [I2LP: Iterative ILP with Update-Size Control for Reducing Surrogate-Task Mismatch in Bit-Width Selection](https://openreview.net/forum?id=X9Qr7zejV9)
- [Zero-Shot Quantization via Weight-Space Arithmetic](https://openreview.net/forum?id=wrUEnnSgXa)
- [LAMP: Look-Ahead Mixed-Precision Inference of Large Language Models](https://openreview.net/forum?id=LWLVRrXkuO)
- [BMAttn: Block-Aligned Mixed-Precision Attention Quantization for LLM Inference](https://openreview.net/forum?id=VZRJp36FMB)

**FP4 / microscaling 格式与低精度数值** (11)

- [Grid Games: The Power Of Multiple Grids for Quantizing Large Language Models](https://openreview.net/forum?id=M4Xj5w0EcJ) ◆
- [RaZeR: Pushing the Limits of NVFP4 Quantization with Redundant Zero Remapping](https://openreview.net/forum?id=pnWgnXoHMP)
- [ReSET: Accurate Latency-Critical NVFP4 Reasoning via Step-Aware Temperature Scaling](https://openreview.net/forum?id=devQEPcZzG) ◆
- [HiFloat4 Format for Language Model Pre-training on Ascend NPUs](https://openreview.net/forum?id=UhkVj158YU) ◆
- [HiFloat4 Format for End-To-End Reinforcement Learning Post-Training of Large Language Models](https://openreview.net/forum?id=BDwmB9cg99) ◆
- [CPA: Efficient and Stable FP4 RL Training via Cross-Precision Alignment](https://openreview.net/forum?id=jCqn6PPPpi)
- [Normalized Architectures are Natively 4-Bit](https://openreview.net/forum?id=dcb94zxXYq) ◆
- [NyoomFloat12: Accelerating LLM Inference via Lossless 12-bit Weight Compression](https://openreview.net/forum?id=OCT6Zc4IU0)
- [Demystifying Numerical Errors in LLM Inference: Achieving Reproducible Inference for Mission-Critical Tasks with HEAL](https://openreview.net/forum?id=49aQ53Ipde)
- [The Quantization Benefits of Residual-Free Transformers](https://openreview.net/forum?id=18XtiYe9Gk)
- [Attention Sinks and Outliers in Attention Residuals](https://openreview.net/forum?id=yjVSLVS0Dh)

**QAT、低比特训练与量化理论** (8)

- [LOTION: Smoothing the Optimization Landscape for Quantized Training](https://openreview.net/forum?id=edK7DArfIF)
- [HESTIA: A Hessian-Guided Differentiable Quantization-Aware Training Framework for Extremely Low-Bit LLMs](https://openreview.net/forum?id=wbAS7CXyXl)
- [Rethinking Gradient Approximation in Quantization: A Zeroth-Order Expectation Perspective](https://openreview.net/forum?id=0ZZ3tyBGyc)
- [Angular Networks: Low-Bit Learning from Randomized Similarity Estimators](https://openreview.net/forum?id=ArO2Yj6xnL)
- [BQ-LoRA: Binary-Quantized Low-Rank Adapters as Implicit Regularizers for Parameter-Efficient Fine-Tuning](https://openreview.net/forum?id=nnhvsIx2Kl) ◆
- [Provable Quantization with Randomized Hadamard Transform](https://openreview.net/forum?id=xFz5PQluzT)
- [Quantizing With Randomized Hadamard Transforms: Efficient Heuristic Now Proven](https://openreview.net/forum?id=rLkcrecPav)
- [Inner Product Aware Quantization: Provably Fast, Accurate, and Adaptive Algorithms](https://openreview.net/forum?id=60WCaegfit)

**推理模型量化与行为/安全审计** (7)

- [LAQuant: A Simple Online Transform-free Large Reasoning Model Quantization by Layer-wise Lookahead Loss](https://openreview.net/forum?id=ucUpvTmeQM)
- [CodeQuant2: Enhanced Outlier Mitigation and Adaptive Clustering for Low-Precision LRMs](https://openreview.net/forum?id=jS7aRiV05d) ◆
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](https://openreview.net/forum?id=YulzlhXlgy) ★ ◆ — [解读](../interpretations/OverthinkPenalty-2606.00206/)
- [Benchmark Recovery Does Not Certify a Frozen Tool-Trigger Contract After Quantization](https://openreview.net/forum?id=7CU4DLB7yh)
- [ACQueReLlo: Alignment-Aware Constrained Quantization via Reinforcement Learning for Large Language Models](https://openreview.net/forum?id=9aiPOrUn3v)
- [Disentangling the Good From the Bad: Quantization-Induced Flips Are Not Random](https://openreview.net/forum?id=cxWrTgqwLx)
- [Computational Depth Predicts Quantization Sensitivity in Multimodal Models](https://openreview.net/forum?id=k2VA2TJFFL)

**MoE 量化** (3)

- [AlphaQ: Calibration-Free Bit Allocation for Mixture-of-Experts Quantization](https://openreview.net/forum?id=gNcuTCbBdm) ★ ◆ — [解读](../interpretations/AlphaQ-2606.04980/)
- [Route-Consistent Adaptation for Stable Quantization of Mixture-of-Experts Models with Theoretical Guarantees](https://openreview.net/forum?id=qZ58ypkC3E)
- [Structure, Subspace and System: Push the Real Limit of Extremely Low-Bit Quantization for MoE-LLMs](https://openreview.net/forum?id=OQDkkukEEU)

**VLM / VLA / ViT 量化** (11)

- [Comp²VLM: A Hybrid Framework Combining Quantization and Lossless Compression for Efficient Vision-Language Models](https://openreview.net/forum?id=Lr28LWsvm1) *(VLM)*
- [ProQuant: Progressive Quantization-aware Training for Edge MLLMs](https://openreview.net/forum?id=vCwUxyqgph) *(VLM)*
- [Breaking Modality Heterogeneity in Low-Bit Quantization for Large Vision-Language Models](https://openreview.net/forum?id=LmpNnlBWG5) *(VLM)*
- [SPHQuant: Efficient Extreme Low Bit Weight Quantization for Vision-Language Models](https://openreview.net/forum?id=fkP34GiYc2) *(VLM)*
- [ActQuant: Sub-4-bit Action-Guided Backbone Weight-Only Quantization for Vision-Language-Action Models](https://openreview.net/forum?id=7qAjVpGyah) *(VLM)*
- [RPFQ-ViT: Rotated Phase-Frame Quantization for Extremely Low-Bit Weights in Vision Transformers](https://openreview.net/forum?id=XB7p2Y3eXt) *(VLM)*
- [Post-Training Quantization with Gradient-Projected Fisher Approximation for Vision Transformers](https://openreview.net/forum?id=ZWDJy4JaBH) *(VLM)*
- [FTerViT: Fully Ternary Vision Transformer](https://openreview.net/forum?id=9SnaFlb35c) *(VLM)*
- [Not All Tasks Quantize Equally: Fisher-Guided Quantization for Visual Geometry Transformer](https://openreview.net/forum?id=b31hQvoPCd) *(VLM)*
- [Hardware-Friendly Token-Group Activation Quantization for Low-Bit Mamba Super-Resolution](https://openreview.net/forum?id=46hNfjRw3m) *(VLM)*
- [Precision As You Need: Stochastic Computing Is a Dense Adaptive Quantizer](https://openreview.net/forum?id=63tLNzOrMq) *(VLM)*

**Diffusion / 视频生成量化** (8)

- [DiRotQ: Rotation-Aware Quantization for 4-bit Diffusion Transformers](https://openreview.net/forum?id=2vvKmRgMuy) ◆ *(visual-gen)*
- [KroQuant: Kronecker-Structured Block Transforms for Efficient Post-Training Quantization of Diffusion Transformers](https://openreview.net/forum?id=oBmgoOB66g) ◆ *(visual-gen)*
- [LoRaQ: Optimized Low Rank Approximation for 4-bit Quantization](https://openreview.net/forum?id=2S5ArH5uJa) ◆ *(visual-gen)*
- [Exact Channel Decoupling via Joint Diagonalization and Uniform Splicing for Diffusion Transformer Quantization](https://openreview.net/forum?id=mO4pYQLElU) *(visual-gen)*
- [SemanticDialect: Semantic-Aware Mixed-Format Quantization for Video Diffusion Transformers](https://openreview.net/forum?id=OUu9rCOcuz) *(visual-gen)*
- [PermuQuant: Lowering Per-Group Quantization Error by Reordering Channels for Diffusion Models](https://openreview.net/forum?id=bQr7RtVC2C) *(visual-gen)*
- [Q-ARVD: Quantizing Autoregressive Video Diffusion Models](https://openreview.net/forum?id=RMJiMyWid7) *(visual-gen)*
- [DSAQuant: Denoising-Stage-Aligned Quantization-Aware Training for Video Generation](https://openreview.net/forum?id=ed33sAgUBp) *(visual-gen)*


### KV cache（86 篇）

**驱逐 / 选择打分** (20)

- [RCSTAT: A Statistical Framework of Relative Contextualization in Transformers](https://openreview.net/forum?id=4kHWCwyprC)
- [Make Each Token Count: Towards Improving Long-Context Performance with KV Cache Eviction](https://openreview.net/forum?id=VBVa8FIJRl)
- [The risk of KV cache compression](https://openreview.net/forum?id=IxNf37GZip)
- [Task-Aware KV Cache Compression for LLM Agents via Utility-Driven Step Pruning](https://openreview.net/forum?id=4z1e71VXI6)
- [Global Importance Estimation for KV Cache Eviction](https://openreview.net/forum?id=N1gDvQ8d8n)
- [Neural Garbage Collection: Learning to Forget while Learning to Reason](https://openreview.net/forum?id=WibVOPxZMf)
- [Fast KVzip: Efficient and Accurate LLM Inference with Gated KV Eviction](https://openreview.net/forum?id=hbemMJsy3u) ◆
- [CompilerKV: Risk-Adaptive KV Cache Compression via Offline Experience Compilation](https://openreview.net/forum?id=MYIR2frWUj)
- [Value-Aware Stochastic KV Cache Eviction for Reasoning Models](https://openreview.net/forum?id=R0GnMD9bkE) ◆
- [Adaptive Mass-Segmented KV Compression for Long-Context Reasoning](https://openreview.net/forum?id=M9KP5PrKtK)
- [Reformulating KV Cache Eviction Problem for Long-Context LLM Inference](https://openreview.net/forum?id=IomgdYliGM) ◆
- [DropKV: Decoupling Residual-Output Perturbation for Near-Optimal KV-Cache Eviction](https://openreview.net/forum?id=UVbaJoD3Qa)
- [SpectralKV: Redundancy-Aware KV Cache Compression via Spectral Coreset Selection](https://openreview.net/forum?id=ttixAKQvFd)
- [MoEZip: Routing-Aware KV Cache Compression for Sparse Mixture-of-Experts LLMs](https://openreview.net/forum?id=R8hTibgKBX)
- [Token Filtering: Online Attention Pruning via KV Similarity for Efficient LLM Inference](https://openreview.net/forum?id=RzG4Ya6AGY)
- [EAT: Eviction-Aware Training for Long-Context LLM Inference on Edge Devices](https://openreview.net/forum?id=4YJpkRqrAO)
- [PatchKV: Weight Space Compensation of KV Cache](https://openreview.net/forum?id=fTgwQmKmJx)
- [EchoKV: Efficient KV Cache Compression via Similarity-Based Reconstruction](https://openreview.net/forum?id=PE7GYmhRfw) ◆
- [ResKV: Residual-based Channel-wise Unstructured Pruning for KV Cache Compression](https://openreview.net/forum?id=PcOi9GxwJj)
- [Training Transformers for KV-Cache Compressibility](https://openreview.net/forum?id=igMG5UgMAj)

**KV 量化 / 低比特 / 无损传输** (12)

- [KV Cache Compression via Attention Output Distortion Minimization](https://openreview.net/forum?id=IZ1HIOsJHX)
- [InQuant: In-Place Mixed-Precision KV Cache Quantization via Saliency-Aware Neighbor-Slot Reuse](https://openreview.net/forum?id=2qVEX3Ujtr)
- [Alignment Collapse Under KV Cache Quantization: Diagnosis and Mitigation](https://openreview.net/forum?id=iyno3PkrLm)
- [AdaKVQ: Adaptive Mixed-Precision KV Cache Quantization For Efficient Reasoning Models](https://openreview.net/forum?id=MaITgepVoU)
- [ADKV: A Low-Overhead Adaptive Delta Quantization for KV Cache in LLM Inference](https://openreview.net/forum?id=eg0RKFy1ZG)
- [RankVQ: Low-Rank Parameterized Commutative Vector Quantization for KV Cache Compression](https://openreview.net/forum?id=wBu1wjG1xm)
- [OCTOPUS: Optimized KV Cache for Transformers via Octahedral Parametrization Under optimal Squared error quantization](https://openreview.net/forum?id=PTfy7K7w8o) ◆
- [SnapMLA: Efficient Long-Context MLA Decoding via Hardware-Aware FP8 Quantized Pipelining](https://openreview.net/forum?id=vkrSWou03u) ◆
- [KV-COBRA: KV Cache Compression via Co-Optimized Bit-Rank Allocation](https://openreview.net/forum?id=Gr6czrHyEk) ◆
- [OSCAR: Offline Spectral Covariance-Aware Rotation for 2-bit KV Cache Quantization](https://openreview.net/forum?id=ByTqCb7VnS) ◆
- [TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for Agentic Inference Tasks](https://openreview.net/forum?id=0PStm4OPPJ)
- [SplitZip: Ultra Fast Lossless KV Compression for Disaggregated LLM Serving](https://openreview.net/forum?id=tksnxsc1Fc)

**解码期稀疏检索 / offload** (8)

- [Sparse Attention as a Range Searching Problem: Towards an Inference-Efficient Index for KV Cache](https://openreview.net/forum?id=htJoIGk2K0)
- [CommunityKV: Efficient Long-Context Decoding via Graph Partitioning](https://openreview.net/forum?id=BNHDGnaga1)
- [DisSparse: Pipelined Top-p Sparse Attention for  Long-Context LLM Serving](https://openreview.net/forum?id=zcxTKrFsxv)
- [LAPrune: Logits-Aligned Scoring Proxy for KV Pruning via Vector Quantization](https://openreview.net/forum?id=YCnekVg1si)
- [Coverage-Verified Sparse Attention: Closed-Loop Quality Control for Long-Context LLM Decoding](https://openreview.net/forum?id=8Z6u3YSO1c) ◆
- [AsdaKV: Attention-Overlap Driven Semantic KV Retrieval for Long-Context LLMs](https://openreview.net/forum?id=njapeOwRUM)
- [SparDA: Sparse Decoupled Attention for Efficient Long-Context LLM Inference](https://openreview.net/forum?id=ebgCEX65Tc) ◆
- [MAGE: All-[MASK] Block Already Knows Where to Look in Block Diffusion LLM](https://openreview.net/forum?id=qf4h7O2aYi)

**跨请求 / agent / 模型的复用与共享** (17)

- [MiniPIC: Flexible Position-Independent Caching in <100LOC](https://openreview.net/forum?id=bLPv1lSYrI)
- [KVFocus: A Perturbation-Theoretic Token-Risk Score for Selective KV Cache Reuse in RAG](https://openreview.net/forum?id=tTROr3ucO0)
- [HeMeR: Heterogeneous Memory Reconciliation for Embodied Agents via Structured KV Reuse](https://openreview.net/forum?id=xMqv6BYsZv)
- [Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse](https://openreview.net/forum?id=ImLkPKhbKo) ◆
- [Towards Direct Latent-Space Synthesis for Parallel Branches in LLM-Agent Workflows](https://openreview.net/forum?id=Og5N7tTV6X)
- [AgentKVShift: Efficient KV Cache Reuse for Agentic Memory Systems](https://openreview.net/forum?id=5uRXWGrFvm)
- [Bridging the Gap: Position-Independent Cache Reuse for Hybrid SSM-Attention Architectures](https://openreview.net/forum?id=SZ24HRIAMK)
- [KV-PRM: Efficient Process Reward Modeling via KV-Cache Transfer for Multi-Agent Test-Time Scaling](https://openreview.net/forum?id=gdMVW6Iny8)
- [HybridCache: Enhancing Prefix Caching for Linear–Softmax Language Models](https://openreview.net/forum?id=ZlPah7doRw)
- [KV Packet: Recomputation-Free Context-Independent KV Caching for LLMs](https://openreview.net/forum?id=Cr4h2QelRG)
- [Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management](https://openreview.net/forum?id=cY4gQCRJvN)
- [GCD: Correcting Hidden-State Bias in Off-Policy Agentic RL](https://openreview.net/forum?id=GHjzEOgABS)
- [EngramState: Loadable Tool Priors for Efficient Function Calling](https://openreview.net/forum?id=ev5gqvsLa0)
- [Memory Inception: Latent-Space KV Cache Manipulation for Steering LLMs](https://openreview.net/forum?id=Z45sLXr4O9)
- [InduceKV: Fixed-Footprint Continual Adaptation of Multimodal LLMs via Inducing KV Memories](https://openreview.net/forum?id=Jb8bv8eTGB)
- [Urgency-Aware Autoregressive VLMs for Unanticipated Healthcare Occurrences](https://openreview.net/forum?id=oZu1lEHGvj)
- [OxyGen: Unified KV Cache Management for VLA Inference under Multi-Task Parallelism](https://openreview.net/forum?id=pGA2narTk6)

**架构层面的 KV 削减** (6)

- [Context as Low-Rank Weights: Bounded Parametric Dynamic Memory for Long-Context Modeling](https://openreview.net/forum?id=ndegfU6uMP)
- [Virtual Head Attention](https://openreview.net/forum?id=6chRc0Xfxr)
- [Dual Dimensionality for Local and Global Attention](https://openreview.net/forum?id=Zujn6IDCvy)
- [DepthGraft: Structural Regularization through Hierarchical Cross-Layer KV Reconstruction](https://openreview.net/forum?id=RaqeCKA8Ch)
- [Scratchpad Patching: Decoupling Compute from Patch Size in Byte-Level Language Models](https://openreview.net/forum?id=L1cO6MnwfR)
- [Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference](https://openreview.net/forum?id=9iKWH7TwxX)

**Diffusion LM 的 KV 缓存** (2)

- [Polestar: Drift-Aware Cache Calibration and Token Commitment for Efficient Inference of Diffusion LLMs](https://openreview.net/forum?id=AsdJ0sPsgT)
- [EntropyCache: Decoded Token Entropy Guided KV Caching for Diffusion Language Models](https://openreview.net/forum?id=QX9lXOB8FY)

**VLM / 视频理解的 KV** (9)

- [CoRDS: Coreset-Based Representative and Diverse Selection for Streaming Video Understanding](https://openreview.net/forum?id=IJR2muDUYS) *(VLM)*
- [Q-ViK: Question-Guided Visual KV Cache Eviction for Large Vision-Language Models](https://openreview.net/forum?id=xvyNCwtt1q) *(VLM)*
- [Going Down Memory Lane: Scaling Tokens for Video Stream Understanding with Dynamic KV-Cache Memory](https://openreview.net/forum?id=vRUJgq7mDv) *(VLM)*
- [Static-Dynamic Disentanglement for Efficient Multi-Frame Vision-Language-Action Models](https://openreview.net/forum?id=lhhOfpsgc5) *(VLM)*
- [Look Before You Reason: Implicit Visual Thinking for Efficient Multimodal Reasoning](https://openreview.net/forum?id=tDZnYu9iz9) *(VLM)*
- [TACT-KV: Tri-Axis Cosine Transform for Compressing Volumetric KV Caches in Medical VLMs](https://openreview.net/forum?id=OU6bVNsqd3) *(VLM)*
- [ReToken: Improving Long-Context VLMs with Visual Retrieval Token](https://openreview.net/forum?id=3wq3a93YtO) *(VLM)*
- [TwinPrune: Density-Aware Two-Phase Token Pruning for Vision-Language Models](https://openreview.net/forum?id=cmNvJykWg5) *(VLM)*
- [FrameVGGT: Coherence-Preserving Memory for Bounded Streaming Geometry](https://openreview.net/forum?id=FFNTtlQxxZ) *(VLM)*

**视觉生成的 KV / feature cache** (12)

- [HeatKV: Head-tuned KV-cache Compression for Visual Autoregressive Modeling](https://openreview.net/forum?id=mPOtDA3Wld) *(visual-gen)*
- [VideoMLA: Low-Rank Latent KV Cache for Minute-Scale Autoregressive Video Diffusion](https://openreview.net/forum?id=LWMSPE1KSY) *(visual-gen)*
- [Z-Cache: Accelerating Diffusion Transformers via Self-Reflection](https://openreview.net/forum?id=18HPiP28RE) *(visual-gen)*
- [Map-Guided Caching: A Global Perspective for Efficient Diffusion Transformer](https://openreview.net/forum?id=OIRkHEYjkM) *(visual-gen)*
- [Dynamics-Aware Sparse Attention for Efficient Autoregressive Video Diffusion](https://openreview.net/forum?id=CAkj6hGR35) *(visual-gen)*
- [VAR-Q: Tuning-free KV Cache Quantization for Visual Autoregressive Image and Video Generation](https://openreview.net/forum?id=cKR2ed5g34) *(visual-gen)*
- [OmniMem: Scalable and Adaptive Memory Retrieval for Long Video Generation](https://openreview.net/forum?id=lJpXhbi9az) *(visual-gen)*
- [Addressable Memory for Video World Models](https://openreview.net/forum?id=TCL6m7hsBg) *(visual-gen)*
- [Focused Forcing: Content-Aware Per-Frame KV Selection for Efficient Autoregressive Video Diffusion](https://openreview.net/forum?id=vvkRFRkj8O) *(visual-gen)*
- [What Remains in Sight? Autoregressive Video Decoding as Representation-Guided Context Rewriting](https://openreview.net/forum?id=qPau1JT3fL) *(visual-gen)*
- [MedCache: Training-Free Spatially Aware Caching for Accelerated Medical Video Generation](https://openreview.net/forum?id=nJdSfl9uaK) *(visual-gen)*
- [Learning-to-Memorize: Dynamic Context Management for Long-Horizon Autoregressive Video Generation](https://openreview.net/forum?id=CfeDlcqmdj) *(visual-gen)*


### 剪枝、低秩与蒸馏（43 篇）

**非结构化 / 半结构化剪枝** (11)

- [A Free Lunch in LLM Compression: Revisiting Retraining after Pruning](https://openreview.net/forum?id=fXCIZretcP)
- [Scattered by Design: Why Per-Output Pruning Resists Structured Compression](https://openreview.net/forum?id=P0XAEBRFU2)
- [PATCH: Learnable Tile-Level Hybrid Sparsity for LLMs](https://openreview.net/forum?id=ABuaxVr804)
- [FiedlerPrune: Connectivity-Preserving Cross-Layer Pruning for Large Language Models](https://openreview.net/forum?id=1bEsw4hL3W)
- [The Sparsity Whisperer](https://openreview.net/forum?id=SkASoryYLq)
- [How Does Pruning Change Decisions in Large Language Models?](https://openreview.net/forum?id=XtuLvmYlSD)
- [Block-OBS-GS: Exact Per-Block Joint Brain Surgery with Gauss–Seidel Refinement for LLM Pruning](https://openreview.net/forum?id=TgdviE0ING)
- [Unifying Sparsity and Discreteness: One-Shot Pruning for Quantized LLMs via Discrete Optimization](https://openreview.net/forum?id=dMShldodM4)
- [TOM-Pruning: Target-aware Output Manifold for LLM Pruning](https://openreview.net/forum?id=Mv31DAbjkw)
- [Beyond Masked Sparsity: SNACK Enables Truly Sparse Neural Networks on GPU](https://openreview.net/forum?id=hoB9d0ONXQ)
- [SCHTs: A Semi-Structured Dynamic Sparse Training Framework for Hardware-Efficient Deep Learning](https://openreview.net/forum?id=k4WBIO9Tw0)

**结构化 / 深度 / 层剪枝** (12)

- [Beyond Adjacent Layers: Graph-Guided Layer Fusion for Compressing Large Language Models](https://openreview.net/forum?id=VvbFs1vt1f) ◆
- [On the Efficiency of Structured Pruning in Small Language Model Pretraining](https://openreview.net/forum?id=DMQt7OrYIm)
- [CORP: Closed-Form One-shot Representation-Preserving Structured Pruning for Transformers](https://openreview.net/forum?id=echydG0ikq)
- [Generation-Drift-Guided Block Pruning for Large Language Models](https://openreview.net/forum?id=UqSplWfSWJ)
- [LoopPrune: Evolutionary Module Selection with Iterative Execution for Efficient Large Language Model Compression](https://openreview.net/forum?id=KSdT4wLb1i)
- [POP: Online Structural Pruning Enables Efficient Inference of Large Foundation Models](https://openreview.net/forum?id=E5kkSzO2hf)
- [Ghosted Layers: Unconstrained Activation Alignment for Recovering Layer-Pruned LLMs](https://openreview.net/forum?id=QdursVtog1) ◆
- [SliMOO: Interpretable Multi-Objective Evolutionary Search for LLM Depth Pruning](https://openreview.net/forum?id=KkPVejhpML) ◆
- [Dense Structural Compression of Transformers via Gauge-Correct Channel Removal](https://openreview.net/forum?id=qq8R6cSNpW)
- [Measuring Layer-wise Intrinsic Dimensionality of FFNs in LLMs via PCA](https://openreview.net/forum?id=UpWBgsC6IR) ◆
- [SKIM: Pruning Large Language Model Agents via Selective Knowledge Informed Masking](https://openreview.net/forum?id=QLGlAPvyfZ)
- [Contrastive Retrieval Heads for Improved Attention-Based Reranking](https://openreview.net/forum?id=el3L9KxeOE)

**低秩 / 字典 / 分解** (11)

- [DictLLM: Post-training Compression of Large Language Model with Dictionary Kernels](https://openreview.net/forum?id=d0p33Top6I)
- [T-ReX: Learning Tile-Reuse Indexes for Structured Model Compression](https://openreview.net/forum?id=WPzHvuYvOo)
- [Taking Low-Rank LLM Compression a Step Further: A Global Perspective with Fused Inference](https://openreview.net/forum?id=IdTyUsG3dN)
- [COMPOT: Calibration-Optimized Matrix Procrustes Orthogonalization for Transformers Compression](https://openreview.net/forum?id=eOWznbUyhS)
- [LSVD: Loss-Aware Low-Rank Approximation for Efficient Low-Precision Vision-Language Models](https://openreview.net/forum?id=M4tqmEOVbT)
- [Efficient LLM Adaptation with Forward-Only Passes](https://openreview.net/forum?id=ux9eaZ3bxm)
- [Sparsely Wired Mortal LLM Inference](https://openreview.net/forum?id=ejeR3w4yxG)
- [DyRA: Dynamic Residual Approximation for Efficient Matrix Multiplication in DNNs](https://openreview.net/forum?id=0lCatrrRNf)
- [ROCKET: Rapid Optimization via Calibration-guided Knapsack-Enhanced Truncation for Efficient Model Compression](https://openreview.net/forum?id=BiaBywmZp3)
- [GeoPair: Geometry-Preserving Cross-Layer Factorization for Training-Free Transformer Compression](https://openreview.net/forum?id=aT3fx6NjSJ)
- [Predictive Geometry of Hidden Trajectories in Transformers](https://openreview.net/forum?id=2abHWd81WV)

**激活 / 上下文稀疏** (3)

- [SVDP: Training-Free Contextual Sparsity Predictors for Fast LLM Inference](https://openreview.net/forum?id=em7XpU5sBc)
- [NorSA: Accelerating LLM Decoding via Normalized Sparse Activation](https://openreview.net/forum?id=DvzLG9N5Dx)
- [Bug or Feature²: Weight Drift and Activation Sparsity](https://openreview.net/forum?id=o1pategtiw)

**面向压缩的蒸馏** (6)

- [WASD: Wasserstein-based Knowledge Distillation for Large Language Models](https://openreview.net/forum?id=FGlwR3s9v3) ◆
- [HEED: Density-Weighted Residual Alignment for Hybrid Vision-Language Model Distillation](https://openreview.net/forum?id=gNV0DzH5iz)
- [Pruning and Distilling Mixture-of-Experts into Dense Language Models](https://openreview.net/forum?id=hmvlyb1yQu) ◆
- [μLM: Rethinking Sub-100M Language Models through Memory-First Design](https://openreview.net/forum?id=yochffTF7t)
- [MobileWan: Closing the Quality Gap for Mobile Video Diffusion](https://openreview.net/forum?id=WL3m8Uy2Gb) ◆
- [Transfer Entropy as a Measure of Information Flow in VLMs and LLMs](https://openreview.net/forum?id=Z3QSYA86Ix)


### MoE 压缩与 offload（MoE 簇的子集）

**专家剪枝 / 合并 / offload** (8)

- [Towards Principled Fine-Grained MoE Expert Pruning via Pseudo-Boolean Approximation](https://openreview.net/forum?id=3mjFgM0ciF)
- [FlexMoE: Learning One-for-All Multi-Budget Expert Pruning for Flexible MoE Deployment](https://openreview.net/forum?id=dTCZtqedSq)
- [Modality-Aware Expert Pruning for MoE-Based Multimodal Large Language Models](https://openreview.net/forum?id=ycGTW508pr)
- [LightMoE: Reducing Mixture-of-Experts Redundancy through Expert Replacing](https://openreview.net/forum?id=2khLPBzsDi) ◆
- [CECAR: Cache & Expert Co-Aware Routing Accelerates On-Device Inference of MoE LLMs](https://openreview.net/forum?id=UBnFBfqZgu)
- [MoE-SpAc: Efficient MoE Inference Based on Speculative Activation Utility in Heterogeneous Edge Scenarios](https://openreview.net/forum?id=PzDCaziC8F)
- [Dynamic Expert Sharing: Decoupling Memory from Parallelism in Mixture-of-Experts Diffusion LLMs](https://openreview.net/forum?id=5jLBdUevsd)
- [dMoE: dLLMs with Learnable Block Experts](https://openreview.net/forum?id=OMfRyEM1p5)


### 量化/KV 之外的 diffusion 模型加速（radar 的 `diffusion` 桶；分类器覆盖不全）

**判为相关：DiT feature caching、稀疏注意力、token 削减** (21)

- [IdealCache: Rethinking Cache Scheduling in Diffusion Transformers via Ideal Trajectories](https://openreview.net/forum?id=3jq55sxmcq) *(visual-gen)*
- [FreqCa: Accelerating Image generation and Editing via Frequency-Aware Caching](https://openreview.net/forum?id=xRAhPVJ1wk) *(visual-gen)*
- [FADE: Fractional Anomalous Dynamics Extrapolation for Training-Free Diffusion Transformers Acceleration](https://openreview.net/forum?id=mM9yiKjZ8m) *(visual-gen)*
- [CuBic: Curvature-Driven Dynamic Inference Caching for Fast, High-Fidelity Flow Matching](https://openreview.net/forum?id=ome95BvF3y) *(visual-gen)*
- [Tikhonov-Stabilized Bezier Representation Forecasting for Training-free Diffusion Acceleration](https://openreview.net/forum?id=6cYL3DrquA) *(visual-gen)*
- [CoDMD: Copula-aware Distribution Matching Distillation for Fast Video Generation](https://openreview.net/forum?id=AtixmYM4CB) *(visual-gen)*
- [SpargeAttention2: Trainable Sparse Attention via Hybrid Top-k+Top-p Masking and Distillation Fine-Tuning](https://openreview.net/forum?id=CHKbRr1YwB) *(visual-gen)*
- [SLA2: Sparse-Linear Attention with Learnable Routing and Quantization-aware Training](https://openreview.net/forum?id=mTASL9d9xh) *(visual-gen)*
- [Parameterized Stripe Attention for Efficient Video Generation](https://openreview.net/forum?id=rJkErQ4C6o) *(visual-gen)*
- [PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers](https://openreview.net/forum?id=eBE11Hq3CA) *(visual-gen)*
- [iCATS: Fast Video Generation via Interaction-Aware Sparse Attention and Timestep-Adaptive Sparsity](https://openreview.net/forum?id=PtTQa5xo9Q) *(visual-gen)*
- [HyperVAttention: Efficient Sparse Attention with Spatio-Temporal Clustering for Video Diffusion](https://openreview.net/forum?id=NlRG5IrLFS) *(visual-gen)*
- [MonarchRT: Efficient Attention for Real-Time Video Generation](https://openreview.net/forum?id=uq5wy9i8fB) *(visual-gen)*
- [AsymHP: Load-Balanced Sparse Attention for Video Diffusion Transformers](https://openreview.net/forum?id=XyeAckrYOC) *(visual-gen)*
- [Attend Locally, Remember Linearly: Linear Attention as Cross-Frame Memory for Autoregressive Video Diffusion](https://openreview.net/forum?id=BScHl5MZ8h) *(visual-gen)*
- [Which Tokens to Merge? Diffusion Dynamics for Efficient Image Generation](https://openreview.net/forum?id=cDWOMIJrbJ) *(visual-gen)*
- [LIPAR: Latent Inter-Frame Pruning with Attention Recovery](https://openreview.net/forum?id=rREHWFZNpH) *(visual-gen)*
- [Dynamic Video Generation: Shaping Video Generation Across Time and Space](https://openreview.net/forum?id=XFSYmKLhpv) *(visual-gen)*
- [DC-DiT: Adaptive Compute and Elastic Inference for Visual Generation via Dynamic Chunking](https://openreview.net/forum?id=ue644x6zvR) *(visual-gen)*
- [AsymPipe: Accelerating Large-scale DiTs Image Editing via Asymmetry-Aware Pipeline Parallelism](https://openreview.net/forum?id=zvdQTz8byr) *(visual-gen)*
- [Accelerated Image Editing via Consistency-Aware Source Token Pruning](https://openreview.net/forum?id=mrTRzrrt4V) *(visual-gen)*

**分类器判为不相关，为完整起见列出** (7)

- [Importance-Aware Pruning for Diffusion Models](https://openreview.net/forum?id=T8T0WvMWpg) *(visual-gen)*
- [PARE: Pruning and Adaptive Routing for Efficient Video Generation](https://openreview.net/forum?id=WSWLqEZjZV) *(visual-gen)*
- [ManifoldCache: Training-Free Diffusion Acceleration via Constraint Manifold Caching](https://openreview.net/forum?id=IfSl3ULbla) *(visual-gen)*
- [Cache the Future: Training-Free Self-Revision for Diffusion Transformer Acceleration](https://openreview.net/forum?id=r6WJ2zUzRI) *(visual-gen)*
- [SARA: Step-Adaptive Rank Adjustment for Diffusion Inference Acceleration](https://openreview.net/forum?id=cRkKhecFAQ) *(visual-gen)*
- [DynamicRad: Content-Adaptive Sparse Attention for Long Video Diffusion](https://openreview.net/forum?id=joj70kq2fc) *(visual-gen)*
- [GeoSPRINT: Geometric Redundancy-Aware Step Pruning for Inference in Diffusion Trajectories](https://openreview.net/forum?id=qj6phkQ9Bx) *(visual-gen)*

