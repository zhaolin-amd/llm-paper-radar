# MixKVQ 中文翻译

> 中文翻译（全文，依 CC-BY 4.0 许可翻译；原文 https://arxiv.org/abs/2512.19206v1）

**MixKVQ：面向长上下文推理的 Query-Aware 混合精度 KV Cache 量化**

Tao Zhang（华南理工大学）、Ziqian Zeng（华南理工大学，通讯作者）、Hao Peng（北京航空航天大学）、Huiping Zhuang（华南理工大学）、Cen Chen（华南理工大学；琶洲实验室）

通讯邮箱：zqzeng@scut.edu.cn

arXiv:2512.19206v1 [cs.LG]，2025 年 12 月 22 日

## 摘要

长链式思维（Chain-of-Thought, CoT）推理显著提升了大语言模型（LLM）的能力，但这一进步伴随着庞大的 Key-Value（KV）cache 所带来的巨大显存与延迟开销。KV cache 量化是一种很有前景的压缩技术，然而现有的低比特量化方法在复杂推理任务上往往出现严重的性能退化。固定精度量化难以处理 key cache 中的 outlier channel，而现有的混合精度策略又无法准确识别哪些成分需要高精度表示。我们发现，一个有效的低比特 KV cache 量化策略必须同时考虑两个因素：key channel 自身的量化难度，以及它与 query 的相关性。基于这一洞察，我们提出 MixKVQ，一种新颖的即插即用方法：它引入一种轻量的、query-aware 的算法来识别并保留需要更高精度的关键 key channel，同时对 value cache 采用 per-token 量化。在复杂推理数据集上的实验表明，我们的方法显著优于现有低比特方法，在大幅降低显存占用的同时取得了与全精度基线相当的性能。

## 1 引言

![图 1：不同 2-bit KV cache 量化方法在复杂推理任务上的表现。Reasoning score 为 AIME 2024-2025、MATH 500、GPQA 和 LiveCodeBench 上平均准确率。](images/fig1.png)

**图 1：** 不同 2-bit KV cache 量化方法在复杂推理任务上的表现。Reasoning score 是 AIME 2024-2025、MATH 500、GPQA 和 LiveCodeBench 的平均准确率。

近期的一批开创性大语言模型，如 OpenAI-o1（OpenAI, 2024）、DeepSeek-R1（DeepSeek-AI 等, 2025）和 Gemini 2.5 Pro（Reid 等, 2024），通过生成长链式思维（CoT）展现出了卓越的推理能力。为了取得更优的性能，这些模型被训练为可生成多达 128K 个 token，其中包含来自不同视角的多条复杂推理链。然而，LLM 推理的自回归特性带来了巨大的显存开销，其根源在于不断增长的 Key-Value（KV）cache 的存储需求（Pope 等, 2023）。由于 token 是逐个生成的，LLM 必须在显存中保留此前所有的 key 和 value 激活，以计算 attention score。因此，KV cache 的显存占用随序列长度线性增长。例如，一个 32B 的 Qwen2.5 模型（Yang 等, 2024），在 batch size 为 64、序列长度为 32,768 个 token（含 prefill 和 decode）时，需要约 512 GB 的 GPU 显存，是存储模型权重所需显存的 8.59 倍。此外，attention 机制在每个解码步都必须反复访问这个不断膨胀的 KV cache，造成显著的显存带宽压力。这种反复的数据搬运导致带宽饱和，形成关键的 memory-bound 瓶颈（Yu 等, 2022; Yuan 等, 2024），严重制约了推理吞吐。

近来，KV cache 量化成为一种很有前景的解决方案。它将 cache 从高精度浮点格式转换为低比特整数表示。其中，Key 按 channel、Value 按 token 的非对称量化，因其精度高、无需调参而备受关注（Liu 等, 2024; Hooper 等, 2024; Liu 等, 2025a）。

然而，如图 1 所示，当比特宽度被压到 2-bit 这样的极端水平时，现有量化方法在复杂推理任务上会出现断崖式退化。其失败源于以下主要局限。第一，固定精度方法（Hooper 等, 2024; Liu 等, 2024; Duanmu 等, 2024; Su 等, 2025a）对整个 KV cache 使用统一的比特宽度，无法容纳带有极端 outlier 的 channel，从而导致显著的精度下降。第二，现有混合精度方法（Li 等, 2025; Chen 等, 2024; Liu 等, 2025b）通常依据 key 或 value cache 的量化误差来分配比特宽度。在严格的显存约束下，这类启发式方法把更高的比特宽度分配给量化误差更大的 KV cache 片段，却对误差较小的片段过度压缩。然而，这些低误差片段可能依然需要更高的精度，从而在复杂推理任务上造成显著退化。

KV cache 量化的目标是双重的：既要大幅降低显存占用，又不能损害 attention 计算的保真度。然而，现有方法往往把最小化 key 和 value cache 的量化误差当作保真度的直接代理指标。这种策略是有缺陷的，因为它可能把更高的比特宽度分给数值误差很大、但对 attention 计算影响微乎其微的 key channel。这种错配对 attention 保真度几乎没有提升，却低效地消耗了有限的比特预算。我们的分析表明，一个激活幅值很大的 key channel，如果其对应的 query 激活很小，则未必有影响力。保留这样的 channel 收益递减，是对有限比特预算的低效利用。因此，一个有效的量化策略必须同时考虑两个因素：channel 自身的量化难度，以及它与 query 的相关性。

基于这一洞察，我们提出 MixKVQ，一种新颖的即插即用方法，它引入一种轻量的、混合式的 query-aware 启发式来识别并以更高精度保留关键 channel。该启发式通过把 channel 自身的量化难度与其和 query 的相关性相结合，动态估计量化每个 key channel 对保真度的潜在影响。估计影响较大的 channel 将以更高精度保留。MixKVQ 对 key cache 做 per-channel 混合精度量化，对 value cache 做 per-token 量化。为评估方法的有效性，我们在多种模型上开展实验，包括 Llama-3.1（Dubey 等, 2024）和 Qwen2.5（Yang 等, 2024）系列。与此前的量化方法相比，如图 1 所示，我们的方法在数学推理任务（MAA, 2024; MAA, 2025; Lightman 等, 2024; Rein 等, 2024）上，于不同平均比特宽度下均可取得更优性能。我们的贡献总结如下：

- 我们发现，要实现有效的低比特 KV cache 量化，分配给某个 key channel 的精度必须由两个因素共同决定：其自身的量化难度，以及其与 query 的动态相关性。
- 基于这一洞察，我们提出 MixKVQ，一种面向极低比特 KV cache 量化的新型即插即用方法。MixKVQ 对 key cache 做 per-channel 混合精度量化，对 value cache 做 per-token 量化。
- 在数学推理 benchmark 上的实验表明，MixKVQ 在各种压缩率下均一致优于现有方法，取得与全精度基线相当的性能。

## 2 相关工作

**KV cache 量化。** 近期 KV cache 量化的进展集中于低比特压缩和对不对称性（asymmetry）敏感的优化。代表性技术包括：用于处理 outlier 的基于旋转的变换（Ashkboos 等, 2024; Su 等, 2025b; Duanmu 等, 2024）、无需调参的非对称比特分配（Liu 等, 2024; Su 等, 2025a; Qian 等, 2025），以及混合精度自适应（Li 等, 2025; Hooper 等, 2024）。然而，现有量化方法大多是针对非推理任务提出的。直观上，在推理场景下 KV cache 量化可能风险更大，因为推理模型通常产生很长的链式思维（CoT）输出（Wei 等, 2022），更容易让量化误差沿序列累积。

**KV cache 淘汰（eviction）。** 研究者还提出了其他若干 KV cache 压缩技术。其中一类是 KV cache 淘汰方法（Xiao 等, 2024; Zhang 等, 2023; Han 等, 2024; Cai 等, 2024; Wan 等, 2025; Feng 等, 2025; Tian 等, 2025; Qin 等, 2025），通过保留关键 KV 条目并丢弃非必要条目来提升模型推理时的计算效率。然而，淘汰操作会造成不可逆的信息损失，并且部分方法依赖预先定义的策略，难以充分刻画 attention 机制的动态特性。

**KV cache 管理。** 另一类策略是 KV cache 管理，这是一种通过改善显存利用率来加速 LLM 推理的优化技术。KV cache 管理方法主要包括 prefilling-decoding 解耦（Qin 等, 2024）、低秩分解（Chang 等, 2024; Zhang 等, 2024; Saxena 等, 2024; Chang 等, 2025）、offloading（Lee 等, 2024b; Ren 等, 2025）、prefetching（Yüzügüler 等, 2025; Dong 等, 2025）以及检索（Tang 等, 2024; Di 等, 2025）。值得指出的是，我们这种细粒度的数值压缩与上述方法是正交的。例如，它可以与低秩方法的结构化压缩结合，或者应用于检索系统所管理的活跃页面之内，以优化数据表示。

## 3 预备知识

### 3.1 Transformer 与 KV Cache

Transformer 层的核心是 self-attention 机制。第 $`l`$ 层中 query 向量 $`\mathbf{Q}_{i}^{l}`$ 的输出 $`\mathbf{o}_{i}^{l}`$ ，是通过对一串 key 与 value 向量做 attention 计算得到的：

```math
\mathbf{a}_{i}^{l}=\text{softmax}\left(\frac{\mathbf{Q}_{i}^{l}(\mathbf{K}^{l})^{\top}}{\sqrt{D}}\right),\quad\mathbf{o}_{i}^{l}=\mathbf{a}_{i}^{l}\mathbf{V}^{l},\qquad(1)
```

其中 $`D`$ 为模型隐层维度， $`\mathbf{a}_{i}^{l}`$ 表示第 $`l`$ 层中第 $`i`$ 个 token 的 attention 权重向量。在自回归生成过程中，矩阵 $`\mathbf{K}^{l}`$ 和 $`\mathbf{V}^{l}`$ 包含此前所有时间步的 key 和 value 向量。为避免代价高昂的重复计算，这些矩阵被存放在 KV cache 中，其大小随序列长度线性增长。

### 3.2 KV Cache 量化

KV cache 的显存占用可能成为推理瓶颈。量化通过以低比特格式存储 cache 来缓解这一问题。我们采用 $`B`$ 比特非对称量化方案，用反量化后的表示 $`\tilde{\mathbf{X}}`$ 来近似张量 $`\mathbf{X}`$ ：

```math
Q(\mathbf{X})=\text{round}\left(\frac{\mathbf{X}-\mathbf{z}}{\mathbf{s}}\right),\qquad(2)
```

```math
\tilde{\mathbf{X}}=Q(\mathbf{X})\cdot\mathbf{s}+\mathbf{z}.\qquad(3)
```

其中参数为零点 $`\mathbf{z}=\min(\mathbf{X})`$ 和缩放因子 $`\mathbf{s}=(\max(\mathbf{X})-\min(\mathbf{X}))/(2^{B}-1)`$ 。缩放因子 $`\mathbf{s}`$ 由张量的动态范围决定，可直接作为其量化敏感度的代理。较大的 $`s`$ 意味着更宽的数值分布被压缩进 $`2^{B}`$ 个离散电平，粒度更粗。具体而言，式 (2) 中的舍入操作会对每个 $`x_{i}\in\mathbf{X}`$ 引入量化误差 $`|x_{i}-\tilde{x}_{i}|`$ 。该误差在数学上有界： $`|x_{i}-\tilde{x}_{i}|\leq s/2`$ （证明见附录 A）。单个 outlier 就可能抬高 $`s`$ ，显著增大这一误差上界，并使其余所有元素的近似质量下降。

## 4 方法

![图 2：Qwen-2.5-14B-Instruct 模型 key 和 value cache 的绝对量化误差。](images/fig2.png)

**图 2：** Qwen-2.5-14B-Instruct 模型 key 和 value cache 的绝对量化误差（上：layer 0 head 2 的 Key Cache；下：layer 0 head 2 的 Value Cache；横轴为 Sequence Position，纵轴为 Head Dimension）。

在长上下文或 batch 推理中，显存和速度的主要瓶颈来自 KV cache 的存储与加载（Yuan 等, 2024）。缓解这一问题的有效途径是减少 KV cache 占用的总字节数，具体手段即量化。然而，现有量化方法在被压到极端比特宽度时，会在复杂推理任务上出现断崖式退化，详见第 4.1 节。为此，我们提出 MixKVQ，一种引入轻量的、混合式 query-aware 启发式以更高精度保留关键 channel 的新方法，详见第 4.2 节。

**表 1：** 低比特 KV cache 量化造成的误差累积可能导致数学推理任务中的错误回答。

问题：设 $`\triangle ABC`$ 的外心为 $`O`$ ，内心为 $`I`$ ，满足 $`\overline{IA}\perp\overline{OI}`$ ，外接圆半径为 $`13`$ ，内切圆半径为 $`6`$ 。求 $`AB\cdot AC`$ 。

下表中，KIVI-4bit 一行里的 $`(40/13)y`$ 在原文中以绿色高亮（该步推导无误），KIVI-2bit 与 KVTuner 中的 $`(30/13)y`$ 以红色高亮（出现错误）。

| 方法 | 模型输出（节选） |
|---|---|
| BF16 | Given triangle $`\triangle ABC`$ with circumcenter $`O`$ and incenter $`I`$, where $`\overline{IA}\perp\overline{OI}`$, circumradius $`R=13`$, and inradius $`r=6`$. We need to find $`AB\cdot AC`$. $`\cdots`$ Thus, the product $`AB\cdot AC`$ is $`468`$. |
| MixKVQ | Given triangle $`\triangle ABC`$ with circumcenter $`O`$ and incenter $`I`$, where $`\overline{IA}\perp\overline{OI}`$, circumradius $`R=13`$, and inradius $`r=6`$. We need to find $`AB\cdot AC`$. $`\cdots`$ Thus, the product $`AB\cdot AC`$ is $`468`$. |
| KIVI-4bit | Given triangle $`\triangle ABC`$ with circumcenter $`O`$ and incenter $`I`$, where $`\overline{IA}\perp\overline{OI}`$, circumradius $`13`$, and inradius $`6`$. We need to find $`AB\cdot AC`$. $`\cdots`$ So, $`480=x^{2}-2y-(14/13)y=x^{2}-(2+14/13)y=x^{2}-`$ **$`(40/13)y`$**（绿色）. $`\cdots`$ Thus, the product $`AB\cdot AC`$ is $`468`$. |
| KIVI-2bit | Given triangle $`\triangle ABC`$ with circumcenter $`O`$ and incenter $`I`$, where $`\overline{IA}\perp\overline{OI}`$, circumradius $`R=13`$, and inradius $`r=6`$. We need to find the product $`AB\cdot AC`$. $`\cdots`$ So, $`480=x^{2}-2y-(14/13)y=x^{2}-(2+14/13)y=x^{2}-`$ **$`(30/13)y`$**（红色）. $`\cdots`$ Thus, the product $`AB\cdot AC`$ is $`429`$. |
| KVTuner | Given triangle $`\triangle ABC`$ with circumcenter $`O`$ and incenter $`I`$, where $`\overline{IA}\perp\overline{OI}`$, circumradius $`R=13`$, and inradius $`r=6`$. We need to find the product $`AB\cdot AC`$. $`\cdots`$ So, $`x^{2}-(2+14/13)y=480`$. Which is $`x^{2}-`$ **$`(30/13)y`$**（红色） $`=480`$. $`\cdots`$ Thus, the product $`AB\cdot AC`$ is $`429`$. |

**表 2：** 不同配置下模拟 KV cache 量化的结果。所有量化方法均采用 2-bit 精度。

| Model | Method | WikiText2 PPL ↓ | C4 PPL ↓ |
|---|---|---|---|
| Qwen2.5-7B-Instruct | BF16 | 6.46 | 2.51 |
| | KIVI-KV4 | 6.75 | 2.74 |
| | KIVI-K4V2 | 6.81 | 2.77 |
| | KIVI-K2V4 | 8.13 | 3.15 |
| | KIVI-KV2 | 8.87 | 3.24 |

### 4.1 量化误差分析

在自回归 LLM 中，KV cache 量化误差会沿两个维度累积：模型深度（逐层）和序列长度（逐 token）。虽然单个 token 或单层的量化误差可能微不足道，但它在数千个 token 上的累积效应可能相当可观（Li 等, 2025）。这会导致 token 翻转（token flipping）和级联式生成错误等现象，与模型权重量化中的问题类似（Lee 等, 2024a）。如表 1 所示，这种误差累积在数学推理任务中尤其有害：一个关键数值的损坏就可能使整条逻辑链失效，白白浪费大量计算资源。

**Key cache 通常更重要。** 图 2 可视化了 Qwen-2.5-14B-Instruct 模型（layer 0, head 2）key 和 value cache 在 2-bit 下的绝对量化误差。值得注意的是，key cache 中某些 channel 的量化误差明显更大；相比之下，value cache 的误差分布更均匀，没有明显的 outlier。如表 2 所示，我们的实验结果证实，为 key cache 保留更高精度对维持模型性能更为关键。这一发现与先前工作一致（Liu 等, 2024; Adnan 等, 2024; Li 等, 2025）。因此，核心挑战在于为 key cache 设计一种精度分配策略，使其在受限的显存预算下最小化 attention score 的损失。

![图 3：Qwen-2.5-14B-Instruct 上 Key channel 属性分析。](images/fig3.png)

**图 3：** Qwen-2.5-14B-Instruct 上 Key channel 属性分析。（a）layer 0 中 Query 幅值（ $`\mathcal{I}`$ ）与 Key scale（ $`\mathcal{S}`$ ）的散点图。这里 $`\mathcal{I}`$ 表示 Query 向量的平均激活强度，反映了每个 channel 对 attention score 的贡献。传统方法会因为 $`\mathcal{S}`$ 值大而给 $`\mathcal{S}`$ 高但 $`\mathcal{I}`$ 低的 channel（原文称“蓝点”，实际图中为红色圆点，图例为 "Low $`\mathcal{I}`$ and High $`\mathcal{S}`$"）分配高比特宽度，然而这些 channel 实际上对保持 attention score 计算的保真度并不关键。（b）Head 4 的 channel 统计。与密集聚集、区分能力有限的 Key scale（ $`\mathcal{S}`$ ）相比，综合 salience score（ $`\mathcal{A}=\mathcal{I}\cdot\mathcal{S}`$ ）能有效分离出需要高精度保留的关键 channel。柱的颜色表示自适应精度等级：绿色（BF16）、橙色（INT4）、灰色（INT2）。

**固定精度方法难以应对 outlier。** 现有固定精度方法（Liu 等, 2024; Hooper 等, 2024; Duanmu 等, 2024）在 2-bit 这样的低比特宽度下表现较差。如图 2 所示，虽然这些方法能较好地压缩 value cache，但它们难以处理含有显著 outlier 的 key cache channel。这会导致很大的量化误差，并在推理任务上造成严重失败。

**现有混合精度方法的比特宽度分配并非最优。** 现有的 layer-wise 与 channel-wise 方法（Li 等, 2025; Chen 等, 2024; Liu 等, 2025b）在比特宽度分配上存在缺陷。Layer-wise 方法由于其静态特性，容易对敏感层做过激的量化（见附录 B）。Channel-wise 启发式则把更高的比特宽度分配给 scale 更大的 Key channel。然而，图 3(a) 表明，Query 激活的幅值与 Key scale 之间几乎没有相关性，其 Pearson 相关系数仅为 0.16。由于高 Query 激活意味着对保持 attention 保真度更重要，仅依赖缩放因子的方法可能会以更高精度保留那些（图中红点所示）实际上对准确计算 attention score 并不关键的 Key channel。此外，图 3(b) 凸显了仅靠 scale 的区分能力有限： $`\mathcal{S}`$ 的分布高度集中，Head 0 中 80% 的值聚集在狭窄的区间 $`[2.80, 4.46]`$ 内，很难区分真正关键的 channel。综上，这些观察表明仅凭 $`\mathcal{S}`$ 不足以识别 salient channel。

KV cache 量化的目标，是在降低 KV cache 显存占用的同时保持 attention 计算的保真度。我们的分析认为，激活幅值很大的 key channel，如果其对应的 query 激活很小，则**未必**关键。保留这样的 channel 收益递减，是对有限比特预算的低效利用。这促使我们需要一个融入 Query 信息的、信息量更大的度量，以实现有效的精度分配，在低比特场景下尤其如此。

![图 4：MixKVQ 工作流程。](images/fig4.png)

**图 4：** MixKVQ 的工作流程。Key 和 Value 分别进行 per-channel 和 per-token 量化，并由大小为 $`R`$ 的全精度 buffer 管理。对于 Key cache，salience score $`\mathcal{A}_{d}`$ 在窗口内每 $`R`$ 个 token 更新一次，而 Value cache 采用统一的 2-bit 量化。

### 4.2 MixKVQ

基于这一洞察，我们提出 MixKVQ，一种引入轻量 query-aware 启发式来识别并以更高精度保留关键 channel 的新方法。鉴于 value cache 可以被充分压缩，主要目标是减轻 attention score 中引入的量化误差。

令 $`\mathbf{Q}\in\mathbb{R}^{L_{q}\times D}`$ 和 $`\mathbf{K}\in\mathbb{R}^{L_{k}\times D}`$ 分别表示 query 和 key 矩阵，其中 $`D`$ 为隐层维度。当 $`\mathbf{K}`$ 被量化为 $`\tilde{\mathbf{K}}`$ 时，softmax 之前的 attention score 中的误差记为 $`\mathbf{E}_{attn}`$ ，定义为：

```math
\mathbf{E}_{attn}=\mathbf{Q}(\mathbf{K}-\tilde{\mathbf{K}})^{T}.\qquad(4)
```

考虑第 $`i`$ 个 query token 与第 $`j`$ 个 key token 的误差项，记为 $`E_{i,j}`$ 。令 $`\epsilon_{j,d}=\mathbf{K}_{j,d}-\tilde{\mathbf{K}}_{j,d}`$ 表示 token $`j`$ 、channel $`d`$ 上 key 的量化噪声。logit 误差 $`E_{i,j}`$ 是各 channel 维度上误差贡献的累加：

```math
E_{i,j}=\sum_{d=1}^{D}\mathbf{Q}_{i,d}\cdot\epsilon_{j,d}.\qquad(5)
```

为了最小化对 attention 机制的影响，我们希望识别并保留误差贡献期望幅值 $`\mathbb{E}[|\mathbf{Q}_{i,d}\cdot\epsilon_{j,d}|]`$ 最高的 channel。我们将该期望近似为二者各自期望幅值的乘积： $`\mathbb{E}[|\mathbf{Q}_{i,d}|]\cdot\mathbb{E}[|\epsilon_{j,d}|]`$ 。我们通过一个启发式度量——Salience Score（ $`\mathcal{A}_{d}`$ ）——来实现这一点，它由两个低成本统计量导出：

**Importance Score（ $`\mathcal{I}_{d}`$ ）：** 我们用 query channel $`d`$ 在序列长度 $`L_{q}`$ 上的平均绝对幅值来估计 $`\mathbb{E}[|\mathbf{Q}_{i,d}|]`$ ：

```math
\mathcal{I}_{d}=\frac{1}{L_{q}}\sum_{i=1}^{L_{q}}|\mathbf{Q}_{i,d}|.\qquad(6)
```

**Sensitivity Score（ $`\mathcal{S}_{d}`$ ）：** 对于比特宽度为 $`B`$ 的均匀量化器，量化误差 $`\epsilon_{j,d}`$ 以缩放因子的一半为界（即 $`|\epsilon_{j,d}|\leq\frac{\mathcal{S}_{d}}{2}`$ ）。因此，我们用 channel $`d`$ 的缩放因子 $`\mathcal{S}_{d}`$ 来估计 $`\mathbb{E}[|\epsilon_{j,d}|]`$ ：

```math
\mathcal{S}_{d}=\frac{\max(\mathbf{k}_{d})-\min(\mathbf{k}_{d})}{2^{B}-1},\qquad(7)
```

其中 $`\mathbf{k}_{d}`$ 表示 channel $`d`$ 在当前各 token 上的 key 值向量。

最后，Salience Score $`\mathcal{A}_{d}`$ 定义为上述两部分的乘积：

```math
\mathcal{A}_{d}=\mathcal{I}_{d}\cdot\mathcal{S}_{d}.\qquad(8)
```

$`\mathcal{A}_{d}`$ 高的 channel 被认为是关键 channel，因为它们既与 query 高度相关，又具有较高的量化敏感度，因而值得以更高精度保留。

我们设计了一个三档混合精度策略。已有研究表明，4-bit 量化在模型性能和显存占用之间有良好的折中（Liu 等, 2024; Lin 等, 2025; Liu 等, 2025a），我们则进一步依据 channel 的 salience 分配比特宽度来优化这一平衡。为了保证生成质量，最关键的 channel 以全精度（BF16）保留。同时，为了最大化压缩，我们把中等关键的 channel 量化为 UINT4，并把非关键的 channel 激进地压缩为 UINT2。形式化地，我们引入两个阈值 $`\tau_{\text{BF16}}`$ 和 $`\tau_{\text{UINT4}}`$ ，作用于 salience score $`\mathcal{A}_{d}`$ ：

- 高精度（BF16）： $`\mathcal{A}_{d}>\tau_{\text{BF16}}`$ 的 channel 被判定为高度关键，以 BF16 保留。
- 中精度（UINT4）：满足 $`\tau_{\text{UINT4}}\lt\mathcal{A}_{d}\leq\tau_{\text{BF16}}`$ 的 channel 被视为中等关键，量化为 UINT4。（原文该条因排版错误出现截断，此处依据上下文补全。）
- 低精度（UINT2）： $`\mathcal{A}_{d}\leq\tau_{\text{UINT4}}`$ 的 channel 被视为非关键，压缩为 UINT2。

阈值的确定过程详见附录 C。

MixKVQ 的整体工作流程如图 4 所示。我们对 Key cache 采用 per-channel 量化，对 Value cache 采用 per-token 量化。一个大小为 $`R`$ 的 buffer 以全精度存放 token，直到 buffer 被填满，随后再对其进行 group 量化。对于 Key cache，参数 $`\mathcal{I}_{d}`$ 与 $`\mathcal{S}_{d}`$ 会周期性更新（每 $`R`$ 个 token）。更新时， $`\mathcal{I}_{d}`$ 由当前窗口内 Query 激活的绝对幅值取平均得到。相反，Value cache 采用统一的 2-bit per-token 量化。具体地，我们在附录 D 中给出了 MixKVQ 在 prefill 和 decode 阶段计算 attention 输出时的细节。

## 5 实验

**表 3：** BF16、KVquant、KIVI、KVTuner、RotateKV 与 MixKVQ 在 AIME 2024-2025、MATH 500、GPQA-Diamond 和 LiveCodeBench 数据集上的性能比较。最优结果以粗体标出（本译文表格保留数值，未还原粗体）。

| Model | Method | Bit-width | AIME 2024-2025 | MATH 500 | GPQA-Diamond | LiveCodeBench | Avg. |
|---|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Llama-8B | - | BF16 | 41.67 | 89.80 | 48.99 | 34.62 | 53.77 |
| | KIVI | KV4 | 35.00 | 86.60 | 46.46 | 28.57 | 49.16 |
| | | KV2 | 31.67 | 85.80 | 37.37 | 17.58 | 43.11 |
| | KVQuant | KV4 | 36.67 | 87.40 | 44.95 | 27.47 | 49.12 |
| | | KV2 | 0 | 4.20 | 21.72 | 12.64 | 9.64 |
| | RotateKV | KV4 | 36.67 | 88.00 | 42.93 | 30.22 | 49.45 |
| | KVTuner-C3.25 | | 30.00 | 87.80 | 46.96 | 31.32 | 49.02 |
| | MixKVQ-C2.7 | | 40.00 | 88.20 | 47.47 | 31.87 | 51.89 |
| DeepSeek-R1-Distill-Qwen-14B | - | BF16 | 61.67 | 93.60 | 58.59 | 45.05 | 64.73 |
| | KIVI | KV4 | 55.00 | 92.20 | 56.06 | 42.31 | 61.39 |
| | | KV2 | 50.00 | 87.80 | 52.53 | 31.32 | 55.41 |
| | KVQuant | KV4 | 53.33 | 90.40 | 54.58 | 41.76 | 60.02 |
| | | KV2 | 0 | 11.00 | 22.22 | 14.29 | 11.88 |
| | RotateKV | KV4 | 56.67 | 92.40 | 55.56 | 42.31 | 61.73 |
| | KVTuner-C2.90 | | 41.67 | 89.80 | 50.00 | 40.11 | 55.40 |
| | MixKVQ-C2.3 | | 60.00 | 92.40 | 56.57 | 43.41 | 63.10 |
| DeepSeek-R1-Distill-Qwen-32B | - | BF16 | 66.67 | 94.80 | 62.63 | 47.25 | 67.84 |
| | KIVI | KV4 | 58.33 | 93.40 | 59.09 | 44.51 | 63.83 |
| | | KV2 | 51.67 | 89.80 | 54.54 | 39.56 | 58.89 |
| | KVQuant | KV4 | 60.00 | 92.60 | 58.08 | 43.96 | 63.66 |
| | | KV2 | 0 | 42.80 | 30.81 | 20.33 | 23.48 |
| | RotateKV | KV4 | 61.67 | 93.40 | 60.10 | 42.86 | 64.51 |
| | KVTuner-C2.91 | | 51.67 | 91.40 | 59.60 | 41.76 | 61.11 |
| | MixKVQ-C2.3 | | 65.00 | 94.00 | 60.10 | 45.05 | 66.04 |

### 5.1 实验设置

**模型。** 我们在四个模型上评估 MixKVQ，均来自 Deepseek-R1-Distill（DeepSeek-AI 等, 2025）系列：Deepseek-R1-Distill-Qwen-14B/32B（Yang 等, 2024）和 Deepseek-R1-Distill-LLaMA-8B（Dubey 等, 2024）。所有实验均在单张 NVIDIA A800 GPU（80GB）上进行。

**任务。** 我们在四个推理 benchmark 上评估 MixKVQ：（1）用于数学推理的 AIME 2024-2025（MAA, 2024; MAA, 2025）和 MATH-500（Lightman 等, 2024）；（2）用于研究生水平科学推理的 GPQA-Diamond（Rein 等, 2024）；（3）用于代码生成的 LiveCodeBench（Jain 等, 2025），具体使用 2025 年 1 月 1 日至 2025 年 4 月 6 日的子集。

**基线。** 我们将方法与 KVquant（Hooper 等, 2024）、KIVI（Liu 等, 2024）、KVTuner（Li 等, 2025）、RotateKV（Su 等, 2025b）以及 BF16 基线进行比较。对所有推理评测，我们采用 0.6 的采样温度和 0.95 的 top-$`p`$ 。为保证公平比较，我们对所有量化方法（包括我们自己的方法）统一设定 group size $`G=32`$ 和 residual length $`R=128`$ 。

### 5.2 主要结果

表 3 给出了 MixKVQ 在 AIME 2024-2025、MATH 500、GPQA-Diamond 和 LiveCodeBench 数据集上的性能。结果表明，MixKVQ 在所有被评估模型上均一致优于现有方法。例如，在 Qwen-32B 模型上，MixKVQ 取得 66.04% 的平均准确率，与 BF16 基线的 67.84% 非常接近。相比之下，4-bit 基线 RotateKV 的平均准确率为 64.51%（下降 3.33%），而 2-bit 基线 KIVI 降至 58.89%（显著下降 8.95%）。这说明 MixKVQ 能够有效缓解通常会损害推理能力的量化误差。

**表 4：** BF16、KVQuant、KIVI、SKVQ、RotateKV 与我们的 MixKVQ 在 LongBench 数据集上的性能比较。各模型组内的最优结果以粗体标出（本译文表格保留数值，未还原粗体）。

| Model | Method | Bit-width | Qasper | MultiFieldQA | QMSum | MultiNews | TREC | TriviaQA | SAMSum | LCC | RepoBench-P | Avg. ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Mistral-7B-Instruct-v0.3 | - | BF16 | 41.58 | 55.23 | 25.75 | 27.82 | 76.00 | 88.59 | 47.35 | 60.53 | 61.68 | 53.84 |
| | KVQuant | KV4 | 40.56 | 53.41 | 24.72 | 26.79 | 75.00 | 88.21 | 46.97 | 58.08 | 58.13 | 52.43 |
| | | KV2 | 37.88 | 49.27 | 22.16 | 25.89 | 70.00 | 86.53 | 45.38 | 56.42 | 55.94 | 49.94 |
| | KIVI | KV4 | 40.87 | 53.68 | 23.90 | 26.94 | 74.00 | 88.34 | 47.54 | 58.64 | 60.81 | 52.75 |
| | | KV2 | 38.56 | 50.47 | 22.48 | 26.65 | 72.00 | 87.13 | 47.18 | 57.15 | 58.29 | 51.10 |
| | SKVQ | KV4 | 40.95 | 53.36 | 22.04 | 26.57 | 76.00 | 89.32 | 47.65 | 58.85 | 56.58 | 52.37 |
| | | KV2 | 32.64 | 46.57 | 22.20 | 26.46 | 76.00 | 87.52 | 46.09 | 57.90 | 54.16 | 49.95 |
| | RotateKV | KV4 | 40.64 | 53.59 | 22.90 | 25.09 | 76.00 | 88.16 | 44.08 | 49.22 | 47.92 | 49.73 |
| | | KV2 | 16.69 | 27.71 | 18.27 | 24.88 | 42.00 | 48.08 | 22.20 | 28.40 | 31.46 | 28.85 |
| | MixKVQ C2.7 | | 41.19 | 54.52 | 26.23 | 27.66 | 76.00 | 88.59 | 46.89 | 60.44 | 61.60 | 53.68 |
| Llama-3.1-8B-Instruct | - | BF16 | 45.53 | 56.37 | 25.36 | 27.19 | 72.50 | 91.65 | 43.62 | 65.10 | 58.65 | 54.00 |
| | KVQuant | KV4 | 44.03 | 51.67 | 25.25 | 26.87 | 71.00 | 91.03 | 43.61 | 62.15 | 55.13 | 52.30 |
| | | KV2 | 36.51 | 41.85 | 22.94 | 25.82 | 65.00 | 86.27 | 41.94 | 59.88 | 50.87 | 47.90 |
| | KIVI | KV4 | 44.42 | 52.10 | 25.28 | 26.86 | 72.50 | 91.42 | 44.07 | 62.45 | 55.04 | 52.68 |
| | | KV2 | 41.02 | 45.86 | 24.57 | 26.79 | 71.50 | 91.14 | 43.41 | 60.55 | 51.64 | 50.72 |
| | SKVQ | KV4 | 44.21 | 53.96 | 25.34 | 26.79 | 72.50 | 91.14 | 42.38 | 62.44 | 54.13 | 52.54 |
| | | KV2 | 35.28 | 46.27 | 23.61 | 26.47 | 72.50 | 91.21 | 42.96 | 60.63 | 50.63 | 49.95 |
| | RotateKV | KV4 | 44.32 | 53.92 | 25.00 | 27.03 | 71.50 | 90.84 | 43.12 | 63.88 | 56.39 | 52.89 |
| | | KV2 | 10.95 | 22.64 | 17.50 | 20.37 | 21.00 | 9.84 | 8.18 | 30.29 | 29.20 | 18.89 |
| | MixKVQ C2.7 | | 45.32 | 55.40 | 25.29 | 27.20 | 72.50 | 91.78 | 43.68 | 64.96 | 57.26 | 53.71 |

（原表顶部的列分组为：Single-document QA = Qasper、MultiFieldQA；Summarization = QMSum、MultiNews；Few-shot Learning = TREC、TriviaQA、SAMSum；Code = LCC、RepoBench-P。）

![图 5：MixKVQ 与 16 bit 基线的显存占用与吞吐对比。](images/fig5.png)

**图 5：** MixKVQ 与 16 bit 基线的显存占用与吞吐量比较。

### 5.3 长上下文生成准确率

表 4 给出了 Mistral-7B 和 Llama-3.1 在 LongBench（Bai 等, 2024）上的评估。与 BF16 及有竞争力的基线相比，MixKVQ 将有效比特宽度压低至 2.70 bit，而性能退化可忽略不计。这一结果凸显了我们混合精度策略的有效性：它在模型性能的高保真度和显存效率两方面均超过了量化基线。

### 5.4 效率比较

我们使用由 ShareGPT 合成的 workload（脚注：https://sharegpt.com/）评估 MixKVQ 的运行时效率，严格遵循 vLLM 的评测设置（Kwon 等, 2023）。我们把 batch size 推至显存饱和，并在 Llama2-13B-chat 上比较 MixKVQ（residual length 为 32/128）与 FP16 基线的吞吐量和峰值显存占用。如图 5 所示，在最大显存占用相近的情况下，MixKVQ 可支持高达 $`\mathbf{2.25\times}`$ 的 batch size，并带来 $`\mathbf{2.63\times\sim 2.81\times}`$ 的吞吐提升。这些性能收益预计会随序列长度增加而进一步放大。此外，我们计划在未来工作中把 MixKVQ 集成到 vLLM 等高性能推理框架中，预期可释放出可观的额外吞吐收益。

关于超参数（group size $`G`$ 、residual length $`R`$ ）敏感性以及 query-aware 组件（ $`\mathcal{I}_{d}`$ ）贡献的消融实验见附录 E。

## 6 结论

本文提出 MixKVQ，一种无需任何调参的即插即用 KV cache 量化算法。MixKVQ 依据两个因素为 key channel 分配精度：其自身的量化难度，以及其与 query 的动态相关性。基于这一策略，MixKVQ 对 key cache 做 per-channel 混合精度量化，对 value cache 做 per-token 量化。评估表明，MixKVQ 在复杂推理任务的极端低比特宽度下取得了最优性能。

## 局限性

尽管 MixKVQ 通过超低比特量化实现了可观的 KV cache 压缩，但其在张量变换过程中的计算开销仍不可忽略，尽管我们已采取了 GPU 优化的缓解策略。这一局限提示，可通过与 vLLM 等 LLM 推理加速器更深入的集成来进一步提升运行时效率。此外，我们的研究并未涵盖所有 attention 机制；具体而言，我们排除了 Multi-Head Latent Attention（MLA），它与被广泛采用的 Group-Query Attention（GQA）差异显著。再者，我们的延迟分析主要关注 memory-bound 的生成阶段，对 prompt 处理阶段的计算瓶颈探索不足，尤其是对多个 key-value 序列进行 batch 压缩操作时的情形。

## 参考文献

参考文献列表从略，请见原文：https://arxiv.org/abs/2512.19206v1 。

## 附录 A 量化误差界的推导

本节给出第 3.2 节中提到的量化误差界的形式化推导。

回顾非对称量化与反量化操作的定义：

```math
q_{i}=\text{round}\left(\frac{x_{i}-z}{s}\right),\qquad(9)
```

```math
\tilde{x}_{i}=q_{i}\cdot s+z,\qquad(10)
```

其中 $`x_{i}\in\mathbf{X}`$ 为原始值， $`q_{i}`$ 为量化后的整数， $`\tilde{x}_{i}`$ 为反量化后的近似值， $`z`$ 为零点， $`s`$ 为缩放因子（ $`s>0`$ ）。

我们的目标是求绝对量化误差 $`|x_{i}-\tilde{x}_{i}|`$ 的上界。将 $`\tilde{x}_{i}`$ 的定义代入误差项，得到：

```math
|x_{i}-\tilde{x}_{i}|=|x_{i}-(q_{i}\cdot s+z)|.\qquad(11)
```

重排绝对值内的各项：

```math
|x_{i}-\tilde{x}_{i}|=|(x_{i}-z)-q_{i}\cdot s|.\qquad(12)
```

提取缩放因子 $`s`$ ：

```math
|x_{i}-\tilde{x}_{i}|=\left|s\cdot\left(\frac{x_{i}-z}{s}-q_{i}\right)\right|.\qquad(13)
```

由于 $`s`$ 是由动态范围导出的正标量，可将其移出绝对值：

```math
|x_{i}-\tilde{x}_{i}|=s\cdot\left|\frac{x_{i}-z}{s}-q_{i}\right|.\qquad(14)
```

令 $`y_{i}=\frac{x_{i}-z}{s}`$ 。按定义， $`q_{i}=\text{round}(y_{i})`$ 。舍入操作 $`\text{round}(\cdot)`$ 把实数映射到最近的整数。该操作的一个基本性质是：实数与其最近整数之差的绝对值至多为 $`0.5`$ ：

```math
|y_{i}-\text{round}(y_{i})|\leq\frac{1}{2}.\qquad(15)
```

将此不等式代回误差表达式：

```math
|x_{i}-\tilde{x}_{i}|=s\cdot|y_{i}-q_{i}|\leq s\cdot\frac{1}{2}=\frac{s}{2}.\qquad(16)
```

因此，任一元素 $`x_{i}`$ 的量化误差以缩放因子 $`s`$ 的一半为界。

## 附录 B KVTuner 的失败案例分析

KVTuner 利用校准数据静态地识别出被认为"不太关键"的整层，为满足目标显存预算，这些被指定的层随后被施以激进的 K2V2 量化。然而，这种 layer 级的方法有一个根本性的局限。如图 6 所示，即使在这些所谓的非关键层中，仍然存在因 outlier 值而难以量化的特定维度。对整层统一施加激进的量化策略，会在这些关键维度上造成显著的信息损失，引入大量误差，从而损害模型在复杂多步推理任务上的表现。

![图 6：KVTuner 方法的失败案例分析。](images/fig6.png)

**图 6：** KVTuner 方法的失败案例分析。KVTuner 静态地将许多层识别为非关键层，并对它们施以统一的、激进的 K2V2（2-bit key、2-bit value）量化策略。然而，如热力图所示，即便是这些被选中的层，也含有带 outlier 特征的特定维度，难以被有效量化。（图中六个子图依次为 Layer 13 Head 5、Layer 18 Head 2、Layer 19 Head 4、Layer 20 Head 4、Layer 29 Head 1、Layer 35 Head 2 的 Key Cache。）

![图 7：MixKVQ 量化模式下不同模型在 GSM8K 数据集 25 个数据切片上的 Pareto 前沿。](images/fig7.png)

**图 7：** MixKVQ 量化模式下，不同模型在 GSM8K 数据集 25 个数据切片上的 Pareto 前沿。子图：（a）R1-Llama-8B，（b）R1-Qwen-7B，（c）R1-Qwen-14B，（d）R1-Qwen-32B。

## 附录 C 阈值搜索策略

本节详细说明确定重要性阈值 $`\tau_{\text{BF16}}`$ 和 $`\tau_{\text{INT4}}`$ 的过程，这两个阈值决定 KV cache 中的混合精度分配。我们把阈值选择表述为一个双目标优化问题。该框架便于联合优化这两个超参数，从而有效地权衡显存压缩与性能保真度。

### C.1 优化设置

我们使用 Optuna 框架，在搜索空间 $`[0.1,2.0]`$ 内对 $`\tau_{\text{BF16}}`$ 和 $`\tau_{\text{INT4}}`$ 做联合搜索。优化目标是同时满足两个相互冲突的目标：

1. **最大化准确率：** 我们在 GSM8K benchmark 上评估量化后的模型。该指标确保量化过程保持模型复杂的链式思维推理能力。
2. **最小化有效比特宽度（ $`B_{\text{eff}}`$ ）：** 我们希望最小化每个参数的平均比特宽度，定义为：

```math
B_{\text{eff}}=\frac{1}{N}\sum_{i=1}^{N}b_{i}(\tau_{\text{BF16}},\tau_{\text{INT4}})\qquad(17)
```

其中 $`N`$ 为 channel 总数， $`b_{i}\in\lbrace 16,4,2\rbrace`$ 表示依据所选阈值分配给第 $`i`$ 个 channel 的比特宽度。

### C.2 选择过程

我们使用 Tree-structured Parzen Estimator（TPE）采样器来高效探索超参数空间。通过执行 30 次 trial，我们构建出 Pareto 前沿，直观展示准确率与显存效率之间的最优权衡。从该前沿中，我们选取在有效比特宽度低于某个严格约束的前提下准确率最高的配置。

如图 7 所示，最优阈值随架构而异，反映出它们对量化的敏感度不同。对于 R1-Llama-8B，我们选择阈值 $`(\tau_{\text{BF16}},\tau_{\text{INT4}})=(1.44,0.79)`$ ，得到 2.7 bit 的有效比特宽度。相比之下，R1-Qwen-7B 模型表现出更高的敏感度，需要更保守的阈值 $`(0.63,0.41)`$ ，对应 3.4 bit。更大的模型对压缩表现出更强的鲁棒性：具体而言，R1-Qwen-14B 和 R1-Qwen-32B 均达到 2.3 bit 的有效比特宽度，阈值分别为 $`(1.52,1.60)`$ 和 $`(1.85,1.58)`$ 。

## 附录 D 详细实现

本节详述第 4 节中所提出的 MixKVQ 算法的实现。

为了与现代大语言模型架构兼容，我们的量化粒度与 attention 机制严格对齐。对于采用 Grouped Query Attention（GQA）的模型，importance score 在 KV head group 层面计算。具体而言，我们聚合对应于同一个共享 KV head 的所有 query head 的 query 幅值，以确定合适的量化精度。

**存储布局。** KV cache 被组织为三个独立的组成部分，以兼顾显存效率与检索精度：

- **量化存储（ $`Q(\mathbf{X}_{K/V})`$ ）：** 该部分存放大部分历史状态。数据被打包为低比特的连续张量（如 UINT4 或 UINT2），以最大化显存吞吐。
- **稀疏 outlier 存储（ $`\mathbf{X}_{K_{BF16}}`$ ）：** 由重要性阈值识别出的 salient channel 以全 BF16 精度保留。这些 outlier 使用稀疏格式管理，以最小化存储开销。
- **高精度 residual buffer（ $`\mathbf{X}_{R}`$ ）：** 一个以全精度维护的紧凑 buffer，用于在量化之前暂存最近的 token。

### D.1 基于 Lazy Update 的摊销调度

为缓解频繁重新量化带来的计算开销，我们采用由 residual length 超参数 $`R`$ 控制的 lazy update 策略。

在 decode 阶段，新生成的 Key 和 Value 状态首先被追加到全精度 residual buffer $`\mathbf{X}_{R}`$ 中。因此，量化操作并不会在每个生成步都执行。包括 channel 选择、outlier 提取和 bit-packing 在内的计算密集型任务，仅在 buffer 长度达到 $`R`$ 时才触发。触发后，累积的块经由 KeyQuant 过程处理，被划分为量化部分与 outlier 部分，随后合并进主 cache，buffer 被重置。这种 lazy update 机制起到关键的双重作用：它不仅把计算开销摊销到 $`R`$ 个 decode 步上，还充当一个时间上的稳定窗口。由于 channel salience（ $`\mathcal{I}_{d}`$ ）常因对近期 token 的局部 attention 模式而出现瞬时波动，立即量化有可能基于不稳定的统计量来分配精度。通过把这些易变状态隔离在 $`\mathbf{X}_{R}`$ 中，我们把量化决策推迟到 token 离开局部窗口之后。

### D.2 高效的在线 Salience 估计

计算 KV channel 的累积重要性通常需要扫描整个 query 历史，这在计算上代价过高。为此，我们在 cache 中维护一个 query 幅值的滑动累加器（running accumulator）。在每个 decode 步，把当前 query token 的幅值加到该累加器中。

此外，对于使用旋转位置编码（RoPE）的架构，salience 评估在变换之后进行。具体而言，importance score 是在对 query 和 key 状态施加旋转位置编码之后计算的。这保证该度量准确反映旋转空间中的 attention 分布。

## 附录 E 消融实验

具体而言，我们研究模型性能对量化 group size $`G`$ 和 residual length $`R`$ 的敏感性，并进一步将 query-aware salience 项（ $`\mathcal{I}_{d}`$ ）的贡献与 error-only 基线隔离开来。

**表 5：** 通过改变 group size $`G`$ 和 residual length $`R`$ 对 MixKVQ 做的消融研究。

| Model | Group Size | PPL ↓ |
|---|---|---|
| Llama2-13B-chat | 32 | 7.05 |
| | 64 | 7.10 |
| | 128 | 7.12 |

| Model | Residual Length | PPL ↓ |
|---|---|---|
| Llama2-13B-chat | 32 | 7.09 |
| | 64 | 7.04 |
| | 96 | 7.03 |
| | 128 | 7.05 |
| | 256 | 7.03 |

**表 6：** 通过隔离 query-aware 组件对 MixKVQ 做的消融研究。

| Model | Method | AIME 2024-2025 |
|---|---|---|
| R1-Qwen-14B | error-only | 53.33 |
| | MixKVQ | 60.00 |
| R1-Llama-8B | error-only | 33.33 |
| | MixKVQ | 40.00 |

**Group size 的影响。** 我们固定 residual length 为 128、sink length 为 32，并将 group size 取为 32、64 和 128。从表 5 可以观察到，PPL 随 group size 的增大而上升（原文表述为 "decreases with group sizes"，与表中数据——32 时 7.05、128 时 7.12——不符，此处按表中数据理解）。注意，零点和缩放因子是按该 group size 计算的。group size 的选择会对长输入下的 KV cache 压缩效果产生很大影响。

**Residual length 的影响。** 我们固定 group size 为 32、sink length 为 32，并让 residual length 在 32、64、96、128 和 256 之间变化。如表 5 所示，residual length 与模型精度之间没有一致的规律。尽管在所测试的 residual length 32、64、96、128、256 之间没有观察到显著差异，但足够大的 residual length 仍然至关重要，能为困难任务带来可观的性能提升。

**Query-aware 组件的必要性。** 为验证我们的复合度量 $`\mathcal{A}_{d}=\mathcal{I}_{d}\times\mathcal{S}_{d}`$ 的有效性，我们与一个 error-only 基线做了对比分析，该基线仅依据 channel 幅值决定精度（ $`\mathcal{A}_{d}=\mathcal{S}_{d}`$ ）。我们在 AIME 2024-2025 推理 benchmark 上评估该变体。如表 6 所示，完整的 MixKVQ 方法优于 error-only 基线。这一结果证实，仅依赖量化误差最小化是不够的，显式引入与 query 相关的重要性（ $`\mathcal{I}_{d}`$ ）对于在复杂推理任务中保持模型保真度不可或缺。

## 附录 F 计算开销

**表 7：** 各 decode 步中每层的时间占比（%）及调用比例。

| Operation | Time Breakdown (%) | # of Calls (%) |
|---|---|---|
| Channel Selection | 2.17 | 3.13 |
| Attention | 64.62 | 100 |
| MLP | 33.21 | 100 |

表 7 给出了 R1-Qwen-7B 的操作级时间分解。Channel Selection 仅占每层执行时间的 2.17%，却能带来超过 79% 的 KV cache 显存节省（从 16-bit 压缩到 3.4-bit）。

## 附录 G 补充实验

本节我们在 DeepSeek-R1-Distill-Qwen-7B（Yang 等, 2024）上对 MixKVQ 进行 benchmark。

**表 8：** BF16、KVquant、KIVI、KVTuner、RotateKV 与 MixKVQ 在 AIME 2024-2025、MATH 500 和 GPQA-Diamond 数据集上的性能比较（注：原表另含 LiveCodeBench 一列，与题注不完全一致，此处按原表复现）。最大生成 token 数限制为 32,768。最优结果以粗体标出（本译文表格保留数值，未还原粗体）。

| Model | Method | Bit-width | AIME 2024-2025 | MATH 500 | GPQA-Diamond | LiveCodeBench | Avg. |
|---|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-7B | - | BF16 | 46.67 | 89.00 | 49.49 | 23.08 | 52.06 |
| | KIVI | KV4 | 36.67 | 87.00 | 44.94 | 20.88 | 47.37 |
| | | KV2 | 30.00 | 84.60 | 35.35 | 16.48 | 41.61 |
| | KVQuant | KV4 | 33.33 | 87.40 | 41.41 | 19.44 | 45.40 |
| | | KV2 | 1.67 | 37.80 | 25.76 | 5.49 | 17.68 |
| | RotateKV | KV4 | 33.33 | 86.40 | 42.93 | 18.33 | 45.25 |
| | KVTuner-C3.92 | | 31.67 | 86.00 | 39.90 | 19.23 | 44.20 |
| | MixKVQ-C3.4 | | 40.00 | 88.20 | 45.45 | 20.33 | 48.49 |
