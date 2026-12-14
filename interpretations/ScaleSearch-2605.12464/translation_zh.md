> 中文翻译（CC BY 4.0，忠实翻译；arXiv 摘要页标注许可为 CC BY 4.0，故允许全文翻译）。原文：Tanmaey Gupta, Hayden Prairie, Xiaoxia Wu, Reyna Abhyankar, Qingyang Wu, Austin Silveria, Pragaash Ponnusamy, Jue Wang, Ben Athiwaratkun, Leon Song, Tri Dao, Daniel Y. Fu, Chris De Sa，*Search Your Block Floating Point Scales!*，arXiv:2605.12464v1 [cs.LG]，2026-05-12，MLSys 2026（Bellevue, WA）。机构：康奈尔大学、Together AI、加州大学圣迭戈分校、普林斯顿大学。链接：<https://arxiv.org/abs/2605.12464>。本文逐节翻译，公式、表格与数字保持原样；参考文献列表从略，见 arXiv 页面。
>
> 译注：原文的明显笔误（如 Llama "8.1B"、"0.0990"、"UE7M0"、"importance preservation"）按原文翻译并以"【译注】"标出，不擅自改正。图 2 在原文中是代码清单，这里以代码块给出。图号与 PDF 一致；图 5 的 (a)(b)(c) 三个子图分别嵌入。

# Search Your Block Floating Point Scales!（搜索你的块浮点缩放因子！）

Tanmaey Gupta、Hayden Prairie、Xiaoxia Wu、Reyna Abhyankar、Qingyang Wu、Austin Silveria、Pragaash Ponnusamy、Jue Wang、Ben Athiwaratkun、Leon Song、Tri Dao、Daniel Y. Fu、Chris De Sa

## 摘要

量化已成为加速生成式模型推理的标准技术：它支持更快的低精度计算，并减少内存传输。近来，GPU 加速器已为微缩放（microscaling）块浮点（Block Floating Point，BFP）格式提供一等公民级的支持。标准的 BFP 算法使用基于块内最大幅值的固定缩放因子。我们观察到，就量化误差而言，这一缩放因子的选择可能是次优的。本文提出 ScaleSearch，一种选择这些缩放因子的替代策略：利用微缩放格式中的尾数位（mantissa bits）进行细粒度搜索，针对给定分布最小化量化误差。ScaleSearch 可以与训练后量化（PTQ）和低精度注意力等现有量化方法结合，并被证明能提升它们的性能。此外，我们提出 ScaleSearchAttention，一种基于 NVFP4 的加速注意力算法，它使用 ScaleSearch 以及改编自前人的技术，使因果语言建模的性能损失接近 0。实验表明，ScaleSearch 使 NVFP4 的量化误差降低 27%，使语言模型 PTQ 在 MATH500（Qwen3-8B）上最多提升 15 个点；ScaleSearchAttention 使 Llama 3.1 70B 的 Wikitext-2 PPL 最多改善 0.77。所提方法与基线性能非常接近，同时带来量化精度的提升。

## 1 引言

量化在优化生成式模型的推理效率中起着关键作用（Gholami et al., 2022），但在超低比特宽度下保持精度仍然很难。块浮点（BFP）格式近来相对于定点和浮点格式受到重视，它在动态范围、内存效率和计算吞吐之间取得了平衡（Drumond et al., 2018；Darvish Rouhani et al., 2020；Zhang et al., 2022）。近期的进展提升了低比特宽度 BFP 格式的算法精度和硬件支持。特别是，NVIDIA 的 Blackwell 架构（Alvarez et al., 2025）通过 NVFP4 和 MXFP4（Rouhani et al., 2025）微缩放格式引入了快速 FP4 算术，使 4 比特矩阵乘法可以直接在 Tensor Core 上进行；在 B200 GPU 上吞吐是 FP8 计算的 $`2\times`$ ，在 B300 上是 $`3\times`$ 。一个关键问题是如何最好地利用这些格式来优化机器学习模型。研究和生产框架（如 TensorRT、vLLM）中现有的 BFP 实现（NVIDIA；vLLM；Darvish Rouhani et al., 2023；Darvish Rouhani et al., 2020；Drumond et al., 2018；Gholami et al., 2022；Li et al., 2024a）主要依赖一个合理的基线：块缩放因子由每个块内的最大绝对值决定，把数值映射到低精度格式可表示的范围内。我们观察到这种做法可能是次优的，其他缩放因子的选择可以降低量化误差。

![图 1：ScaleSearch 搜索使量化误差最小的块缩放因子。](images/fig1_scalesearch.png)

本文提出一种替代方案 ScaleSearch（见图 1）。近期的微缩放 BFP 格式（如 NVFP4）在块缩放因子中引入了尾数位（E4M3 浮点），可以用来对缩放因子做细粒度调节。基于这一洞察，ScaleSearch 为给定分布搜索使量化误差最小的最优块缩放因子。ScaleSearch 与架构无关，可以集成到各种量化流水线中。我们展示了它在权重与激活的训练后量化（PTQ）以及低精度注意力计算中的收益。

此外，我们把 FP4 优化扩展到注意力机制和 KV cache，这两者因二次复杂度而主导推理时的内存与计算开销（Dao et al., 2022）。虽然近来已有工作探索了权重与激活的 FP4 量化（PTQ 和 QAT）（AI & vLLM Project, 2024；NVIDIA, 2025c），甚至全 FP4 训练（Wang et al., 2025；Tseng et al., 2025；Chmiel et al., 2025），精度损失可以忽略（NVIDIA, 2025a），但 FP4 原生的注意力与 KV cache 压缩仍然缺乏探索。

为此，我们提出 ScaleSearchAttention，它是 ScaleSearch 的扩展，可对因果语言建模中的 KV cache 与注意力机制做 NVFP4 量化。我们用 ScaleSearch 为注意力中的查询、键、值以及 FlashAttention（Dao et al., 2022）中的部分注意力矩阵选择缩放值。ScaleSearchAttention 使 $`QK^{T}`$ 与 $`PV`$ 两个注意力矩阵乘法能够直接使用快速的 NVFP4 Tensor Core 运算而无需反量化。为了实现接近 0 的模型精度下降，ScaleSearchAttention 进一步使用非相干处理（Incoherence Processing）（Chee et al., 2023；Tseng et al., 2024）和矩阵分解来减少离群值以及 Q、K 张量的平均幅值，从而降低量化误差。我们还使用感知 attention sink（Xiao et al., 2023b）的混合精度缓存：前几个 token 与最近的 token 以全精度存储，待生成足够多的 token 后再量化为 NVFP4。

我们在三种常见的 FP4 量化设置下评估 ScaleSearch：权重 PTQ、扩散模型生成中的低精度注意力、因果语言建模。对于权重 PTQ，ScaleSearch 在 MATH500（Qwen3-8B）上最多提升 15 个点。对于 FP4 注意力，ScaleSearch 在 Mochi 模型上做 VQA-t 时比 SageAttention3（Zhang et al., 2025a）提升 14 个点。ScaleSearchAttention 将 Llama 3.1 70B 的 PPL 从 3.4 降到 2.6348，并在 GPQA Diamond 测试基准上使 Llama 8.1B Instruct 模型的准确率提升 5 个点。【译注：原文如此，应为 Llama 3.1 8B Instruct。】所提方法与基线性能非常接近，同时带来量化精度的提升。ScaleSearch 在 FP32 到 NVFP4 量化期间仅引入 1.74x 的最小开销，并达到 SageAttention3 注意力吞吐的 98.3%。

总结起来，本文的贡献如下：

1. 我们提出 ScaleSearch，一种面向块浮点量化的缩放因子搜索算法，通过探索相邻的可表示缩放因子来最小化块级量化误差。我们的分析主要基于 NVFP4 的 E4M3 格式；与传统的最大值缩放不同，ScaleSearch 利用块缩放因子的尾数分辨率来选取均方误差最低的量化器。我们表明，ScaleSearch 对合成高斯数据把量化误差降低了 26%，能无缝集成到现有 PTQ 与注意力工作流中，并持续提升量化模型的性能。
2. 我们提出 ScaleSearchAttention，一种协同优化的 FP4 注意力机制，它在 Tensor Core 上直接以 NVFP4 精度执行 $`QK^{T}`$ 与 $`PV`$ 两个矩阵乘法，没有任何反量化开销，并把 KV cache 以紧凑的 4.5 比特 NVFP4 格式存储。ScaleSearchAttention 采用 ScaleSearch 及其他改编的量化技术，实现端到端 FP4 推理，同时保持接近零的精度下降。
3. 我们在大规模语言模型上开展大量实验，评估 ScaleSearch 与 ScaleSearchAttention 的有效性。结果表明，无论对语言模型还是扩散模型，相对于 SageAttention3 等先前的 FP4 基线，困惑度与基准精度都持续提升。

## 2 相关工作

**面向深度神经网络的块缩放量化。** 量化数值表示格式是一项关键的设计选择，它在精度、动态范围和硬件支持等维度上构成一个谱系。定点数（Lin et al., 2016；Jacob et al., 2018a）硬件实现快，但动态范围有限，不适合表示 DNN 模型中出现的离群值。浮点数（Micikevicius et al., 2022）则因 MAC 运算需要对齐尾数而计算成本高，窄位宽的动态范围也低。因此，块浮点（BFP）格式近来成为两个极端之间一个有吸引力的折中（Drumond et al., 2018；Darvish Rouhani et al., 2020；Zhang et al., 2022）。BFP 的核心想法是：张量块内的元素通常幅值相近，因此可以用一个共享指数加各自的整数尾数来表示。这种共享指数结构大幅降低存储开销，使整数矩阵乘法流水线得以使用，同时保留浮点表示的大部分动态范围灵活性。

近期的进展催生了微缩放 BFP 格式，如 MXFP4、NVFP4 和 MXFP8（Rouhani et al., 2025；Alvarez et al., 2025），它们为现代加速器改进了传统的块缩放。这些格式引入为 Tensor Core 运算优化的紧凑逐块缩放编码，使低比特算术无需反量化即可高效进行。与早期只存储指数位的 BFP 变体不同，NVFP4（Alvarez et al., 2025）独特地在缩放因子表示中加入了尾数位，以极小的开销提供更细的粒度和更好的动态范围。标准 BFP 和微缩放格式都采用基于最大值的缩放：块缩放因子取自每个块内的最大绝对值，以确保可表示性（Darvish Rouhani et al., 2020；Drumond et al., 2018；Gholami et al., 2022）。

**生成式模型的量化。** 量化是一项基础技术，它降低各模型组件的数值精度，并针对内存传输、矩阵乘法速度和端到端训练时间等维度进行优化。大体上，量化方法分三类：训练后量化（PTQ）、量化感知训练（QAT）和全量化训练。PTQ 算法如 GPTQ（Frantar et al., 2022）、AWQ（Lin et al., 2024）和 ZeroQuant（Yao et al., 2022）在训练后量化模型权重，通常借助二阶误差度量、激活感知的启发式或离群通道处理来最小化性能下降。SmoothQuant（Xiao et al., 2023a）通过学习逐通道的仿射变换降低激活方差，把 PTQ 扩展到激活。Qserve（Lin* et al., 2024）和 llm.int8()（Dettmers et al., 2022）等工作展示了对不同组件或离群值的混合精度量化。QuIP（Chee et al., 2023）通过自适应舍入和非相干处理推进了 PTQ，QuIP#（Tseng et al., 2024）则引入 Hadamard 变换和 E8 格点向量量化。

我们从这些工作中改编了非相干处理步骤。相比之下，量化感知训练（QAT）（Stock et al., 2021；Jacob et al., 2018b）在训练的前向传播中加入量化模拟，使低比特推理对量化损失更鲁棒。最后，全量化训练——对权重、激活和梯度都量化——因低比特数值格式的进展而变得可行（Wang et al., 2025；Tseng et al., 2025）。近期的创新，如使用 NVFP4 和 MXFP4 的 FP4 训练，使 4 比特浮点硬件上的训练与推理成为可能。

**KV cache 压缩。** 由于 KV cache 随序列长度和批量大小线性增长，业界投入了大量工作来降低其内存占用。

稀疏 Transformer（Jiang et al., 2024；Zhang et al., 2025b）、低秩近似（Choromanski et al., 2020）以及共享 KV 头的方法（Shazeer, 2019；Ainslie et al., 2023；Liu et al., 2024a）等架构变体本身就减小了缓存大小。

在另一个使用 KV cache 子集的方向上，StreamingLLM（Xiao et al., 2023b）只存储初始和最近的 token，Gist Tokens 和 SnapKV（Li et al., 2024b；Mu et al., 2023）等方法基于学习的方法把初始提示压缩成"重要 token"。H2O（Zhang et al., 2023）、RocketKV（Behnam et al., 2025）和 FastGen（Ge et al., 2024）则采取另一种做法，动态识别关键 token 并驱逐其余。还有一类做法（Liu et al., 2024b；Yang et al., 2024b）在层间共享 KV cache，并可能额外存储相对向量。

此前的 KV cache 量化方法面临注意力动态和离群通道的挑战，使得慢速压缩（如自适应舍入、格点码本）对高吞吐推理不实用。ZipCache（He et al., 2024）和 WKVQuant（Yue et al., 2024）等逐 token 方法把误差局部化，KVQuant（Hooper et al., 2024）和 KIVI（Liu et al., 2024d）等逐通道方法则更好地适应幅值变化。误差修正技术包括 Gear 的低秩建模（Kang et al., 2024）和 QuaRot 的正交变换（Ashkboos et al., 2024）。混合精度策略（如 KIVI（Liu et al., 2024d）、IntactKV（Liu et al., 2024c）、KVTuner（Li et al., 2025））静态地给关键 token 分配更高精度，但其固定的启发式和运行时复杂度限制了可扩展性。动态方法（MiKV（Yang et al., 2024a）、ZipCache（He et al., 2024））带来额外开销，且与静态图推理不兼容。

## 3 FP4 格式背景

四比特浮点算术现已用于在超低精度下实现高度内存与计算高效的推理与训练。这里讨论的所有 FP4 格式都遵循标准的 E2M1 结构：1 个符号位、2 个指数位、1 个尾数位。该 FP4 格式可表示的实数集合为 $`\mathbb{R}_{\text{E2M1}}\subset\mathbb{R}`$ ，其中

```math
\mathbb{R}_{\text{E2M1}}=\lbrace 0,\pm 0.5,\pm 1,\pm 1.5,\pm 2,\pm 3,\pm 4,\pm 6\rbrace .
```

块浮点格式已被广泛用于量化 DNN 与生成式模型，因为它们在精度、动态范围和硬件加速之间提供了最优折中。BFP 格式的标准底层结构是：一组低精度浮点数共用一个仅含指数的缩放因子。这个公共缩放因子负责把未量化的数投影到低精度格式可表示的取值范围内。这种"校准"的标准做法是：缩放因子等于块内最大值与低精度格式最大可表示值之比。

NVIDIA Blackwell 架构支持两种 4 比特块浮点格式：NVFP4 与 MXFP4。这两种格式都把一个微块（即向量中固定长度的一段）表示为 FP4 数构成的向量乘以单个 8 比特缩放因子。

**NVFP4。** NVFP4（Alvarez et al., 2025）是硬件加速的 FP4 格式，作用在 16 个值的微块上，每个微块共享一个以 8 比特 E4M3 浮点数存储的缩放因子。令 $`\mathbb{R}_{\text{UE4M3}}\subset\mathbb{R}_{+}`$ 表示该 FP8 格式可表示的正缩放值集合。那么 NVFP4 中可表示的块构成集合

```math
V_{\text{NVFP4}}=\lbrace s\cdot q\mid q\in\mathbb{R}_{E2M1}^{16},\,s\in\mathbb{R}_{\text{UE4M3}}\rbrace\subset\mathbb{R}^{16}.
```

张量 $`X\in\mathbb{R}^{\cdots\times N\times D}`$ （ $`D`$ 可被 $`16`$ 整除）在 NVFP4 中的表示方式是：把每一行量化为互不重叠的大小为 $`16`$ 的块，得到一对 $`(Q,S)`$ ：

```math
Q\in\mathbb{R}_{\text{E2M1}}^{\cdots\times N\times D},\qquad S\in\mathbb{R}_{\text{UE4M3}}^{\cdots\times N\times(D/16)}.
```

这平均每个数使用 $`4.5`$ 比特。

```c
// input float SFScaleVal is global scale
// vecMax = max of abs of input vector
float SFValue = SFScaleVal *
  (vecMax * __frcp_rz(6.0f));
__nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
float SFValue = float(tmp);
float outputScale = SFValue == 0 ? 0.0f :
  __frcp_rz(SFValue*__frcp_rz(SFScaleVal));
// set fp2Vals = input vec * outputScale
uint32_t e2m1Vec=fp32_vec_to_e2m1(fp2Vals);
```

*图 2：展示 vLLM 如何舍入到 NVFP4 的伪代码。这是对 vllm/csrc/quantization/fp4/nvfp4_utils.cuh 中舍入代码的简化。*

要把一个实数微块向量 $`x\in\mathbb{R}^{16}`$ 量化（舍入）到 NVFP4，标准做法是先（在除以来自行、列和/或张量缩放的全局缩放因子之后）计算共享缩放因子 $`s\in\mathbb{R}_{\text{FP8}}`$ ，再计算向量 $`q\in\mathbb{R}_{FP4}^{16}`$ ：

```math
s=\mathrm{round}_{\text{UE4M3}}\left(\frac{\|x\|_{\infty}}{6.0}\right),\qquad q_{i}=\mathrm{round}_{\text{E2M1}}\left(\frac{x_{i}}{s}\right).
```

这里， $`6.0`$ 是 $`\mathbb{R}_{\text{E2M1}}`$ 中最大的可表示幅值， $`\mathrm{round}_{F}`$ 表示对格式 $`F`$ 做普通的最近邻舍入，无穷范数 $`\|x\|_{\infty}=\max_{i}|x|`$ 是 $`x`$ 各元素中的最大绝对幅值。

完成这一过程所需的底层算术运算（求绝对值最大值、除以 $`6`$ 、除以缩放因子）通常用 FP32 完成。

图 2 的代码说明了这一点，它是对 vLLM 代码库（Kwon et al., 2023）的轻度简化：该代码代表了当今使用的标准 NVFP4 舍入方法。

要量化整个张量，标准做法是把这一舍入算法独立地应用到张量中每个大小为 $`16`$ 的块上。

反量化通过下式重建全精度张量：

```math
\hat{x}_{i}=\mathrm{decode}_{\text{E2M1}}(q_{i})\cdot s
```

或者以矩阵形式，得到 $`\hat{X}\in\mathbb{R}^{N\times D}`$ ：

```math
\hat{X}=D(Q,S)=\mathrm{decode}(Q)\odot\mathrm{Broadcast}(S)
```

其中 $`\mathrm{Broadcast}(S)\in\mathbb{R}^{N\times D}`$ 把每个 $`s_{g}`$ 扩展到其对应的块上， $`\odot`$ 表示逐元素乘法。

但请注意，对于使用 FP4 Tensor Core 的典型运算，从不显式执行反量化：硬件直接使用 NVFP4 值来计算低精度矩阵乘法。

**MXFP4。** MXFP4 格式采用同样的 4 比特 E2M1 编码，但使用更大的分组大小（每块 32 个值），并搭配更简单的 2 的幂缩放因子。具体来说，它使用 UE7M0 的 8 比特浮点格式，而非 NVFP4 的 UE4M3 格式；除此之外，量化和反量化算法完全相同。【译注：原文写作 UE7M0；图 5(c) 的图注写的是 E8M0，OCP MX 规范中该格式为 E8M0。】

NVFP4 的块更小、FP8 缩放因子精度更高，在实践中获得更低的量化误差和更好的精度保持，代价是动态范围较差，以及（非常轻微地）更高的每数比特数。

## 4 ScaleSearch

标准做法只根据输入向量 $`x`$ 的最大幅值来选择缩放因子，这显然不是最优的，因为它不保证找到 $`V_{\text{NVFP4}}`$ 中与 $`x`$ 最接近的那个向量；但这种缩放因子选择通常被认为"足够接近"最优，是个好的启发式。

也许出人意料，正如我们在本节所示，它可能显著次优：无论在合成随机向量还是真实神经网络数据上，别的缩放因子都能得到均方误差低得多的量化向量。

**算法 1：NVFP4 缩放因子搜索（Algorithm 1 NVFP4 Scale Search）**

```text
输入:  块 x ∈ R^16，搜索范围 [f_min, f_max]
输出:  最优缩放因子 s*，fp4 向量 q*，最优偏移 f*

x_max ← max_{i∈{1..16}} |x_i|
s ← round_UE4M3( x_max · (1.0/6.0) )                ▷ 标准缩放因子
s_int8 ← reinterpret(s, int8)
ℓ* ← +∞                                             ▷ 初始化最优损失
for f = f_min to f_max do
    if 1 ≤ s_int8 + f ≤ 127 then                    ▷ 缩放因子在范围内
        s^(f) ← reinterpret(s_int8 + f, fp8_UE4M3)
        q_i ← round_E2M1( x_i / s^(f) ), ∀i          ▷ 量化
        x̂_i ← q_i · s^(f), ∀i                        ▷ 反量化
        ℓ ← Σ_{i=1..16} (x_i − x̂_i)^2               ▷ 计算损失
        if ℓ < ℓ* then                              ▷ 更新最优缩放因子
            ℓ* ← ℓ
            s* ← s^(f)
            q* ← q
            （f* ← f）                              【译注：原文伪代码省略了 f* 的赋值，但返回了 f*】
        end if
    end if
end for
return s*, q*, f*
```

我们观察到，NVFP4 中额外的缩放因子尾数位预算为缩放因子的细粒度搜索创造了机会，而不必使用基于块最大值的默认缩放因子。我们通过给默认缩放因子 $`s`$ 加偏移量，并选择使该块量化误差最小的缩放因子，来实现这一搜索机制。我们聚焦 NVFP4 格式来实现 ScaleSearch，因为据我们所知，它是唯一一个缩放因子为浮点数、且被现代硬件支持加速计算的格式。于是我们提出 ScaleSearch，它搜索多个 FP8 缩放因子，以降低微块浮点量化的误差。

ScaleSearch 的主要算法思想是搜索若干个靠近标准最大幅值缩放因子的缩放因子。具体来说，若 $`s\in\mathbb{R}_{\text{UE4M3}}`$ 表示"标准"缩放因子（第 3 节），我们考虑与 $`s`$ 相差整数偏移 $`f`$ 的缩放因子 $`s^{(f)}`$ ，其中

```math
s^{(f)}=\mathrm{reinterpret}(\mathrm{reinterpret}(s,\text{int8})+f,\text{fp8}_{\text{UE4M3}}).
```

也就是说， $`s^{(0)}=s`$ ， $`s^{(1)}`$ 是大于 $`s`$ 的最小 UE4M3 值， $`s^{(-1)}`$ 是小于 $`s`$ 的最大 UE4M3 值，依此类推，使得

```math
\cdots\lt s^{(-2)}\lt s^{(-1)}\lt s^{(0)}\lt s^{(1)}\lt s^{(2)}\lt\cdots .
```

ScaleSearch 在某个最小值 $`f_{\min}`$ 与最大值 $`f_{\max}`$ 之间穷举所有 $`f`$ ，找出使（均方）量化误差最小的那个。

NVFP4 的完整算法见算法 1；该算法可以很容易地修改以处理其他微块浮点格式。

显然，如果令 $`f_{\min}=-127`$ 、 $`f_{\max}=+127`$ ，穷举所有缩放因子，那么算法 1 保证能找到与输入 $`x`$ 最接近的可表示向量。但这样计算开销很大。在下一小节，我们将通过合成数据与真实数据上的实验说明：只搜索一小部分缩放偏移，就足以取得显著的误差降低，并非常接近最优 MSE。

### 4.1 合成数据验证

我们首先在合成数据上检验该方法：生成一个由标准高斯分布采样的大 FP32 张量，用算法 1 在不同的缩放因子搜索数量下将其量化为 NVFP4（搜索的缩放因子数量为 $`f_{\max}-f_{\min}+1`$ ，且我们选取 $`f_{\min}=1-f_{\max}`$ 的范围）。图 3 展示该张量的量化均方误差（MSE）：随着搜索的缩放因子数量增加，量化误差下降，直到饱和，搜索范围再增大也不再降低。在这些合成数据上，MSE 从 $`0.0990`$ 降到 $`0.0066`$ ，约降低 $`25\%`$ 。【译注：原文数字如此。图 3 的纵轴起点约为 0.0090，而 0.0990→0.0066 并不对应 25%；0.0090→0.0066 约为 27%。疑为 0.0090 的笔误，已在 README 标为待核查。】

![图 3：单位高斯张量的量化 MSE（横轴：搜索的缩放因子数量，纵轴：均方误差；约从 0.0090 降到 0.0066 后饱和）](images/fig3_mse_vs_range.png)

**偏移分布。** 为了缩小搜索范围，我们观察不同块所选偏移的分布。图 4 展示穷举搜索所得偏移的经验分布。对于生成的高斯采样张量，该分布呈双峰结构，两条曲线分别以偏移 $`0`$ 和 $`4`$ 为中心。图中还绘出取自 Llama 3.1 8B 模型的真实 Key 状态张量的同一分布，表明这一行为在量化真实数据时依然存在。这说明对高斯采样张量所做的缩放因子搜索分析，可以放心地用于真实模型张量的量化，因为二者的偏移分布相似，如图 4 所示。基于这一经验分析，我们在真实模型量化流水线中搜索最优缩放因子时选择偏移范围 $`f_{\min}=-2`$ 到 $`f_{\max}=+6`$ ：本文其余的 NVFP4 实验均使用这一搜索范围。

![图 4：NVFP4 格式下高斯张量与真实 Key 状态张量的偏移分布（高斯与真实 Key 状态的概率在偏移 0 附近与 4–5 附近出现双峰）](images/fig4_offset_dist.png)

观察到该分布的直觉是：“默认”块缩放因子（偏移 0）的选择使得最大幅值的元素在以最大幅值的 fp4 值 6（或 -6）表示时误差较低。接近 0 的偏移之所以常见，对应的是最大幅值元素被表示为 6（或 -6）的量化。但最大幅值元素在 fp4 中还可以被存成 4（或 -4），即第二大幅值的 fp4 值。

此时，我们希望缩放因子比“默认”块缩放因子大约 $`1.5x=6/4`$ 倍，以体现最大幅值元素存为 4 而非 6 这一事实。偏移约 4 或 5 通常对应约 $`1.5x`$ 的倍数：举例来说，e4m3 数 1.0 对应的位模式是 0 1000 000 = 64，对其加偏移 4 得到 0 1000 100 = 68，对应数值 1.5。图 4 中以 4 和 5 为中心的众数，对应的是最大幅值元素被表示为 4（或 -4）的量化。不存在“第三个众数”来把最大幅值元素表示为 3（或 -3），因为这不可能比“表示为 6（或 -6)并将缩放因子减半”做得更好。

上述考虑是通用的，并不依赖任何特定的数据分布。我们的经验观察也验证了这一点：偏移分布的众数如图 4 所示，对合成高斯张量和真实激活张量都会出现。

**其他格式。** ScaleSearch 可用于任何块量化格式，收益视缩放因子与数值格式而异。我们模拟了 ScaleSearch 在一系列配置下的改进，这些配置中缩放因子与数值格式的指数位和尾数位数量各不相同。图 5(a) 展示数值格式固定为 E2M1（与 NVFP4 相同）时，假想的块量化格式在不同缩放因子表示位数下 ScaleSearch 所实现的百分比改进。图 5(b) 展示缩放因子格式固定为 E4M3（与 NVFP4 相同）时，不同数值表示位数的同一分析。ScaleSearch 将量化误差最多降低约 80%，其中对 NVFP4 格式具体降低 27%。我们还研究了 ScaleSearch 对标准化 MXFP 格式的效果（图 5(c)），观察到 MXFP6（E2M3 数值）的量化 MSE 降低 11%，MXFP4 降低 8%。【译注：图 5(c) 中框出的 MXFP4 (E2M1) 为 +6.49，MXFP6 (E2M3) 为 +7.88，与正文的 8% / 11% 不一致，见 README。】

![图 5(a)：模拟的 ScaleSearch 百分比改进，数值格式固定为 E2M1，扫描缩放因子表示（横轴：缩放因子尾数位，纵轴：缩放因子指数位）。NVFP4 (E4M3) 为 +27.09。标准格式以红色标出。](images/fig5a_scale_sweep.png)

![图 5(b)：模拟的 ScaleSearch 百分比改进，缩放因子格式固定为 E4M3，扫描数值表示（横轴：数值尾数位，纵轴：数值指数位）。NVFP4 (E2M1) 为 +27.09。标准格式以红色标出。](images/fig5b_value_sweep.png)

![图 5(c)：模拟的 ScaleSearch 百分比改进，缩放因子格式固定为 E8M0，扫描 MXFP 数值表示。MXFP4 (E2M1) 为 +6.49，MXFP6 (E2M3) 为 +7.88。标准格式以红色标出。](images/fig5c_mxfp_sweep.png)

*图 5：不同缩放因子与数值配置下 ScaleSearch 的模拟百分比改进。(a) 缩放因子表示扫描，数值格式固定为 E2M1。(b) 数值表示扫描，缩放因子格式固定为 E4M3。(c) MXFP 数值表示扫描，缩放因子格式固定为 E8M0。标准格式以红色标出。*

我们进一步指出，ScaleSearch 在 NVFP4 等近期低精度格式上表现更好，原因有两点。

第一，我们观察到块越小，ScaleSearch 的收益越明显。

图 7 表明，随着块大小增加，有搜索与无搜索两种情形之间的 MSE 差距缩小。先前的量化方法使用更大的块大小，从逐列/逐行到逐张量缩放不等，在这些情况下 ScaleSearch 的收益会被削弱。第二，如图 4 所示，在最大绝对值缩放因子 $`s`$ 附近搜索缩放因子最有价值，而 MXFP4 中可表示的缩放值只是分布在更大的范围上，使得“靠近” $`s`$ 的缩放值更少。

![图 7：随着块大小增加，ScaleSearch 的优势减小（横轴：块大小 1–32，对数刻度；纵轴：MSE，对数刻度；图例：With Scale Search (-7, 8) / Without Scale Search）。](images/fig7_blocksize.png)

这一行为可以在图 6 中明确看到，该图绘出 MXFP4 缩放下的同一分布：可见只使用了两个偏移，最常见的选择是不偏移。

![图 6：高斯数据在 mxfp4 格式下的偏移分布（仅出现偏移 0（约 0.60）与偏移 1（约 0.40））。](images/fig6_mxfp4_offset.png)

### 4.2 在语言建模中的应用

我们把 ScaleSearch 扩展为 ScaleSearchAttention，这是一种端到端的注意力方法：它把注意力计算的问题表述为原生 NVFP4 格式，配合硬件感知的流水线，没有任何反量化开销，以此优化推理时的注意力计算。注意力层中涉及的所有张量（ $`\mathbf{Q,K,P,V}`$ ）都被量化为 NVFP4 格式，并用 FP32 累加器直接在 NVFP4 Tensor Core 上相乘，实现更高吞吐。注意，除计算收益外，这还把 KV cache 以 NVFP4 格式（4.5 比特）存储，降低了内存占用。($`\mathbf{Q,K,P,V}`$) 的块缩放因子在逐行缩放之后用 ScaleSearch 计算，量化沿矩阵乘法的归约维度进行，这受 NVFP4 MMA 指令要求的约束（NVIDIA, 2025b）。为了缩小与未量化模型的精度差距，ScaleSearchAttention 在 ScaleSearch 之上集成了另外两项技术。

![图 8：ScaleSearchAttention 的推理工作流示例，其中已处理 $`n`$ 个 token（满足 $`n\mod B=B-1`$ ）。混合精度的 K 与 Q 相乘，大部分使用 nvFP4 Tensor Core 指令，其以 FP32 累加得到 P。P 被进一步量化，并与 V 进行混合精度乘法。新采样 token 对应的 Key、Value 状态补全大小为 B 的块，之后送去量化并存入压缩的 KV cache。](images/fig8_ssa_workflow.png)

**带幅值缩减的非相干处理。** QuIP（Chee et al., 2023）、QuIP#（Tseng et al., 2024）、QuaRot（Ashkboos et al., 2024）等多项先前工作提出把非相干处理（Incoherence Processing，IP）作为减少待量化张量中离群值的原则性方法。沿用 QuIP#（Tseng et al., 2024），我们使用 Hadamard 矩阵 $`H`$ 变换 $`Q`$ 和 $`K`$ 矩阵，这种变换保持注意力分数不变，同时降低量化误差。在传统 IP 之上，我们还实现一个额外的变换，用来降低投影后的查询（ $`Q`$ ）与键（ $`K`$ ）表示的平均平方幅值，因为这直接降低量化误差。具体来说，我们引入一对线性变换：

```math
Q^{\prime}=QR^{-T},\qquad K^{\prime}=KR,
```

其中 $`R\in\mathbb{R}^{d\times d}`$ 是可逆变换。

该变换保持注意力分数不变，同时降低查询（ $`Q`$ ）与键（ $`K`$ ）的量化误差：

```math
Q^{\prime}{K^{\prime}}^{\top}=(QR^{-T})(KR)^{\top}=QR^{-T}R^{\top}K^{\top}=QK^{\top}.
```

这些公式的推导，以及它们在某种意义上最小化投影后 $`Q`$ 与 $`K`$ 矩阵平均平方幅值的证明，见附录；这里为简洁起见而省略，同时它在某种意义上与我们的主要贡献 ScaleSearch 是正交的。

**感知 attention sink 的混合精度缓存。** Attention sink 分析（Xiao et al., 2023b）表明，注意力分数集中在最近的“局部”token 和上下文的初始 token 上。依据这一观察，KVQuant（Hooper et al., 2024）和 IntactKV（Liu et al., 2024c）等先前的一些 KV cache 压缩方法把初始 token 和“枢纽”token 对应的 KV cache 保留为高精度。在这一想法基础上，ScaleSearchAttention 使用混合精度注意力计算：整个注意力矩阵（ $`QK^{T}`$ ）被划分为大小为 $`B`$ 的块，第一个和最后（最近）一个块以高精度计算，其余块以低精度计算。实现方式是以未量化形式存储一个常数 $`O(B)`$ 大小的 KV cache。它不随上下文或生成长度扩展，因此不会让推理更受内存带宽限制。块大小 $`B`$ 可以依据给定内存和计算资源的性能最优性来调整。唯一的要求是 $`m\geq 16`$ ，因为 $`V`$ 沿 token 维度量化，而使用 NVFP4 格式时量化以 16 个为一组进行。【译注：原文写 $`m\geq 16`$ ，此处 $`m`$ 未定义，推测指 $`B`$ 。】

**ScaleSearchAttention 工作流。** 图 8 展示 ScaleSearchAttention 的实现与工作流，示例是预填充（prefill）阶段已处理 $`n`$ 个 token（满足 $`n\%B=B-1`$ ）的情形。对应这 $`n`$ 个 token 的混合精度 KV cache 把第一个块和不完整的最后一个块（含 $`B-1`$ 个 token）保持全精度，其余 KV cache 为 NVFP4 格式。量化后的 K 与量化后的 Q 用 nvFP4 Tensor Core 指令相乘，全精度矩阵乘法则用高精度矩阵乘指令完成。由于未量化的值不随上下文长度扩展，大多数计算都使用快速的 nvFP4 Tensor Core 完成，其以 FP32 累加结果。两个矩阵乘法的结果被拼接成 $`QK^{T}`$ ，用于通过 softmax 运算计算概率。P 矩阵被进一步量化，并与 V 进行混合精度乘法（与 $`QK^{T}`$ 类似）——唯一区别是 V 矩阵按行划分，因此 P 矩阵需要按列拆分，以执行部分的高精度与低精度矩阵乘法，再相加得到 $`PV`$ 矩阵。新采样 token 对应的 Key、Value 状态被分别拼接到不完整的未量化 K、V 块的末尾，然后完整的块被量化为 nvFP4 并存为压缩的 KV cache。由于所有矩阵都已量化且 nvFP4 Tensor Core 以 FP32 累加，因此不涉及反量化步骤。

## 5 实验

我们通过验证以下关于 ScaleSearch 改进的数值稳定性和极小开销的主张，来评估使用 ScaleSearch 的影响。首先，我们评估 ScaleSearch 在语言模型 PTQ 和扩散模型推理的超低精度注意力方面带来的质量提升。此外，我们对比其他低精度注意力方案的吞吐来基准测试 ScaleSearch，以说明其开销极小。最后，我们评估 ScaleSearchAttention 在语言模型上的表现。

### 5.1 ScaleSearch

*表 1：ScaleSearch 作为 PTQ 技术在若干通用能力基准上的评估，5 次运行的平均值（MMLU 只运行一次）。越高越好，粗体为最佳。括号内为标准差。*

| 模型 | 方法 | GPQA | MATH-500 | AIME-120 | MMLU |
|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | Baseline | 32.6 (3.2) | 64.6 (1.4) | 24.5 (2.3) | 48.0 |
| | NVFP4 | 30.4 (4.2) | 51.6 (2.9) | 18.7 (1.4) | 45.2 |
| | ScaleSearch | 31.3 (1.8) | 62.1 (1.9) | 19.8 (1.9) | 45.4 |
| Qwen3-8B | Baseline | 51.3 (3.8) | 72.8 (3.4) | 71.0 (3.0) | 79.7 |
| | NVFP4 | 42.4 (5.5) | 73.1 (4.3) | 63.7 (1.3) | 77.7 |
| | ScaleSearch | 49.9 (1.6) | 88.1 (0.6) | 63.0 (2.2) | 79.4 |

（粗体标记在原文 HTML 中未保留，无法从文本确认哪些单元格为粗体。）

**训练后量化。** 我们评估 ScaleSearch 作为离线训练后量化（PTQ）技术，用于 DeepSeek-R1-Distill-Qwen-1.5B（Guo et al., 2025）和 Qwen3-8B（Yang et al., 2025）。我们与基础模型以及用 TensorRT-Model-Optimizer（NVIDIA, 2025c）（ModelOpt）量化的 NVFP4 模型比较。对 ScaleSearch，我们修改 ModelOpt 的 NVFP4 量化路径来执行 ScaleSearch。我们使用五个通用能力基准（GPQA（Rein et al., 2023）、MATH-500（Hendrycks et al., 2021）、AIME-120（Jia, 2024）、MMLU（Hendrycks et al., 2020））。【译注：原文说“五个”，但只列出四个。】

GPQA 测试研究生水平的科学推理与多跳推断，凸显量化对领域知识的影响。AIME 和 MATH-500 聚焦高中数学，考验符号推理与精度。MMLU 涵盖历史、法律等多种学科，评估世界知识和解决问题的能力。

结果见表 1。

我们观察到，ScaleSearch 在所有基准上都优于 NVFP4，最多达 15 个百分点。在 NVFP4 更好的唯一一例（Qwen3-8B 上的 AIME-120）中，ScaleSearch 仍在一个标准差之内（我们认为这归因于这些基准固有的随机性）。值得注意的是，在未量化基线与 NVFP4 之间差距显著的基准上，ScaleSearch 缩小了这一差距（MATH-500 上 10.5，GPQA 上 7.5，MMLU 上 1.7）。这些趋势在不同模型规模上是一致的。

*表 2：在 SageAttention3 评估数据集（Zhang et al., 2025a）上，使用 SageAttention3 与 SageAttention3 + ScaleSearch 时 Mochi 与 CogVideoX 的质量（VQA-a、VQA-t、FScore）和视频–文本对齐（CLIPSIM、CLIP-T）。越高越好，粗体为最佳。*

| 模型 | 方法 | VQA-a ↑ | VQA-t ↑ | FScore ↑ | CLIPSIM ↑ | CLIP-T ↑ |
|---|---|---|---|---|---|---|
| Mochi | Full-Precision | 62.919 | 70.216 | 2.466 | 0.1834 | 0.9991 |
| | SageAttention3 | 49.635 | 55.738 | 1.874 | 0.1829 | 0.9988 |
| | SageAttention3 + ScaleSearch | 57.424 | 70.362 | 2.143 | 0.1826 | 0.9989 |
| CogvideoX | Full-Precision | 74.969 | 75.345 | 5.969 | 0.1850 | 0.9976 |
| | SageAttention3 | 72.915 | 74.912 | 5.118 | 0.1845 | 0.9973 |
| | SageAttention3 + ScaleSearch | 75.753 | 75.873 | 5.402 | 0.1833 | 0.9974 |

**扩散推理注意力。** 我们还评估了 ScaleSearch 与 SageAttention3（Zhang et al., 2025a）结合用于端到端视频扩散模型推理的质量。我们在 Mochi（Team, 2024）和 CogvideoX-2B（Yang et al., 2024c）中比较带与不带 ScaleSearch 的 SageAttention3（Zhang et al., 2025a），用 CLIPSIM 和 CLIP-Temp（CLIP-T）衡量文本到视频的对齐，用 VQA-a、VQA-t 和 FScore 衡量质量与一致性。我们在 SageAttention3 评估数据集（Zhang et al., 2025a）上评估这些模型。

如表 2 所示，ScaleSearch 在 VQA-a、VQA-t 和 FScore 上改善了 Mochi 和 CogVideoX 相对于 SageAttention3 的质量，同时在 CLIPSIM 和 CLIP-T 上持平。与 PTQ 结果类似，我们观察到：在 SageAttention3 已接近全精度注意力的指标（如 CLIPSIM 和 CLIP-T）上，ScaleSearch 与朴素的 SageAttention3 持平。然而，在 SageAttention3 相对全精度注意力表现吃力的指标（如 VQA-a、VQA-t、FScore）上，加入 ScaleSearch 能显著提升质量。

*表 3：Wikitext-2 测试集上的困惑度评估。越低越好，粗体为最佳。*

| 方法 | Llama 3.1 8B | Llama 3.1 70B | Qwen3 4B | Qwen3 8B |
|---|---|---|---|---|
| FullPrec | 5.4837 | 2.5554 | 11.1327 | 8.3013 |
| naive-FP4 | 5.9988 | 3.4000 | 11.5258 | 8.4429 |
| naive-FP4 + ScaleSearch | 5.8330 | 3.3441 | 11.3618 | 8.4378 |
| SA3 | 5.9542 | 3.3899 | 11.3672 | 8.4575 |
| SA3 + ScaleSearch | 5.8060 | 3.2972 | 11.2441 | 8.4181 |
| ScaleSearchAttention | 5.4977 | 2.6348 | 11.2088 | 8.3018 |

*表 4：Llama 3.1 8B Instruct 模型在 GPQA:diamond 上的语言基准评估。粗体为最佳。*

| 方法 | 准确率 |
|---|---|
| FullPrec | 31.81 |
| SA3 | 26.26 |
| ScaleSearchAttention | 32.32 |

*表 5：ScaleSearchAttention（SSA）变体的消融分析。注：w/o 表示去掉。*

| 方法 | PPL |
|---|---|
| SSA | 5.4977 |
| SSA w/o ScaleSearch | 5.5024 |
| SSA w/o IP and Magnitude Reduction | 5.5283 |
| SSA w/o Mixed-precision KV cache | 5.5768 |

### 5.2 ScaleSearchAttention

本节中，我们使用基于 PyTorch（Meta）构建的模拟量化框架评估 ScaleSearchAttention。我们测试量化与未量化模型的任务无关 PPL。

**困惑度。** 我们使用 Llama 3.1 8B、Llama 3.1 70B（Dubey et al., 2024）、Qwen3 4B 和 Qwen3 8B（Yang et al., 2025），在 Wikitext-2 数据集（Salesforce）的测试集上测量 token 困惑度。对 PPL 评估，我们与相应模型的完整原生精度（FullPrec）、原始 FP4 量化（Naive-FP4）（Alvarez et al., 2025）以及 SageAttention3（SA3）（Zhang et al., 2025a）比较。对于 SageAttention3，我们用自己的 FP4 模拟器模拟给定算法（其算法 1），因为所提供的代码在因果设置下数值不稳定。表 3 给出这些结果。ScaleSearchAttention 在所有模型上都优于 SageAttention3 和 Naive-FP4，并在 Llama 3.1 70B 模型上把 PPL 降低最多 22%。注意 ScaleSearchAttention 对更大的模型也带来显著提升，而量化通常对更大的模型影响较小（Liu et al., 2025）。

我们还用困惑度评估来研究把 ScaleSearch 加到朴素 NVFP4（naive-FP4）量化和 SageAttention3（SA3）之上的效果。Naive-FP4 是用 NVIDIA 提供的算法（Alvarez et al., 2025）对 $`Q,K,V,P`$ 做模拟量化。加入 ScaleSearch 后 SageAttention3 和 Naive-FP4 的 PPL 都有改善，验证了它在多种量化算法中的有效性与适用性。

**语言基准。** 我们进一步在 GPQA Diamond（Rein et al., 2023）基准上用 Llama 3.1 8B Instruct 模型评估我们的方法。与困惑度结果一致，ScaleSearchAttention 取得最佳性能，准确率 32.32，优于 SA3（26.26），并与全精度评估相当。

**ScaleSearchAttention 消融。** 我们还在第 5 号表（表 5）的消融分析中研究 ScaleSearchAttention 每个组件的重要性。完整的 ScaleSearchAttention 配置取得最低困惑度（5.4977），表明联合组合所有提出的组件是有效的。去掉 ScaleSearch 会导致明显下降（5.5024），凸显了最优微缩放的重要性。类似地，禁用重要性保持（IP）和幅值缩减会使困惑度进一步增加（5.5283），而去掉混合精度 KV cache 时性能下降最大（5.5768），凸显了它对保持注意力质量的关键贡献。【译注：原文把 IP 写作 importance preservation，与 4.2 节的 Incoherence Processing 不一致。】

### 5.3 开销与效率

本节中，我们通过评估 (i) 不同搜索范围下的量化开销，(ii) 注意力吞吐，(iii) 端到端生成延迟，来分析 ScaleSearch 的性能。

**量化开销。** 我们首先测量 ScaleSearch 在 FP32 到 NVFP4 量化期间引入的开销。实验在大小为 $`2048\times 2048`$ 的随机高斯矩阵上进行，以 vLLM 的量化实现为基线，在其上集成 ScaleSearch。如表 6 所示，基线量化耗时 0.0258 ms，而加入搜索范围受限为 $`[-1,1]`$ 的 ScaleSearch 后耗时增至 0.0328 ms（1.27$`\times`$ 开销）。把搜索扩展到完整范围 $`[-2,6]`$ 则为 0.0449 ms（1.74$`\times`$ 开销）。这表明 ScaleSearch 在量化期间引入的实际开销极小，同时在量化 MSE 上带来一致的改进。

*表 6：不同搜索范围下 ScaleSearch 的量化开销。*

| 方法 | 时间 (ms) | 开销 |
|---|---|---|
| FP32 → NVFP4 (baseline) | 0.0258 | 1.00× |
| + ScaleSearch ($`[-1,1]`$) | 0.0328 | 1.27× |
| + ScaleSearch ($`[-2,6]`$) | 0.0449 | 1.74× |

![图 9：我们把 SageAttention3（Zhang et al., 2025a）与 ScaleSearch 的组合，与其他超低精度技术（Zhang et al., 2024；Zhang et al.）、flash-attention（Shah et al., 2024）、xformers（Lefaudeux et al., 2022）和 eager torch 做基准比较，输入数据类型为 bfloat16。我们发现 ScaleSearch 对因果与非因果注意力的吞吐都没有显著影响，尤其是在较长序列长度下。（图中标题：RTX5090，Head dim = 128，bfloat16；左：causal = False，右：causal = True；纵轴 Speed (TOPS)；柱标注：非因果 32K 时 SageAttention3 703、SageAttention3+ScaleSearch 691；因果 32K 时 611、596。）](images/fig9_throughput.png)

**注意力吞吐。** 接下来，我们在受 SageAttention3（Zhang et al., 2025a）启发的实验设置下，评估 ScaleSearch 对注意力吞吐的影响。如图 9 所示，把 ScaleSearch 与 SageAttention3 结合，在因果和非因果设置下都达到与基线几乎相同的吞吐。特别是在长序列长度（32K）下，ScaleSearch 在非因果注意力中达到基线 TOPs 的最多 98.3%，在因果注意力中为 97.5%。这表明额外的缩放搜索并没有在关键的注意力核中引入有意义的运行时开销，尤其是在高吞吐场景。

**端到端延迟。** 最后，我们测量文本到视频生成模型的端到端延迟。如表 7 所示，SageAttention3 以及 SageAttention3 + ScaleSearch 与全精度注意力相比都显著降低延迟。重要的是，ScaleSearch 相比 SageAttention3 只引入了轻微增长（例如 Mochi 为 353.40 s 对 364.68 s，CogvideoX 为 61.72 s 对 63.09 s），证实在现实生成工作负载中它的开销极小。总体来看，这些结果表明 ScaleSearch 在数值性能上取得改进，而对系统效率的影响可以忽略。

*表 7：我们报告文本到视频生成模型 Mochi（Team, 2024）与 CogvideoX（Yang et al., 2024c）在十二个不同提示词上的平均端到端延迟（秒），分别使用全精度（bfloat16）注意力、SageAttention3（Zhang et al., 2025a）、以及带 ScaleSearch 的 SageAttention3。越低越好。粗体为最佳，下划线为次佳。*

| 模型 | 方法 | 端到端延迟 (s) |
|---|---|---|
| Mochi | Full-Precision | 503.38 |
| | SageAttention3 | 353.40 |
| | SA3 + ScaleSearch | 364.68 |
| CogvideoX | Full-Precision | 91.67 |
| | SageAttention3 | 61.72 |
| | SA3 + ScaleSearch | 63.09 |

## 6 结论

本文提出 ScaleSearch，一种为 nvFP4 量化选择微块缩放值的技术。我们发现 ScaleSearch 降低量化误差，从而在语言建模和视频扩散的端到端质量上带来提升。

作为扩展，我们提出 ScaleSearchAttention，这是首个使用 ScaleSearch 对 KV cache 做 nvFP4 量化的注意力算法。我们希望这些方法能推动量化领域的进一步发展与创新。

## 参考文献

从略，见 <https://arxiv.org/abs/2605.12464>。

## 附录 A 幅值缩减变换的证明

设原始的查询和键矩阵为 $`Q,K\in\mathbb{R}^{B\times d}`$ 。

我们引入一对线性变换：

```math
Q^{\prime}=QR^{-T},\qquad K^{\prime}=KR,
```

其中 $`R\in\mathbb{R}^{d\times d}`$ 是可逆变换。

该变换保持注意力分数不变：

```math
Q^{\prime}{K^{\prime}}^{\top}=(QR^{-T})(KR)^{\top}=QR^{-T}R^{\top}K^{\top}=QK^{\top}.
```

设 $`Q`$ 与 $`K`$ 的二阶矩（或 Hessian）矩阵为：

```math
X=\mathbb{E}[Q^{\top}Q],\qquad Y=\mathbb{E}[K^{\top}K],
```

它们刻画了 $`Q`$ 和 $`K`$ 沿各特征方向的能量分布。

施加重参数化 $`R`$ 之后，变换后的查询与键的平均平方幅值变为：

```math
\mathbb{E}[\|Q^{\prime}\|^{2}]=\mathrm{tr}(R^{-1}XR^{-T}),\qquad\mathbb{E}[\|K^{\prime}\|^{2}]=\mathrm{tr}(R^{\top}YR).
```

为了联合最小化它们的总体能量（从而最小化量化误差），我们最小化这两个量的乘积：

```math
\min_{R}\;\mathrm{tr}(R^{-1}XR^{-T})\cdot\mathrm{tr}(R^{\top}YR).\qquad(1)
```

我们用奇异值分解（SVD）解析地求解 (1)。令

```math
X^{1/2}Y^{1/2}=USV^{\top}
```

为对称半正定矩阵乘积 $`X^{1/2}Y^{1/2}`$ 的 SVD，其中 $`U,V`$ 为正交矩阵， $`S=\mathrm{diag}(s_{i})`$ 包含奇异值。【译注：两个半正定矩阵的乘积一般不对称，原文表述如此。】

把最优变换定义为：

```math
R=Y^{-1/2}VS^{1/2},\qquad R^{-1}=S^{-1/2}V^{\top}Y^{1/2}.
```

使得两个迹相等：

```math
\begin{aligned}
\mathrm{tr}(R^{-1}XR^{-T})&=\mathrm{tr}\!\left(S^{-1/2}V^{\top}Y^{1/2}XY^{1/2}VS^{-1/2}\right)\\
&=\mathrm{tr}(S),\\
\mathrm{tr}(R^{\top}YR)&=\mathrm{tr}\!\left(S^{1/2}V^{\top}Y^{-1/2}YY^{-1/2}VS^{1/2}\right)\\
&=\mathrm{tr}(S).
\end{aligned}
```

因此，最小化后的联合能量为：

```math
\mathrm{tr}(R^{-1}XR^{-T})\cdot\mathrm{tr}(R^{\top}YR)=\left(\mathrm{tr}(S)\right)^{2}.
```

这是 (1) 可达到的最小值，对应的 $`R`$ 使 $`X`$ 与 $`Y`$ 的谱基达到最优对齐。
