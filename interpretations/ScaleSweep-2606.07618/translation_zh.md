> 中文翻译（CC BY 4.0，忠实翻译）。原文：Li Lin, Xiaojun Wan, *ScaleSweep: Accurate NVFP4 Post-Training Quantization of LLMs via Block Scale Initialization*, arXiv:2606.07618v1 [cs.LG], 2026-05-30。原文许可：CC BY 4.0。本文为逐节忠实翻译，公式与表格数字保持原样，参考文献列表保留原文。

# ScaleSweep：通过块缩放因子初始化实现 LLM 的高精度 NVFP4 训练后量化

Li Lin、Xiaojun Wan

北京大学王选计算机研究所

efsotr_l@stu.pku.edu.cn, wanxiaojun@pku.edu.cn

## 摘要

NVFP4 是近期推出的、有硬件支持的 FP4 格式，它通过细粒度的块缩放因子（block scale）提升 4 比特量化的保真度。然而，现有的 NVFP4 缩放因子初始化方法仍主要依赖 AbsMax 初始化，与最优解之间存在明显差距。为此，我们提出 ScaleSweep，一种简单而高效的缩放因子优化方法：它遍历所有可行的块缩放因子候选值，并选出使目标函数最小的那个。我们进一步对 NVFP4 量化进行了理论分析，针对原始张量与量化重建张量之间的均方误差（MSE）和加权均方误差（WMSE），推导出所需遍历范围的下界和上界。所提出的界大幅缩小了遍历空间，同时保留了最优候选值，使其相对于基线量化算子的开销可以忽略不计。

在 Llama 和 Qwen 模型上的实验表明，ScaleSweep 相比现有初始化方法持续提升量化性能，并进一步缩小与全精度的差距。特别地，在对权重、激活、KV cache 和 query 状态进行激进的端到端量化时，ScaleSweep 仍能保留超过 93% 的全精度性能。

## 1 引言

近年来，大语言模型（LLM）的进步显著增加了部署时的内存占用、带宽需求和计算成本。因此，训练后量化（PTQ）（Krishnamoorthi, 2018）已成为高效推理的关键途径，它无需重训练或完整微调即可实现模型压缩（Frantar et al., 2023; Xiao et al., 2023; Ashkboos et al., 2024; Liu et al., 2025; Hu et al., 2025）。在各种低精度量化方案中，NVFP4 尤其引人注目：它将 FP4 E2M1 格式与 FP8 微块缩放因子以及张量级全局缩放因子相结合，并在 NVIDIA Blackwell GPU 上获得原生支持（Alvarez et al., 2025）。这种组合降低了内存和带宽需求，同时相比纯整数格式保留了更大的数值灵活性（Chen et al., 2025; Egiazarian et al., 2026）。NVFP4 的 FP8 微块缩放设计使得在激进压缩下进行实用的低比特 LLM 推理成为可能，也使缩放因子优化在细粒度低精度量化中日益关键。

尽管 NVFP4 有诸多优势，现有 PTQ 方法在该格式下表现不一。一些方法，如 GPTQ（Frantar et al., 2023）和 SmoothQuant（Xiao et al., 2023），仍可用于 NVFP4，而基于旋转的方法（Ashkboos et al., 2024; Liu et al., 2025）则可能导致性能下降（Egiazarian et al., 2026）。这种差异源于 NVFP4 与传统 INT4 量化的两个关键区别：使用微块缩放，以及使用 FP4 数据类型。针对 INT 量化已有多种缩放因子初始化技术（Zhang and Shrivastava, 2025; Lin et al., 2026），但由于 NVFP4 的两级缩放结构，它们无法直接适用。现有 NVFP4 初始化方法仍主要依赖基于 AbsMax 的启发式，包括 4/6 策略（Cook et al., 2026），它们与最优解之间仍存在明显差距。这些特点使得 NVFP4 中的缩放因子优化和误差分布与 INT4 以及单级 FP 量化都有本质不同，从而促使我们设计专门针对 NVFP4 的缩放因子优化方法。

![图 1：在不同 NVFP4 块大小下，使用 AbsMax、4/6、ScaleSweep 以及 FP8 量化后的最优 FP32 缩放因子时，原始张量与量化重建张量之间的归一化 MSE 和 WMSE，及其相对于最优 FP32 块缩放因子的相对差距。定义见第 3 节。](images/fig1_nmse_gap.png)

*图 1：在不同 NVFP4 块大小下，使用 AbsMax、4/6、ScaleSweep 以及 FP8 量化后的最优 FP32 缩放因子时，原始张量与量化重建张量之间的归一化 MSE 和 WMSE，及其相对于最优 FP32 块缩放因子的相对差距。定义见第 3 节。*

AbsMax 和 4/6 等现有 NVFP4 缩放因子初始化策略依赖基于 FP4 最大可表示值的简单启发式。然而，如图 1 所示，在不同块大小下，它们与经 FP8 量化的最优 FP32 块缩放因子¹相比仍有明显差距。这一观察表明，FP8 块缩放因子的选择仍有很大的改进空间。由于可表示的 FP8 缩放因子数量非常有限，穷举式缩放因子遍历在计算上是可行的。为此，我们提出 ScaleSweep，一种面向 NVFP4 的缩放因子遍历方法，专为带 FP8 块缩放因子的 FP4 量化设计。对于 FP4 量化，我们进一步在 MSE 和 WMSE 两种目标下对块缩放因子优化给出理论分析。特别地，通过理论分析与计算机辅助分析，我们推导出 FP8 块缩放因子最优值有理论依据的下界和上界，从而将可行遍历范围缩小到 FP8 比特模式空间中一个紧凑的局部邻域，实现高效的缩放因子遍历。我们在难度逐步增加的量化设置下评估 ScaleSweep，包括权重-激活量化、权重-激活加 KV cache 量化，以及权重-激活加 KV cache 与 query 状态同时量化。在所有设置下，ScaleSweep 在 NVFP4 上总体取得了比现有初始化方法更强的精度恢复。

¹ 对于 MSE 和 WMSE 两种目标，最优 FP32 块缩放因子都可以以较低的计算复杂度精确求解，细节见附录 C。

我们的主要贡献总结如下：

- 我们分析了带 FP8 块缩放因子的 FP4 量化，并在 MSE 和 WMSE 目标下推导出最优块缩放因子的下界和上界。
- 基于所推导的界，我们提出 ScaleSweep，一种面向 NVFP4 的校准方法，它将 FP8 块缩放因子的优化限制在比特模式空间的一个紧凑区间内，能为 RTN 和 GPTQ 流程实现高效的缩放因子选择。
- 我们在 Llama 和 Qwen 模型上验证了 ScaleSweep 在权重-激活、KV cache 和 query 状态量化设置下的有效性：ScaleSweep 总体上优于现有初始化方法，在最激进的设置下可恢复 BF16 性能的 $`93`$ – $`95\%`$ ，同时相比 vLLM 中默认的 NVFP4 量化算子，引入的算子开销可以忽略。

## 2 相关工作

**整数量化。** 针对整数量化的训练后量化已被广泛研究，用于高效的大语言模型（LLM）推理。GPTQ（Frantar et al., 2023）通过利用近似二阶信息的逐层重建来改进低比特量化，而 SmoothQuant（Xiao et al., 2023）通过权重与激活之间的平滑变换缓解激活离群值。更近期的工作通过在量化前重塑张量分布进一步改进低比特量化。QuaRot（Ashkboos et al., 2024）应用随机 Hadamard 旋转消除激活离群值，支持旋转后 LLM 的 4 比特推理；SpinQuant（Liu et al., 2025）学习旋转变换，使张量与低比特量化网格更好对齐；OSTQuant（Hu et al., 2025）结合正交变换与缩放变换，通过更好的分布拟合来改进量化。这些方法共同表明，减少离群值、平滑不利于量化的分布，是实现精确低比特 INT PTQ 的核心，其中 Hadamard、旋转和正交变换已成为越来越重要的技术。

**FP4 量化。** FP4 量化近来已成为高效低精度 LLM 推理的重要方向，特别是 NVIDIA 推出 NVFP4 格式（Alvarez et al., 2025）之后。近期研究已开始在预训练与训练后两种设置下探索 FP4 量化。NVIDIA 的 NVFP4 预训练工作证明了使用 NVFP4 精度训练大语言模型的可行性（NVIDIA et al., 2026），而 TetraJet-v2（Chen et al., 2026）通过解决低精度训练中的权重振荡和离群值问题，进一步提升了 NVFP4 训练精度。在缩放因子初始化方面，4/6（Cook et al., 2026）扩展了 AbsMax 缩放：它额外评估一个把块最大值映射到 4（而非 6）的缩放因子，并选择误差更低的量化结果。MR-GPTQ（Egiazarian et al., 2026）表明，在 NVFP4 量化下直接应用 QuaRot 和 SpinQuant 等旋转变换可能降低性能，并转而在 GPTQ 之上为硬件支持的 FP4 格式提出微旋转（micro-rotation）。这些结果表明，FP4 量化需要针对浮点码本和微缩放结构量身定制的技术，特别是在缩放因子选择和格式感知的重建方面，而不是直接复用 INT4 量化方法。

## 3 预备知识

### 3.1 符号

令 $`[N]`$ 表示索引集合 $`\lbrace 0,1,2,\dots,N-1\rbrace`$ 。对于大小为 $`n`$ 的原始张量 $`x`$ 及其重建张量 $`\hat{x}`$ ，均方误差（MSE）和归一化均方误差（NMSE）分别定义为 $`\mathrm{MSE}(x,\hat{x})=\|x-\hat{x}\|_{2}^{2}/n`$ 和 $`\mathrm{NMSE}(x,\hat{x})=\|x-\hat{x}\|_{2}^{2}/\|x\|_{2}^{2}`$ 。给定逐元素的权重张量 $`w`$ ，加权均方误差（WMSE）和归一化加权均方误差（NWMSE）分别定义为 $`\mathrm{WMSE}(x,\hat{x},w)=(\sum_{i}w_{i}(x_{i}-\hat{x}_{i})^{2})/(\sum_{i}w_{i})`$ 和 $`\mathrm{NWMSE}(x,\hat{x},w)=(\sum_{i}w_{i}(x_{i}-\hat{x}_{i})^{2})/(\sum_{i}w_{i}x_{i}^{2})`$ 。

对于数值格式 $`\mathcal{F}`$ ，令 $`\mathcal{G}_{\mathcal{F}}`$ 表示其可表示值集合。特别地， $`\mathcal{G}_{\mathrm{FP4}}`$ 、 $`\mathcal{G}_{\mathrm{FP8}}`$ 和 $`\mathcal{G}_{\mathrm{FP32}}`$ 分别表示 FP4 E2M1、FP8 E4M3 和 FP32 的可表示值集合，其中 $`\mathcal{G}_{\mathrm{FP4}}`$ 和 $`\mathcal{G}_{\mathrm{FP8}}`$ 也称为量化网格。

对于 $`x\in\mathbb{R}`$ ，令 $`\left\lfloor x\right\rceil_{\mathcal{F}}`$ 表示将 $`x`$ 舍入到 $`\mathcal{G}_{\mathcal{F}}`$ 中最近的值，令 $`\left\lfloor x\right\rfloor_{\mathcal{F}}`$ 表示将 $`x`$ 向下舍入到 $`\mathcal{G}_{\mathcal{F}}`$ 中不超过 $`x`$ 的最大值，令 $`\left\lceil x\right\rceil_{\mathcal{F}}`$ 表示将 $`x`$ 向上舍入到 $`\mathcal{G}_{\mathcal{F}}`$ 中不小于 $`x`$ 的最小值。

对于缩放因子为 $`s`$ 的 FP4 量化，定义缩放格式 $`\mathrm{FP4}(s)`$ 为按 $`s`$ 缩放后的标准 FP4 格式。其可表示值集合为

```math
\mathcal{G}_{\mathrm{FP4}(s)}=\lbrace s\cdot v\mid v\in\mathcal{G}_{\mathrm{FP4}}\rbrace. \qquad(1)
```

令 $`\mathbf{w}\in\mathbb{R}_{\geq 0}^{n}`$ 表示非负权重。缩放因子 $`s`$ 下的加权量化损失为

```math
\mathcal{L}(s;\mathbf{x},\mathbf{w})=\sum_{i=0}^{n-1}w_{i}\left(x_{i}-\left\lfloor x_{i}\right\rceil_{\mathrm{FP4}(s)}\right)^{2}. \qquad(2)
```

当 $`\mathbf{w}=\mathbf{1}`$ 时，该目标退化为无加权损失

```math
\mathcal{L}(s;\mathbf{x})=\sum_{i=0}^{n-1}\left(x_{i}-\left\lfloor x_{i}\right\rceil_{\mathrm{FP4}(s)}\right)^{2}. \qquad(3)
```

为简便起见，在上下文清楚时，两种形式都记作 $`\mathcal{L}`$ 。

### 3.2 NVFP4 量化

NVFP4 将 FP4 值与两级缩放相结合，以在低比特宽度约束下提升量化保真度。NVFP4 使用的 FP4 格式遵循 OCP 微缩放格式规范（Open Compute Project, 2023），其可表示值为

```math
\mathcal{G}_{\mathrm{FP4}}=\lbrace 0,\pm 0.5,\pm 1,\pm 1.5,\pm 2,\pm 3,\pm 4,\pm 6\rbrace. \qquad(4)
```

给定输入张量 $`\mathbf{x}\in\mathbb{R}^{N}`$ ，NVFP4 将其表示为 $`(\mathbf{q},\mathbf{s},S)`$ ，其中 $`\mathbf{q}\in\mathcal{G}_{\mathrm{FP4}}^{N}`$ 表示 FP4 值， $`\mathbf{s}\in\mathcal{G}_{\mathrm{FP8}}^{N/16}`$ 表示每 16 个元素共享的 FP8 E4M3 微块缩放因子， $`S\in\mathcal{G}_{\mathrm{FP32}}`$ 表示全局 FP32 缩放因子。重建张量 $`\hat{\mathbf{x}}`$ 按下式计算：

```math
\hat{x}_{i}=q_{i}\cdot s_{\lfloor i/16\rfloor}\cdot S. \qquad(5)
```

对于 NVFP4 量化，一种被广泛采用的初始化策略是 AbsMax（NVIDIA et al., 2026）：

```math
S=\frac{\max_{i}|x_{i}|}{448\cdot 6}, \qquad(6)
```

```math
s_{k}=\left\lfloor\frac{\max_{\lfloor i/16\rfloor=k}|x_{i}|}{S\cdot 6}\right\rceil_{\mathrm{FP8}},\ k\in[N/16], \qquad(7)
```

```math
q_{i}=\left\lfloor\frac{x_{i}}{S\cdot s_{\lfloor i/16\rfloor}}\right\rceil_{\mathrm{FP4}},\ i\in[N], \qquad(8)
```

其中 $`448`$ 和 $`6`$ 分别是 FP8 E4M3 和 FP4 E2M1 的最大可表示幅值。

## 4 方法

### 4.1 优化目标

**MSE 目标。** 对于权重张量 $`W\in\mathbb{R}^{d_{\mathrm{in}}\times d_{\mathrm{out}}}`$ ，NVFP4 量化下的重建保真度自然可以用 MSE 目标度量。由此得到的优化目标为

```math
\mathcal{L}_{\mathrm{NVFP4}}^{\mathrm{MSE}}(\mathbf{s},S;W)=\sum_{i=0}^{d_{\mathrm{in}}/16-1}\sum_{j=0}^{d_{\mathrm{out}}-1}\mathcal{L}\left(s_{i,j}\cdot S;\,W_{16i:16(i+1),\,j}\right). \qquad(9)
```

**WMSE 目标。** 对于权重量化，重建误差不仅取决于权重张量本身，还取决于经过线性层传播的输入激活。考虑线性层的局部重建误差

```math
\|XW-X\hat{W}\|_{F}^{2}=\mathrm{tr}\left((W-\hat{W})^{T}X^{T}X(W-\hat{W})\right), \qquad(10)
```

其中 $`X\in\mathbb{R}^{T\times d_{\mathrm{in}}}`$ 是输入激活矩阵， $`\hat{W}\in\mathbb{R}^{d_{\mathrm{in}}\times d_{\mathrm{out}}}`$ 是量化后的权重张量。

直接优化式 (10) 对量化参数优化并不现实，因为完整的 Gram 矩阵 $`X^{T}X`$ 会耦合不同输入通道上的量化误差。因此，我们采用模型压缩与量化中常用的对角近似（LeCun et al., 1989; Guo et al., 2022; Liu et al., 2024），只保留 $`X^{T}X`$ 的对角项。在该近似下，重建目标变为

```math
\sum_{i=0}^{d_{\mathrm{in}}-1}\sum_{j=0}^{d_{\mathrm{out}}-1}\mathrm{Imp}_{i}\left(W_{i,j}-\hat{W}_{i,j}\right)^{2}, \qquad(11)
```

其中第 $`i`$ 个输入通道的重要性分数定义为

```math
\mathrm{Imp}_{i}=(X_{:,i})^{T}X_{:,i}=\|X_{:,i}\|_{2}^{2}. \qquad(12)
```

由此自然得到 NVFP4 量化的如下 WMSE 目标：

```math
\mathcal{L}_{\mathrm{NVFP4}}^{\mathrm{WMSE}}(\mathbf{s},S;W,\mathrm{Imp})=\sum_{i=0}^{d_{\mathrm{in}}/16-1}\sum_{j=0}^{d_{\mathrm{out}}-1}\mathcal{L}\left(s_{i,j}\cdot S;\,W_{16i:16(i+1),\,j},\mathrm{Imp}_{16i:16(i+1)}\right). \qquad(13)
```

类似地，对于线性层中的激活量化，每个输入通道的重要性分数可由关联权重矩阵中对应输入通道的平方范数得到。对于注意力算子中的 query 状态和 KV cache 量化，注意力输出计算为 $`\mathrm{softmax}(QK^{T})VW^{O}`$ ，其输入为 query 状态 $`Q`$ 、key cache $`K`$ 、value cache $`V`$ 以及输出投影矩阵 $`W^{O}`$ 。据此，query 状态 $`Q`$ 、key cache $`K`$ 和 value cache $`V`$ 的重要性分数，分别由 $`K`$ 、 $`Q`$ 和 $`W^{O}`$ 的输入通道平方范数得到。

### 4.2 ScaleSweep

#### 4.2.1 全局缩放因子的选择

如式 (9) 和式 (13) 所示，一旦固定全局缩放因子，不同微块的优化就变得相互独立。NVFP4 的两级缩放机制可以解释为一种双重量化：块缩放因子被量化为 FP8 值，而全局缩放因子充当相应的 FP8 量化缩放因子。此前对 FP8 量化的分析（Kuzmin et al., 2022; Micikevicius et al., 2022）表明，FP8 引入的量化误差相对较小。因此，只需选择一个能为块缩放因子优化保留足够动态范围的全局缩放因子即可。遵循 Cook et al. (2026)，我们设

```math
S=\frac{\max_{i}|x_{i}|}{256\cdot 6}. \qquad(14)
```

如图 2 所示，不同的全局缩放因子选择，对 AbsMax 和 ScaleSweep 的归一化 MSE 都只产生很小的差异。

![图 2：NVFP4 在不同全局缩放因子下，原始张量与量化重建张量之间的归一化 MSE，分别使用 AbsMax 和 ScaleSweep。](images/fig2_global_scale.png)

*图 2：NVFP4 在不同全局缩放因子下，原始张量与量化重建张量之间的归一化 MSE，分别使用 AbsMax 和 ScaleSweep。*

| $`b`$ | $`\sup`$ | $`\Delta`$ | $`b`$ | $`\sup`$ | $`\Delta`$ |
|---|---|---|---|---|---|
| $`000_{2}`$ | $`0\,111_{2}`$ | $`7`$ | $`100_{2}`$ | $`1\,011_{2}`$ | $`7`$ |
| $`001_{2}`$ | $`1\,000_{2}`$ | $`7`$ | $`101_{2}`$ | $`1\,100_{2}`$ | $`7`$ |
| $`010_{2}`$ | $`1\,001_{2}`$ | $`7`$ | $`110_{2}`$ | $`1\,100_{2}`$ | $`6`$ |
| $`011_{2}`$ | $`1\,010_{2}`$ | $`7`$ | $`111_{2}`$ | $`1\,101_{2}`$ | $`6`$ |

*表 1：E4M3 中 $`\alpha=\frac{12}{7}`$ 时的比特模式上界。这里 $`b`$ 表示 $`s_{\mathrm{base}}^{\mathrm{FP8}}`$ 的尾数位， $`\sup`$ 表示进位位与最大可能的 $`\left\lfloor\frac{12}{7}s_{\mathrm{base}}\right\rfloor_{\mathrm{E4M3}}`$ 的尾数位拼接后的结果， $`\Delta=\sup-b`$ 表示相对于 $`b`$ 的比特差上界。*

#### 4.2.2 块缩放因子优化

对于单个微块 $`\mathbf{x}=\lbrace x_{i}\rbrace_{i=0}^{n-1}`$ （ $`n=16`$ ），一旦固定全局缩放因子 $`S`$ ，就可以等价地在归一化张量 $`\mathbf{x}=\lbrace x_{i}/S\rbrace_{i=0}^{n-1}`$ 上进行优化，因为量化损失仅相差常数因子 $`S^{2}`$ 。

由于块缩放因子以 FP8 格式表示，正的有限可表示值只有 $`126`$ 个候选。因此，一个自然的策略是遍历所有候选缩放因子，选择使式 (2) 最小的那个。然而，遍历整个 FP8 缩放因子空间效率不高。为提高优化效率，需要为遍历范围推导更紧的下界和上界。为此，定义基础缩放因子为

```math
s_{\mathrm{base}}=\frac{\max_{i}|x_{i}|}{6},\quad s_{\mathrm{base}}^{\mathrm{FP8}}=\left\lfloor s_{\mathrm{base}}\right\rfloor_{\mathrm{FP8}}. \qquad(15)
```

**块缩放因子上界。**

**引理 4.1。** 若 $`s>\frac{\max_{i}|x_{i}|}{3.5}`$ ，则

```math
\mathcal{L}(s;\mathbf{x},\mathbf{w})\geq\mathcal{L}(s/2;\mathbf{x},\mathbf{w}). \qquad(16)
```

根据引理 4.1，当 $`s>\frac{12}{7}s_{\mathrm{base}}`$ 时，缩放因子 $`s`$ 不可能取得比 $`s/2`$ 更低的量化损失。因此，ScaleSweep 的上界设为 $`\frac{12}{7}s_{\mathrm{base}}`$ 。使用同样的技术，非 FP4 格式对应的上界可推导为基准缩放因子的 $`2\times`$ 。

**引理 4.2。** 在附录 A 中引入的 EeMm 浮点格式下，对任意 $`1\leq\alpha\leq 2`$ 和任意正数 $`x`$ ，以下不等式成立：

```math
I_{\mathrm{EeMm}}\left(\lfloor\alpha x\rfloor_{\mathrm{EeMm}}\right)-I_{\mathrm{EeMm}}\left(\lfloor x\rfloor_{\mathrm{EeMm}}\right)\leq\left\lceil\left(1-\frac{1}{\alpha}\right)2^{m+1}\right\rceil, \qquad(17)
```

其中 $`I_{\mathrm{EeMm}}(\cdot)`$ 表示 EeMm 值的浮点比特模式的整数解释。

当遍历上界设为 $`\frac{12}{7}s_{\mathrm{base}}`$ 时，比特模式空间中对应的上界为 $`I_{E4M3}\left(s_{\mathrm{base}}^{\mathrm{FP8}}\right)+7`$ 。该上界由引理 4.2 在 $`\alpha=\frac{12}{7}`$ 时得到，各尾数字段对应的上界汇总于表 1。

| $`b`$ | $`\inf`$ | $`\Delta`$ | $`b`$ | $`\inf`$ | $`\Delta`$ |
|---|---|---|---|---|---|
| $`000_{2}`$ | $`1\,101_{2}`$ | $`3`$ | $`100_{2}`$ | $`0\,010_{2}`$ | $`2`$ |
| $`001_{2}`$ | $`1\,111_{2}`$ | $`2`$ | $`101_{2}`$ | $`0\,011_{2}`$ | $`2`$ |
| $`010_{2}`$ | $`0\,000_{2}`$ | $`2`$ | $`110_{2}`$ | $`0\,100_{2}`$ | $`2`$ |
| $`011_{2}`$ | $`0\,001_{2}`$ | $`2`$ | $`111_{2}`$ | $`0\,100_{2}`$ | $`3`$ |

*表 2： $`n=16`$ 时 FP8 E4M3 微块缩放因子的比特模式下界。这里 $`b`$ 表示 $`s_{\mathrm{base}}^{\mathrm{FP8}}`$ 的尾数位， $`\inf`$ 表示借位位与最小可能的 $`\left\lceil\frac{4}{5}s_{\mathrm{base}}^{\mathrm{FP8}}\right\rceil_{\mathrm{E4M3}}`$ 的尾数位拼接后的结果， $`\Delta`$ 表示相对于 $`b`$ 的比特差上界。*

**块缩放因子下界。**

**引理 4.3。** 对于块大小 $`16`$ ，即 $`n=16`$ ，当 $`\frac{11}{7}s_{\mathrm{base}}^{\mathrm{FP8}}\leq 448`$ 时，有

```math
\arg\min_{s\in\mathcal{G}_{\mathrm{FP8}}}\mathcal{L}(s;\mathbf{x})\geq\frac{4}{5}s_{\mathrm{base}}^{\mathrm{FP8}}. \qquad(18)
```

对于 MSE 目标，基于引理 4.3，ScaleSweep 的下界可设为 $`\frac{4}{5}s_{\mathrm{base}}^{\mathrm{FP8}}`$ 。相应地，比特模式空间中的下界为 $`I_{\mathrm{E4M3}}\left(s_{\mathrm{base}}^{\mathrm{FP8}}\right)-3`$ ，各尾数字段对应的下界汇总于表 2。

对于 WMSE 目标，如果与 $`\max_{i}|x_{i}|`$ 相关联的权重足够小，最优缩放因子可以任意小。因此，ScaleSweep 凭经验将下界设为 $`\frac{1}{2}s_{\mathrm{base}}`$ ，相应的比特模式空间下界变为 $`I_{\mathrm{E4M3}}\left(s_{\mathrm{base}}^{\mathrm{FP8}}\right)-8`$ 。

总之，对于式 (3) 中的 MSE 目标，比特模式遍历空间以 $`I_{\mathrm{E4M3}}\left(s_{\mathrm{base}}^{\mathrm{FP8}}\right)`$ 为零点，偏移范围为 $`[-3,7]`$ 。对于式 (2) 中的 WMSE 目标，比特模式遍历空间同样以 $`I_{\mathrm{E4M3}}\left(s_{\mathrm{base}}^{\mathrm{FP8}}\right)`$ 为零点，但偏移范围为 $`[-8,7]`$ 。所有引理的证明见附录 B。

## 5 实验

### 5.1 实验设置

**模型与指标。** 我们评估四个指令微调的大语言模型：Llama-3.1-8B-Instruct、Llama-3.2-3B-Instruct（Meta AI, 2024a;b）、Qwen3-8B 和 Qwen3-4B（Yang et al., 2025）。所有 Qwen3 评测均在非思考（non-thinking）模式下进行。我们在五个基准上报告结果，以覆盖模型能力的不同方面：MMLU Pro 用于世界知识与推理，采用 5-shot 提示（Wang et al., 2024）；GSM8K 用于数学推理，采用 8-shot 思维链提示（Cobbe et al., 2021）；IFEval 用于指令遵循，采用 0-shot 设置（Zhou et al., 2023）；HellaSwag（HellaS）（Zellers et al., 2019）和 WinoGrande（WinoG）（Sakaguchi et al., 2021）用于常识推理与语言理解，采用 0-shot 设置。Avg 表示五个基准的平均分，Recovery (%) 表示相对于 BF16 基线的性能恢复率。

**量化设置。** 我们评估三种量化配置。第一种配置记为 WA，对权重和激活都应用 NVFP4 量化。第二种配置记为 WAKV，进一步将 NVFP4 量化扩展到 KV cache。第三种配置记为 WAKVQ，额外使用 NVFP4 量化 query 状态。这些配置共同构成了对模型各组成部分逐步更全面地进行 NVFP4 量化的渐进式评估。所有实验均在 NVIDIA L40 GPU 上通过模拟量化（simulation quantization）进行。

**基线与初始化方法。** 我们在 RTN 和 GPTQ（Frantar et al., 2023）两种训练后量化框架下评估 ScaleSweep，其中 GPTQ 采用静态激活重排序。校准使用从 RedPajama（Weber et al., 2024）采样的 128 条长度为 2048 的序列。对于缩放因子初始化与优化基线，我们与 AbsMax 和 4/6（Cook et al., 2026）进行比较。更多实现细节见附录 D。

![图 3：ScaleSweep 在 MSE 和 WMSE 目标下，不同比特模式空间上下界的热力图。MSE[l,r] 和 WMSE[l,r] 分别表示在 Llama-3.1-8B-Instruct 上使用 MSE 和 WMSE 目标、比特模式遍历界设为 [l,r] 的 ScaleSweep。](images/fig3_heatmap.png)

*图 3：ScaleSweep 在不同比特模式空间上下界下、MSE 和 WMSE 目标的热力图。 $`\mathrm{MSE}[l,r]`$ 和 $`\mathrm{WMSE}[l,r]`$ 分别表示在 Llama-3.1-8B-Instruct 上使用 MSE 和 WMSE 目标、比特模式遍历界设为 $`[l,r]`$ 的 ScaleSweep。*

### 表 3

| Setting | Method | Init Method | MMLU Pro | GSM8k | IFEval | HellaS | WinoG | Avg | Recovery (%) |
|---|---|---|---|---|---|---|---|---|---|
| - | BF16 | - | 46.59 | 84.69 | 73.94 | 79.53 | 73.80 | 71.71 | 100 |
| WA | RTN | AbsMax | 41.48 | 78.32 | 69.69 | 77.91 | 72.53 | 67.99 | 94.81 |
| WA | RTN | 4/6 | 42.29 | 80.59 | 67.28 | 78.52 | 73.01 | 68.34 | 95.30 |
| WA | RTN | ScaleSweepMSE | 42.77 | 82.03 | 73.20 | 78.17 | 73.09 | 69.85 | 97.41 |
| WA | RTN | ScaleSweep | 43.09 | 79.68 | 70.79 | 78.27 | 72.45 | 68.86 | 96.03 |
| WA | GPTQ | AbsMax | 41.94 | 81.58 | 69.13 | 77.94 | 73.32 | 68.78 | 95.92 |
| WA | GPTQ | 4/6 | 42.46 | 80.67 | 70.98 | 78.01 | 73.24 | 69.07 | 96.33 |
| WA | GPTQ | ScaleSweepMSE | 43.03 | 81.43 | 69.13 | 78.19 | 74.11 | 69.18 | 96.47 |
| WA | GPTQ | ScaleSweep | 42.70 | 81.50 | 74.49 | 78.35 | 72.93 | 69.99 | 97.61 |
| WAKV | RTN | AbsMax | 38.21 | 76.95 | 68.95 | 77.31 | 71.35 | 66.55 | 92.81 |
| WAKV | RTN | 4/6 | 39.29 | 78.70 | 66.54 | 77.58 | 72.14 | 66.85 | 93.23 |
| WAKV | RTN | ScaleSweepMSE | 41.06 | 78.85 | 70.24 | 78.09 | 72.85 | 68.22 | 95.13 |
| WAKV | RTN | ScaleSweep | 41.29 | 79.91 | 69.69 | 78.12 | 72.53 | 68.31 | 95.26 |
| WAKV | GPTQ | AbsMax | 38.40 | 77.94 | 70.61 | 77.95 | 71.35 | 67.25 | 93.78 |
| WAKV | GPTQ | 4/6 | 40.26 | 80.06 | 69.13 | 77.78 | 72.22 | 67.89 | 94.68 |
| WAKV | GPTQ | ScaleSweepMSE | 40.86 | 79.45 | 70.61 | 77.71 | 72.22 | 68.17 | 95.07 |
| WAKV | GPTQ | ScaleSweep | 41.26 | 79.98 | 71.90 | 77.54 | 72.77 | 68.69 | 95.80 |
| WAKVQ | RTN | AbsMax | 34.04 | 69.90 | 70.61 | 76.99 | 70.88 | 64.48 | 89.93 |
| WAKVQ | RTN | 4/6 | 36.69 | 74.22 | 68.02 | 77.43 | 72.14 | 65.70 | 91.62 |
| WAKVQ | RTN | ScaleSweepMSE | 37.86 | 74.98 | 69.32 | 77.38 | 71.59 | 66.23 | 92.35 |
| WAKVQ | RTN | ScaleSweep | 39.72 | 77.33 | 69.13 | 77.43 | 71.27 | 66.98 | 93.40 |
| WAKVQ | GPTQ | AbsMax | 34.53 | 73.16 | 68.21 | 76.92 | 71.51 | 64.87 | 90.46 |
| WAKVQ | GPTQ | 4/6 | 36.45 | 76.57 | 67.65 | 77.62 | 72.14 | 66.09 | 92.16 |
| WAKVQ | GPTQ | ScaleSweepMSE | 38.60 | 78.24 | 68.58 | 77.42 | 72.06 | 66.98 | 93.41 |
| WAKVQ | GPTQ | ScaleSweep | 39.67 | 77.33 | 70.24 | 77.67 | 71.82 | 67.35 | 93.92 |

*表 3：在 Llama-3.1-8B-Instruct 上，ScaleSweep 与基线初始化方法在不同设置下于 RTN 和 GPTQ 中的比较结果。*

### 5.2 结果

如表 3 以及附录 E 中的表 8、表 9 所示，ScaleSweep 与 ScaleSweep$`_{\mathrm{MSE}}`$ 在不同的 NVFP4 量化设置下都取得了有竞争力的性能，并且在多数情况下，相比 AbsMax 和 4/6 初始化进一步缩小了与 BF16 基线的差距。此外，在多数设置中，ScaleSweep 相比 ScaleSweep$`_{\mathrm{MSE}}`$ 持续取得进一步提升。在 WA 设置下，基线初始化方法已经取得不错的性能，而 ScaleSweep 仍能为 RTN 和 GPTQ 量化都带来额外提升。特别是在 Qwen3-8B 上，ScaleSweep 将恢复率进一步提升到 $`99.50\%`$ 。在 WAKV 设置下，ScaleSweep 在已具有竞争力的基线之上继续带来增量收益，多数情况下，在不同模型和量化后端上恢复率提升约 $`1\%`$ 至 $`2\%`$ 。在更具挑战性的 WAKVQ 设置下，随着量化难度增加，ScaleSweep 表现出更强的鲁棒性，同时在不同模型上保持较高的恢复率。特别是，Llama-3.2-3B-Instruct 在 RTN 和 GPTQ 量化下都保持至少 $`93\%`$ 的恢复率，而 Qwen3-4B 则始终达到至少 $`94.5\%`$ 。这些结果表明，ScaleSweep 在日益激进的量化设置下依然有效。

**遍历范围。** 我们进一步评估 ScaleSweep 在 MSE 和 WMSE 两种目标下不同上下界的影响。如图 3 所示，更窄的遍历范围并不一定导致更差的性能，偶尔还能取得略好的结果。明显的退化仅出现在更激进的量化设置中。这一现象表明，ScaleSweep 所使用的局部代理指标不能完美刻画最终的下游性能，这仍是未来研究的重要方向。

| Setting | Method | Dataset | GSM8k | Avg |
|---|---|---|---|---|
| WA | GPTQ | RedPajama | 81.50 | 69.99 |
| | | GSM8k | 83.47 | 70.78 |
| WAKV | GPTQ | RedPajama | 79.98 | 68.69 |
| | | GSM8k | 81.88 | 68.84 |
| WAKVQ | GPTQ | RedPajama | 77.33 | 67.35 |
| | | GSM8k | 80.21 | 67.79 |

*表 4：在 Llama-3.1-8B-Instruct 上，使用 RedPajama 和 GSM8K 训练集作为校准数据集时，ScaleSweep 在不同设置下的比较结果。*

**校准数据。** 我们进一步评估在使用 ScaleSweep 的 GPTQ 中，以 GSM8K 训练集而非 RedPajama 作为校准数据集的影响。如表 4 所示，在量化日益激进时，GSM8K 上的性能优势变得更加明显，在 WAKVQ 设置下带来约 $`3`$ 个点的提升。在五个评估基准上，平均性能也有小幅提升，这主要归因于 GSM8K 上的增益，而其余四个基准上的结果基本保持一致。

![图 4：在 Llama-3.1-8B-Instruct 上，ScaleSweep、初始化基线以及 FP8 量化后的最优 FP32 缩放因子，在权重量化和激活量化的 MSE 和 WMSE 上相对于最优 FP32 块缩放因子的性能差距（%）。对于权重量化和激活量化，结果均在每个 Transformer 块内对所有被量化张量取平均。](images/fig4_error_gap.png)

*图 4：在 Llama-3.1-8B-Instruct 上，ScaleSweep、初始化基线以及 FP8 量化后的最优 FP32 缩放因子，在权重量化和激活量化的 MSE 和 WMSE 上相对于最优 FP32 块缩放因子的性能差距（%）。对于权重量化和激活量化，结果均在每个 Transformer 块内对所有被量化张量取平均。*

**量化误差分析。** 我们评估不同初始化方法相对于各层最优 FP32 块缩放因子的量化误差。如图 4 以及附录 E 中的图 6 所示，ScaleSweep 相比 AbsMax 和 4/6 取得了显著改进，并且在多数情况下甚至优于 FP8 量化后的最优 FP32 缩放因子。对于 MSE 目标，ScaleSweep 在几乎所有情况下相对差距都低于 $`10\%`$ 。对于 WMSE 目标，在权重量化、激活量化和 value cache 量化中，相对差距在几乎所有情况下同样保持在 $`10\%`$ 以下。

![图 5：在隐藏维度为 8192、NVIDIA RTX PRO 6000 Blackwell GPU 上，不同批大小下 NVFP4 量化算子的延迟对比。](images/fig5_latency.png)

*图 5：在隐藏维度为 8192、NVIDIA RTX PRO 6000 Blackwell GPU 上，不同批大小下 NVFP4 量化算子的延迟对比。*

**开销分析。** 我们进一步为 ScaleSweep 和 ScaleSweep$`_{\mathrm{MSE}}`$ 实现了初步的 Triton 内核，并在 NVIDIA RTX PRO 6000 Blackwell GPU 上、隐藏维度 8192 的不同批大小下，与 vLLM 中默认的 NVFP4 量化算子进行比较。对比结果见图 5 和附录 E 中的表 7。ScaleSweep$`_{\mathrm{MSE}}`$ 的延迟与 vLLM 默认算子几乎相同，而 ScaleSweep 仅产生约 $`1.37\times`$ 的更高延迟，表明在实际推理中的开销可以忽略。由于这些算子是访存受限的，通过内核融合进一步优化仍然可行。

## 6 结论

本文提出 ScaleSweep，一种针对 NVFP4 量化中 FP8 块缩放因子的缩放因子遍历方法，可与 RTN 和 GPTQ 等现有 PTQ 方法无缝集成。据我们所知，我们的工作首次在 NVFP4 量化中，针对 MSE 和 WMSE 两种目标推导出块缩放因子优化的下界和上界。基于这些界，ScaleSweep 将遍历范围限制在 FP8 比特模式空间中一个有理论依据的局部邻域。实验结果表明，ScaleSweep 在权重-激活量化中持续优于现有初始化基线，并在涉及 KV cache 量化和 query 状态量化的更激进设置下进一步提升性能。进一步的实验表明，ScaleSweep 在推理时引入的开销可以忽略。

## 局限性

本工作聚焦于 NVFP4 量化的缩放因子优化。因此，评估仅限于 NVFP4 设置，可能无法直接推广到其他低精度格式或具有不同缩放结构的量化方案。此外，量化的效果会随模型特性和校准数据分布而变化，ScaleSweep 在更广泛应用场景中的表现仍有待进一步研究。

## 伦理考量

本工作不涉及伦理问题。本研究中使用的所有大语言模型和数据集均公开可得，并严格按照其许可证仅用于研究目的。我们仔细检查了数据集，以避免包含个人可识别信息和冒犯性内容。AI 助手仅用于润色描述性文字和生成绘图代码。

## 参考文献

（保留原文，不翻译。）

- Alvarez et al. (2025). E. Alvarez, O. Almog, E. Chung, S. Layton, D. Stosic, R. Krashinsky, K. Aubrey. Introducing NVFP4 for efficient and accurate low-precision inference. NVIDIA Technical Blog. Accessed: 2026-05-18.
- Ashkboos et al. (2024). S. Ashkboos, A. Mohtashami, M. L. Croci, B. Li, P. Cameron, M. Jaggi, D. Alistarh, T. Hoefler, J. Hensman. QuaRot: outlier-free 4-bit inference in rotated LLMs. Advances in Neural Information Processing Systems 37, pp. 100213–100240.
- Chee et al. (2023). J. Chee, Y. Cai, V. Kuleshov, C. M. De Sa. QuIP: 2-bit quantization of large language models with guarantees. Advances in Neural Information Processing Systems 36, pp. 4396–4429.
- Chen et al. (2025). M. Chen, M. Wu, H. Jin, Z. Yuan, J. Liu, C. Zhang, Y. Li, J. Huang, J. Ma, Z. Xue, Z. Liu, X. Bin, P. Luo. INT v.s. FP: a comprehensive study of fine-grained low-bit quantization formats. arXiv:2510.25602.
- Chen et al. (2026). Y. Chen, Y. Liu, X. Xu, P. Zhang, M. Beyer, M. Rapp, J. Zhu, J. Chen. TetraJet-v2: accurate NVFP4 training for large language models with oscillation suppression and outlier control. arXiv:2510.27527.
- Cobbe et al. (2021). K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, J. Schulman. Training verifiers to solve math word problems. arXiv:2110.14168.
- Cook et al. (2026). J. Cook, J. Guo, G. Xiao, Y. Lin, K. Wyss, M. Nazemi, A. Mishra, C. del Mundo, T. Blankevoort, S. Han. Four over six: more accurate NVFP4 quantization with adaptive block scaling. arXiv:2512.02010.
- Egiazarian et al. (2026). V. Egiazarian, R. L. Castro, D. Kuznedelev, A. Panferov, E. Kurtic, S. Pandit, A. N. Marques, M. Kurtz, S. Ashkboos, T. Hoefler, D. Alistarh. Bridging the gap between promise and performance for microscaling FP4 quantization. In The Fourteenth International Conference on Learning Representations.
- Frantar et al. (2023). E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. GPTQ: accurate post-training quantization for generative pre-trained transformers. arXiv:2210.17323.
- Gao et al. (2024). L. Gao, J. Tow, B. Abbasi, S. Biderman, S. Black, A. DiPofi, C. Foster, L. Golding, J. Hsu, A. Le Noac'h, H. Li, K. McDonell, N. Muennighoff, C. Ociepa, J. Phang, L. Reynolds, H. Schoelkopf, A. Skowron, L. Sutawika, E. Tang, A. Thite, B. Wang, K. Wang, A. Zou. The language model evaluation harness. Zenodo.
- Guo et al. (2022). C. Guo, Y. Qiu, J. Leng, X. Gao, C. Zhang, Y. Liu, F. Yang, Y. Zhu, M. Guo. SQuant: on-the-fly data-free quantization via diagonal Hessian approximation. In International Conference on Learning Representations.
- Hu et al. (2025). X. Hu, Y. Cheng, D. Yang, Z. Chen, Z. Xu, JiangyongYu, XUCHEN, Z. Yuan, Z. jiang, S. Zhou. OSTQuant: refining large language model quantization with orthogonal and scaling transformations for better distribution fitting. In The Thirteenth International Conference on Learning Representations.
- Krishnamoorthi (2018). R. Krishnamoorthi. Quantizing deep convolutional networks for efficient inference: a whitepaper. arXiv:1806.08342.
- Kuzmin et al. (2022). A. Kuzmin, M. Van Baalen, Y. Ren, M. Nagel, J. Peters, T. Blankevoort. FP8 quantization: the power of the exponent. Advances in Neural Information Processing Systems 35, pp. 14651–14662.
- LeCun et al. (1989). Y. LeCun, J. Denker, S. Solla. Optimal brain damage. Advances in Neural Information Processing Systems 2.
- Lin et al. (2026). L. Lin, X. Hu, X. Wan. NeUQI: near-optimal uniform quantization parameter initialization for low-bit LLMs. arXiv:2505.17595.
- Liu et al. (2024). Y. Liu, J. Wen, Y. Wang, S. Ye, L. L. Zhang, T. Cao, C. Li, M. Yang. VPTQ: extreme low-bit vector post-training quantization for large language models. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pp. 8181–8196.
- Liu et al. (2025). Z. Liu, C. Zhao, I. Fedorov, B. Soran, D. Choudhary, R. Krishnamoorthi, V. Chandra, Y. Tian, T. Blankevoort. SpinQuant: LLM quantization with learned rotations. In International Conference on Learning Representations, Vol. 2025, pp. 92009–92032.
- Malinovskii et al. (2024). V. Malinovskii, D. Mazur, I. Ilin, D. Kuznedelev, K. Burlachenko, K. Yi, D. Alistarh, P. Richtarik. PV-Tuning: beyond straight-through estimation for extreme LLM compression. Advances in Neural Information Processing Systems 37, pp. 5074–5121.
- Meta AI (2024a). Introducing Llama 3.1: our most capable models to date. Accessed: 2026-05-18.
- Meta AI (2024b). Llama 3.2: revolutionizing edge AI and vision with open, customizable models. Accessed: 2026-05-18.
- Micikevicius et al. (2022). P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey, R. Grisenthwaite, S. Ha, A. Heinecke, P. Judd, J. Kamalu, N. Mellempudi, S. Oberman, M. Shoeybi, M. Siu, H. Wu. FP8 formats for deep learning. arXiv:2209.05433.
- NVIDIA et al. (2026). NVIDIA, F. Abecassis, A. Agrusa, D. Ahn, J. Alben, et al. Pretraining large language models with NVFP4. arXiv:2509.25149.（作者列表过长，此处从略；完整列表见原文。）
- Open Compute Project (2023). OCP microscaling formats (MX) specification. Version 1.0; contributed by AMD, Arm, Intel, Meta, Microsoft, NVIDIA, and Qualcomm.
- Sakaguchi et al. (2021). K. Sakaguchi, R. Le Bras, C. Bhagavatula, Y. Choi. WinoGrande: an adversarial Winograd schema challenge at scale. Commun. ACM 64 (9), pp. 99–106.
- Wang et al. (2024). Y. Wang, X. Ma, G. Zhang, Y. Ni, A. Chandra, S. Guo, W. Ren, A. Arulraj, X. He, Z. Jiang, et al. MMLU-Pro: a more robust and challenging multi-task language understanding benchmark. Advances in Neural Information Processing Systems 37, pp. 95266–95290.
- Weber et al. (2024). M. Weber, D. Y. Fu, Q. Anthony, Y. Oren, S. Adams, A. Alexandrov, X. Lyu, H. Nguyen, X. Yao, V. Adams, et al. RedPajama: an open dataset for training large language models. Advances in Neural Information Processing Systems 37, pp. 116462–116492.
- Xiao et al. (2023). G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth, S. Han. SmoothQuant: accurate and efficient post-training quantization for large language models. In International Conference on Machine Learning, pp. 38087–38099.
- Yang et al. (2025). A. Yang, A. Li, B. Yang, B. Zhang, B. Hui, et al. Qwen3 technical report. arXiv:2505.09388.（作者列表从略。）
- Zellers et al. (2019). R. Zellers, A. Holtzman, Y. Bisk, A. Farhadi, Y. Choi. HellaSwag: can a machine really finish your sentence? In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pp. 4791–4800.
- Zhang and Shrivastava (2025). T. Zhang, A. Shrivastava. LeanQuant: accurate and scalable large language model quantization with loss-error-aware grid. In The Thirteenth International Conference on Learning Representations.
- Zhou et al. (2023). J. Zhou, T. Lu, S. Mishra, S. Brahma, S. Basu, Y. Luan, D. Zhou, L. Hou. Instruction-following evaluation for large language models. arXiv:2311.07911.

## 附录 A　浮点表示

EeMm 表示由 1 个符号位、 $`e`$ 个指数位和 $`m`$ 个尾数位组成的浮点格式。除非另有说明，指数偏置定义为

```math
B=2^{e-1}-1. \qquad(19)
```

本工作中只考虑有限浮点数，因此排除了对应无穷和 NaN 的特殊编码。

对于符号位为 $`c`$ 、指数字段为 $`a`$ 、尾数字段为 $`b`$ 的浮点数，其表示的有限值记为 $`v(c,a,b)`$ ，定义为

```math
v(c,a,b)=\begin{cases}(-1)^{c}2^{a-B}\left(1+\dfrac{b}{2^{m}}\right),&a\neq 0,\\ (-1)^{c}2^{1-B}\dfrac{b}{2^{m}},&a=0,\end{cases} \qquad(20)
```

其中 $`c\in\lbrace 0,1\rbrace`$ ， $`a\in[2^{e}]`$ ， $`b\in[2^{m}]`$ 。

EeMm 格式中所有可表示有限值的集合记为

```math
\mathcal{G}_{\mathrm{EeMm}}=\lbrace v(c,a,b)\mid c\in\lbrace 0,1\rbrace,\ a\in[2^{e}],\ b\in[2^{m}]\rbrace. \qquad(21)
```

该值的比特模式对应的整数解释定义为

```math
I_{\mathrm{EeMm}}(v(c,a,b))=c\cdot 2^{e+m}+a\cdot 2^{m}+b. \qquad(22)
```

## 附录 B　证明

### B.1　引理 4.1 的证明

*证明。* 由于 $`s>\max_{i}|x_{i}|/3.5`$ ，每个元素都满足 $`|x_{i}|\lt 3.5s`$ 。因此，在缩放因子为 $`s`$ 的最近点 FP4 量化下，没有元素会被舍入到 $`\pm 4s`$ ，其最近的判决边界始于 $`3.5s`$ 。于是， $`\mathrm{FP4}(s)`$ 下所有被激活的量化值都属于

```math
\lbrace 0,\pm 0.5s,\pm s,\pm 1.5s,\pm 2s,\pm 3s\rbrace. \qquad(23)
```

该集合完全包含于 $`\mathcal{G}_{\mathrm{FP4}(s/2)}`$ 中。因此，对每个 $`x_{i}`$ ，量化值 $`\left\lfloor x_{i}\right\rceil_{\mathrm{FP4}(s)}`$ 在 $`\mathrm{FP4}(s/2)`$ 下同样可行。由最近点量化的最优性，

```math
\left|x_{i}-\left\lfloor x_{i}\right\rceil_{\mathrm{FP4}(s/2)}\right|^{2}\leq\left|x_{i}-\left\lfloor x_{i}\right\rceil_{\mathrm{FP4}(s)}\right|^{2}. \qquad(24)
```

两边乘以 $`w_{i}\geq 0`$ 并对所有元素求和，得到

```math
\mathcal{L}(s/2;\mathbf{x},\mathbf{w})\leq\mathcal{L}(s;\mathbf{x},\mathbf{w}). \qquad(25)
```

$`\blacksquare`$

### B.2　引理 4.2 的证明

*证明。* 设指数字段有 $`e`$ 位、尾数字段有 $`m`$ 位。定义 $`M=2^{m}`$ 。

对任意正的 $`EeMm`$ 数，令 $`a`$ 表示指数字段， $`b`$ 表示尾数字段，其中 $`0\leq b\lt M`$ 。若该数在 $`EeMm`$ 中恰好可表示，则 $`b`$ 为整数。由于证明还考虑任意正实数 $`x`$ ，这里通过允许 $`b`$ 取实数，将该记号扩展到不可表示的值。

**次正规情形。** 假设 $`x`$ 位于次正规范围。则

```math
I_{\mathrm{EeMm}}\left(\lfloor x\rfloor_{\mathrm{EeMm}}\right)=\lfloor b\rfloor. \qquad(26)
```

由于 $`\alpha\leq 2`$ ，有 $`\alpha b\lt 2M`$ ，因此

```math
I_{\mathrm{EeMm}}\left(\lfloor\alpha x\rfloor_{\mathrm{EeMm}}\right)\leq\lfloor\alpha b\rfloor. \qquad(27)
```

于是，

```math
I_{\mathrm{EeMm}}\left(\lfloor\alpha x\rfloor_{\mathrm{EeMm}}\right)-I_{\mathrm{EeMm}}\left(\lfloor x\rfloor_{\mathrm{EeMm}}\right)\leq\lfloor\alpha b\rfloor-\lfloor b\rfloor. \qquad(28)
```

利用

```math
\lfloor\alpha b\rfloor-\lfloor b\rfloor\leq\lceil(\alpha-1)b\rceil, \qquad(29)
```

并结合 $`b\lt M`$ ，得到

```math
\lfloor\alpha b\rfloor-\lfloor b\rfloor\leq\left\lceil(\alpha-1)M\right\rceil. \qquad(30)
```

由于 $`1\leq\alpha\leq 2`$ ，

```math
(\alpha-1)M\leq\left(1-\frac{1}{\alpha}\right)2M. \qquad(31)
```

因此，

```math
I_{\mathrm{EeMm}}\left(\lfloor\alpha x\rfloor_{\mathrm{EeMm}}\right)-I_{\mathrm{EeMm}}\left(\lfloor x\rfloor_{\mathrm{EeMm}}\right)\leq\left\lceil\left(1-\frac{1}{\alpha}\right)2M\right\rceil. \qquad(32)
```

**未越过二进制区间（binade）边界的正规情形。** 假设 $`x`$ 位于正规范围。则

```math
I_{\mathrm{EeMm}}\left(\lfloor x\rfloor_{\mathrm{EeMm}}\right)=aM+\lfloor b\rfloor. \qquad(33)
```

假设乘以 $`\alpha`$ 后没有进入下一个指数区间：

```math
\alpha(M+b)\leq 2M. \qquad(34)
```

则

```math
I_{\mathrm{EeMm}}\left(\lfloor\alpha x\rfloor_{\mathrm{EeMm}}\right)\leq aM+\left\lfloor\alpha(M+b)-M\right\rfloor. \qquad(35)
```

因此，

```math
I_{\mathrm{EeMm}}\left(\lfloor\alpha x\rfloor_{\mathrm{EeMm}}\right)-I_{\mathrm{EeMm}}\left(\lfloor x\rfloor_{\mathrm{EeMm}}\right)\leq\left\lfloor b+(\alpha-1)(M+b)\right\rfloor-\lfloor b\rfloor. \qquad(36)
```

利用

```math
\left\lfloor b+(\alpha-1)(M+b)\right\rfloor-\lfloor b\rfloor\leq\left\lceil(\alpha-1)(M+b)\right\rceil, \qquad(37)
```

并结合 $`\alpha(M+b)\leq 2M`$ ，得到

```math
\left\lfloor b+(\alpha-1)(M+b)\right\rfloor-\lfloor b\rfloor\leq\left(1-\frac{1}{\alpha}\right)2M. \qquad(38)
```

于是，

```math
I_{\mathrm{EeMm}}\left(\lfloor\alpha x\rfloor_{\mathrm{EeMm}}\right)-I_{\mathrm{EeMm}}\left(\lfloor x\rfloor_{\mathrm{EeMm}}\right)\leq\left\lceil\left(1-\frac{1}{\alpha}\right)2M\right\rceil. \qquad(39)
```

**越过二进制区间边界的正规情形。** 现假设 $`\alpha(M+b)>2M`$ 。在二进制区间边界 $`\alpha(M+b)=2M`$ 处，上一情形已经得到所需的上界。此外， $`\lfloor\alpha x\rfloor_{\mathrm{EeMm}}`$ 恰好是该边界上第一个可表示值。越过该点之后，要使 $`I_{\mathrm{EeMm}}\left(\lfloor\alpha x\rfloor_{\mathrm{EeMm}}\right)`$ 增加 1，需要 $`x`$ 的尾数字段增加 $`2/\alpha`$ ，而要使 $`I_{\mathrm{EeMm}}\left(\lfloor x\rfloor_{\mathrm{EeMm}}\right)`$ 增加 1，需要增加 $`1`$ 。由于 $`2/\alpha\geq 1`$ ，该差值不会超过其在边界处的值。因此，

```math
I_{\mathrm{EeMm}}\left(\lfloor\alpha x\rfloor_{\mathrm{EeMm}}\right)-I_{\mathrm{EeMm}}\left(\lfloor x\rfloor_{\mathrm{EeMm}}\right)\leq\left\lceil\left(1-\frac{1}{\alpha}\right)2M\right\rceil. \qquad(40)
```

$`\blacksquare`$

### B.3　引理 4.3 的证明

*证明。* 证明由两部分组成：先排除所有满足 $`\leq\tfrac{3}{4}`$ 的比值，然后逐个排除区间 $`(\tfrac{3}{4},\tfrac{4}{5})`$ 中剩余的比值。

**符号。** 令

```math
s_{0}=s_{\mathrm{base}}^{\mathrm{FP8}}=\left\lfloor\frac{\max_{i}|x_{i}|}{6}\right\rfloor_{\mathrm{FP8}}. \qquad(41)
```

由 FP4 值集合的对称性，只需考虑非负值。定义非负 FP4 E2M1 网格为

```math
\mathcal{G}=\left\lbrace 0,\tfrac{1}{2},1,\tfrac{3}{2},2,3,4,6\right\rbrace. \qquad(42)
```

归一化的单坐标量化损失定义为

```math
d_{r}(y)=\min_{g\in\mathcal{G}}(y-rg)^{2}. \qquad(43)
```

令 $`y_{i}=|x_{i}|/s_{0}`$ ，并定义缩放比 $`r=s/s_{0}`$ 。则在 FP8 缩放因子 $`s`$ 上最小化 $`\mathcal{L}(s;\mathbf{x})`$ ，等价于在相应的 FP8 比值 $`r`$ 上最小化

```math
\bar{\mathcal{L}}(r;\mathbf{y})=\sum_{i=0}^{15}d_{r}(y_{i}). \qquad(44)
```

进一步，设

```math
s_{0}=\frac{m}{8}2^{a},\qquad m\in\lbrace 8,\dots,15\rbrace. \qquad(45)
```

则归一化坐标满足

```math
\max_{i}y_{i}=6\alpha,\qquad 1\leq\alpha\lt\rho_{m}, \qquad(46)
```

其中 $`\rho_{m}=\frac{m+1}{m}`$ 。

| $`r`$ | $`\lbrace u_{j}\rbrace`$ | $`\lbrace\lambda_{j}\rbrace`$ | $`B`$ | $`A`$ | $`A+15B`$ |
|---|---|---|---|---|---|
| $`\frac{7}{9}`$ | $`\lbrace\frac{5}{6},\frac{10}{9},\frac{14}{9}\rbrace`$ | $`\lbrace\frac{1}{4},\frac{1}{4},\frac{1}{2}\rbrace`$ | $`\frac{143}{1728}`$ | $`-\frac{451}{324}`$ | $`-\frac{781}{5184}`$ |
| $`\frac{10}{13}`$ | $`\lbrace\frac{11}{13},\frac{14}{13},\frac{20}{13}\rbrace`$ | $`\lbrace\frac{1}{4},\frac{1}{4},\frac{1}{2}\rbrace`$ | $`\frac{18}{169}`$ | $`-\frac{277}{169}`$ | $`-\frac{7}{169}`$ |
| $`\frac{11}{14}`$ | $`\lbrace\frac{6}{7},\frac{15}{14},\frac{11}{7}\rbrace`$ | $`\lbrace\frac{1}{4},\frac{1}{4},\frac{1}{2}\rbrace`$ | $`\frac{9}{98}`$ | $`-\frac{271}{196}`$ | $`-\frac{1}{196}`$ |

*表 5：用于排除 $`(3/4,4/5)`$ 内其余 FP8 E4M3 缩放比的凸证书（convex certificate）。对每个候选比值 $`r`$ ，所列的 FP8 比值 $`\lbrace u_{j}\rbrace`$ 与权重 $`\lbrace\lambda_{j}\rbrace`$ 满足 $`\sum_{j}\lambda_{j}=1`$ 。正的裕量 $`A_{r}-15B_{r}`$ 证明，对任意大小为 $`16`$ 的块， $`\lbrace u_{j}\rbrace`$ 上的加权平均损失严格小于 $`r`$ 处的损失。*

**证明思路。** 对每个候选比值 $`r\lt\tfrac{5}{4}`$ ，我们找到另一个有效比值 $`r^{\prime}`$ ，满足

```math
r\lt r^{\prime}\leq\tfrac{11}{4}, \qquad(47)
```

并证明

```math
\bar{\mathcal{L}}(r^{\prime};\mathbf{y})\leq\bar{\mathcal{L}}(r;\mathbf{y}) \qquad(48)
```

对所有允许的归一化坐标 $`\mathbf{y}`$ 成立。

```math
\bar{\mathcal{L}}(r^{\prime};\mathbf{y})-\bar{\mathcal{L}}(r;\mathbf{y}) \qquad(49)
```

的最坏情形增量，由最大坐标的最大可能贡献与其余 $`15`$ 个坐标各自的最大可能贡献相结合得到。因此，只需验证

```math
A_{r^{\prime},r}=\sup_{6\leq y\leq 6\rho_{m}}\left(d_{r^{\prime}}(y)-d_{r}(y)\right),\quad B_{r^{\prime},r}=\sup_{0\leq y\leq 6\rho_{m}}\left(d_{r^{\prime}}(y)-d_{r}(y)\right),\quad A_{r^{\prime},r}+15B_{r^{\prime},r}\leq 0. \qquad(50)
```

**排除 $`r\leq\tfrac{3}{4}`$ 。** 我们首先考虑满足 $`r\leq\tfrac{3}{4}`$ 的比值，此时选取 $`r^{\prime}=2r`$ 。由 $`r`$ 和 $`2r`$ 诱导的网格共享大部分重建点，而与 $`r`$ 相关的网格还额外包含中间点 $`\tfrac{1}{2}r`$ 和 $`\tfrac{3}{2}r`$ 。因此，

```math
d_{2r}(y)-d_{r}(y)\leq\frac{r^{2}}{4},\qquad 0\leq y\leq 6\rho_{m}, \qquad(51)
```

其中等号在 $`y=\tfrac{1}{2}r`$ 和 $`y=\tfrac{3}{2}r`$ 处取得。于是

```math
B_{2r,r}=\sup_{0\leq y\lt 6\rho_{m}}\left(d_{2r}(y)-d_{r}(y)\right)=\frac{r^{2}}{4}. \qquad(52)
```

因此，把 $`r`$ 换成 $`2r`$ ，在其余 $`15`$ 个坐标上使总损失至多增加 $`15r^{2}/4`$ 。

现在考虑最大坐标 $`y_{\max}=6\alpha`$ 。由于 $`r\leq\tfrac{3}{4}`$ 且 $`\alpha\geq 1`$ ，在缩放比 $`r`$ 下可达到的最大重建值等于 $`6r`$ ，由此得到

```math
d_{r}(6\alpha)=(6\alpha-6r)^{2}. \qquad(53)
```

在缩放比 $`2r`$ 下，选取 FP4 网格点 $`4`$ 得到重建值 $`8r`$ ，因此

```math
d_{2r}(6\alpha)\leq(6\alpha-8r)^{2}. \qquad(54)
```

因此，

```math
d_{2r}(6\alpha)-d_{r}(6\alpha)\leq(6\alpha-8r)^{2}-(6\alpha-6r)^{2}=-24\alpha r+28r^{2}. \qquad(55)
```

利用 $`\alpha\geq 1`$ 和 $`r\leq\tfrac{3}{4}`$ 得到

```math
A_{2r,r}=\sup_{6\leq y\leq 6\rho_{m}}\left(d_{2r}(y)-d_{r}(y)\right)\leq-24\alpha r+28r^{2}\leq-24r+28r^{2}. \qquad(56)
```

将此界与

```math
B_{2r,r}=\frac{r^{2}}{4} \qquad(57)
```

结合，得到

```math
A_{2r,r}+15B_{2r,r}\leq-24r+28r^{2}+\frac{15r^{2}}{4}=-r\left(24-\frac{127}{4}r\right). \qquad(58)
```

由于 $`r\leq\tfrac{3}{4}`$ ，

```math
24-\frac{127}{4}r\geq 24-\frac{127}{4}\cdot\frac{3}{4}=\frac{3}{16}>0. \qquad(59)
```

因此，

```math
A_{2r,r}+15B_{2r,r}\lt 0, \qquad(60)
```

这意味着

```math
\bar{\mathcal{L}}(2r;\mathbf{y})\lt\bar{\mathcal{L}}(r;\mathbf{y}). \qquad(61)
```

所以，没有任何比值 $`r\leq\tfrac{3}{4}`$ 可能是最优的。

**排除 $`r\in(3/4,4/5)`$ 。** 还需考虑区间 $`(3/4,4/5)`$ 内的 FP8 比值。由于正的正规 E4M3 值的有效数为 $`m/8`$ ，其中 $`m\in\lbrace 8,\dots,15\rbrace`$ ，任意两个此类 FP8 值之间的比值都具有如下形式

```math
r=\frac{j}{m}2^{\Delta a},\qquad j,m\in\lbrace 8,\dots,15\rbrace. \qquad(62)
```

有限枚举表明， $`(3/4,4/5)`$ 内仅有的合法比值是

```math
\frac{7}{9},\qquad\frac{10}{13},\qquad\frac{11}{14}.
```

我们使用凸证书排除其余情形。对固定的候选比值 $`r`$ ，考虑有效的 FP8 比值 $`u_{j}`$ 和非负权重 $`\lambda_{j}`$ ，满足 $`\sum_{j}\lambda_{j}=1`$ ，并定义

```math
\Delta_{\lbrace u_{j}\rbrace,r}(y)=\sum_{j}\lambda_{j}d_{u_{j}}(y)-d_{r}(y). \qquad(63)
```

这一构造扩展了前面的论证，允许与多个比值的凸组合比较，而不是只与单个比值 $`r^{\prime}`$ 比较。定义

```math
A_{\lbrace u_{j}\rbrace,r}=\sup_{6\leq y\leq 6\rho_{m}}\Delta_{\lbrace u_{j}\rbrace,r}(y),\qquad B_{\lbrace u_{j}\rbrace,r}=\sup_{0\leq y\leq 6\rho_{m}}\Delta_{\lbrace u_{j}\rbrace,r}(y). \qquad(64)
```

若

```math
A_{\lbrace u_{j}\rbrace,r}+15B_{\lbrace u_{j}\rbrace,r}\leq 0, \qquad(65)
```

则对任意包含最大坐标的块，

```math
\sum_{j}\lambda_{j}\bar{\mathcal{L}}(u_{j};\mathbf{y})-\bar{\mathcal{L}}(r;\mathbf{y}) \qquad(66)
```

```math
=\sum_{i=0}^{15}\Delta_{\lbrace u_{j}\rbrace,r}(y_{i})\leq A_{\lbrace u_{j}\rbrace,r}+15B_{\lbrace u_{j}\rbrace,r} \qquad(67)
```

```math
\leq 0. \qquad(68)
```

因此，至少有一个比值 $`u_{j}`$ 取得严格小于 $`r`$ 的损失，意味着 $`r`$ 不可能是最优的。

所需的证书汇总于表 5。所有列出的证书都满足

```math
A_{\lbrace u_{j}\rbrace,r}+15B_{\lbrace u_{j}\rbrace,r}\leq 0. \qquad(69)
```

由于 $`\sum_{j}\lambda_{j}=1`$ ， $`\Delta_{\lbrace u_{j}\rbrace,r}(y)`$ 中的 $`y^{2}`$ 项相互抵消。因此， $`\Delta_{\lbrace u_{j}\rbrace,r}(y)`$ 是关于 $`y`$ 的分段仿射函数，所有极值都在断点处取得。于是， $`A_{\lbrace u_{j}\rbrace,r}`$ 和 $`B_{\lbrace u_{j}\rbrace,r}`$ 都可以通过枚举有限个断点来计算。系数 $`\lambda_{j}`$ 通过穷举搜索或求解线性规划得到。

**小结。** 总之，对于每个满足 $`r\leq\tfrac{4}{5}`$ 的比值，都存在一个有效的 FP8 比值 $`r^{\prime}\leq\tfrac{11}{4}`$ ，或者更一般地，存在有效 FP8 比值 $`\lbrace u_{j}\rbrace`$ （ $`u_{j}\leq\tfrac{11}{4}`$ ）的一个凸组合，使得

```math
\bar{\mathcal{L}}(r^{\prime};\mathbf{y})\leq\bar{\mathcal{L}}(r;\mathbf{y}), \qquad(70)
```

或

```math
\min_{j}\bar{\mathcal{L}}(u_{j};\mathbf{y})\leq\sum_{j}\lambda_{j}\bar{\mathcal{L}}(u_{j};\mathbf{y})\leq\bar{\mathcal{L}}(r;\mathbf{y}), \qquad(71)
```

对所有允许的归一化坐标 $`\mathbf{y}`$ 成立。因此，没有任何比值 $`r\leq\tfrac{4}{5}`$ 可能是最优的。

$`\blacksquare`$

| 数据集 | 规模 | 评估领域 |
|---|---|---|
| MMLU-Pro | 12,032 | 广泛领域知识与推理。 |
| GSM8K | 1,319 | 小学数学推理。 |
| IFEval | 541 | 可验证的指令遵循。 |
| HellaSwag | 10,042 | 常识句子补全。 |
| WinoGrande | 1,267 | Winograd 式常识推理。 |

*表 6：MMLU Pro、GSM8K、IFEval、HellaSwag 和 WinoGrande 的数据集规模与领域。*

## 附录 C　FP4 量化的最优 FP32 缩放因子

**最优 FP32 块缩放因子。** 式 (2) 中的 WMSE 目标可以等价地写为

```math
\mathcal{L}(s;\mathbf{x},\mathbf{w})=\sum_{i=0}^{n-1}w_{i}\left(x_{i}-\left\lfloor x_{i}/s\right\rceil_{\mathrm{FP4}}\cdot s\right)^{2}. \qquad(72)
```

每一项 $`w_{i}\left(x_{i}-\left\lfloor x_{i}/s\right\rceil_{\mathrm{FP4}}\cdot s\right)^{2}`$ 都是关于 $`s`$ 的分段二次函数，共 15 段，其断点对应于 $`x_{i}/s`$ 与相邻两个 FP4 可表示值的中点对齐处。因此， $`\mathcal{L}(s;\mathbf{x},\mathbf{w})`$ 是关于 $`s`$ 的分段二次函数，其断点为各项断点之并，至多有 $`14n+1`$ 段。 $`\mathcal{L}(s;\mathbf{x},\mathbf{w})`$ 的精确全局最小值可以通过如下方式高效计算：枚举所有分段，确定各段内的二次系数，并计算每段二次函数的最小值。

**FP8 量化后的最优 FP32 缩放因子。** FP8 量化后的最优 FP32 缩放因子 $`s_{\mathrm{fp8}}`$ 通过用全局缩放因子 $`S`$ 对最优 FP32 缩放因子 $`s`$ 进行量化得到，其中 $`s_{\mathrm{fp8}}`$ 在 $`\lfloor s/S\rfloor_{\mathrm{FP8}}`$ 和 $`\lceil s/S\rceil_{\mathrm{FP8}}`$ 之间，依据 $`\mathcal{L}(s_{\mathrm{fp8}}\cdot S;\mathbf{x},\mathbf{w})`$ 最小来选择。

## 附录 D　更多实现细节

### D.1　校准细节

**校准。** 我们遵循 PV-Tuning（Malinovskii et al., 2024），从官方 RedPajama 数据集发布的 1B 样本中采样 128 条长度为 2048 的序列作为校准样本。校准仅进行一次，使用固定随机种子 0。

**量化。** 对于 NVFP4 中的激活量化、KV cache 量化和 query 状态量化，我们遵循 LLM-Compressor²和 TensorRT³中给出的实践，采用静态全局缩放因子。全局缩放因子在校准阶段确定，并在整个推理阶段保持固定。

² LLM-Compressor W4A4 FP4 quantization example。

³ TensorRT dynamic double quantization guide。

**GPTQ。** 对于 GPTQ（Frantar et al., 2023），我们采用 LDLQ（Chee et al., 2023），它已被证明在算法上与 GPTQ 等价。阻尼因子设为 Hessian 对角线均值的 $`0.01`$ 倍。遵循 MR-GPTQ（Egiazarian et al., 2026），我们应用静态重排序：块缩放因子在 GPTQ 之前确定，GPTQ 量化的输入通道按 Hessian 对角线降序排列。

### D.2　评测细节

对于 MMLU Pro、GSM8K、IFEval、HellaSwag 和 WinoGrande，我们使用 lm-evaluation-harness（Gao et al., 2024）进行评测，分别对应任务 mmlu_pro_llama、gsm8k_llama、ifeval、hellaswag 和 winogrande。其中，MMLU Pro、GSM8K 和 IFEval 启用了 apply_chat_template。这五个基准的规模与评估领域汇总于表 6。

### D.3　算子基准测试细节

我们使用 PyTorch 2.9.0、Triton 3.5.0 和 vLLM 0.13.0，在 NVIDIA RTX PRO 6000 Blackwell GPU 上进行算子级基准测试。由于 vLLM 中默认的 NVFP4 算子采用 swizzle 布局，批维度被填充到 128 的倍数。因此，批大小小于 128 时的延迟结果可能不够准确。（原文此处句子即在 "accurately" 处结束，疑似缺词。）

## 附录 E　完整结果

表 7 给出了在 NVIDIA RTX PRO 6000 Blackwell GPU 上、隐藏维度为 8192、不同批大小下的延迟对比及相对延迟比。图 6 给出了在 Llama-3.1-8B-Instruct 全部层上，不同初始化方法相对于最优 FP32 块缩放因子，在 key cache、value cache 和 query 状态量化上的 MSE 和 WMSE 差距（%）。表 8 给出 Llama-3.2-3B-Instruct 上的结果，表 9 给出 Qwen3-4B 和 Qwen3-8B 上的结果。

| Method | Metric | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|---|---|---|
| vllm default | Latency(ms) | 0.010 | 0.012 | 0.016 | 0.025 | 0.041 | 0.072 | 0.135 | 0.258 | 0.502 |
| ScaleSweepMSE | Latency(ms) | 0.010 | 0.013 | 0.017 | 0.026 | 0.042 | 0.072 | 0.134 | 0.260 | 0.502 |
| ScaleSweepMSE | Rel. Latency | 0.97$`\times`$ | 1.08$`\times`$ | 1.03$`\times`$ | 1.03$`\times`$ | 1.01$`\times`$ | 0.99$`\times`$ | 1.00$`\times`$ | 1.01$`\times`$ | 1.00$`\times`$ |
| ScaleSweep | Latency(ms) | 0.012 | 0.016 | 0.021 | 0.032 | 0.055 | 0.099 | 0.185 | 0.357 | 0.689 |
| ScaleSweep | Rel. Latency | 1.23$`\times`$ | 1.35$`\times`$ | 1.26$`\times`$ | 1.29$`\times`$ | 1.33$`\times`$ | 1.36$`\times`$ | 1.38$`\times`$ | 1.38$`\times`$ | 1.37$`\times`$ |

*表 7：在 NVIDIA RTX PRO 6000 Blackwell GPU 上、隐藏维度为 8192、不同批大小下，NVFP4 量化算子的延迟与相对延迟比的比较。“Rel. Latency”指相对延迟比，即相对于 vLLM 默认算子的延迟比值。*

![图 6：在 Llama-3.1-8B-Instruct 上，ScaleSweep、初始化基线以及 FP8 量化后的最优 FP32 缩放因子，在 KV cache 量化和 query 状态量化的 MSE 和 WMSE 上相对于最优 FP32 块缩放因子的性能差距（%）。](images/fig6_kv_query_gap.png)

*图 6：在 Llama-3.1-8B-Instruct 上，ScaleSweep、初始化基线以及 FP8 量化后的最优 FP32 缩放因子，在 KV cache 量化和 query 状态量化的 MSE 和 WMSE 上相对于最优 FP32 块缩放因子的性能差距（%）。*

### 表 8（Llama-3.2-3B-Instruct）

| Setting | Method | Init Method | MMLU Pro | GSM8k | IFEval | HellaS | WinoG | Avg | Recovery (%) |
|---|---|---|---|---|---|---|---|---|---|
| - | BF16 | - | 37.30 | 78.54 | 70.24 | 71.75 | 68.51 | 65.27 | 100 |
| WA | RTN | AbsMax | 33.43 | 71.49 | 63.96 | 70.30 | 68.27 | 61.49 | 94.21 |
| WA | RTN | 4/6 | 34.10 | 71.95 | 67.28 | 70.11 | 65.51 | 61.79 | 94.67 |
| WA | RTN | ScaleSweepMSE | 33.96 | 73.46 | 68.02 | 70.39 | 67.09 | 62.59 | 95.89 |
| WA | RTN | ScaleSweep | 34.12 | 73.16 | 68.76 | 70.18 | 68.98 | 63.04 | 96.58 |
| WA | GPTQ | AbsMax | 33.29 | 71.57 | 65.43 | 69.85 | 68.75 | 61.78 | 94.65 |
| WA | GPTQ | 4/6 | 34.23 | 72.78 | 69.69 | 70.53 | 66.06 | 62.66 | 96.00 |
| WA | GPTQ | ScaleSweepMSE | 35.09 | 74.68 | 65.62 | 70.26 | 68.75 | 62.88 | 96.34 |
| WA | GPTQ | ScaleSweep | 34.97 | 73.69 | 70.61 | 70.37 | 66.46 | 63.22 | 96.86 |
| WAKV | RTN | AbsMax | 30.93 | 67.17 | 66.36 | 69.74 | 68.03 | 60.45 | 92.61 |
| WAKV | RTN | 4/6 | 31.99 | 69.83 | 67.84 | 69.63 | 66.69 | 61.19 | 93.76 |
| WAKV | RTN | ScaleSweepMSE | 33.08 | 72.33 | 67.47 | 69.79 | 66.30 | 61.79 | 94.67 |
| WAKV | RTN | ScaleSweep | 33.10 | 72.33 | 67.84 | 70.08 | 67.80 | 62.23 | 95.34 |
| WAKV | GPTQ | AbsMax | 31.26 | 67.63 | 66.73 | 69.81 | 66.85 | 60.45 | 92.62 |
| WAKV | GPTQ | 4/6 | 32.41 | 71.11 | 66.17 | 69.50 | 67.40 | 61.32 | 93.95 |
| WAKV | GPTQ | ScaleSweepMSE | 33.44 | 72.33 | 65.62 | 70.22 | 66.93 | 61.71 | 94.54 |
| WAKV | GPTQ | ScaleSweep | 33.75 | 71.80 | 67.65 | 70.07 | 67.25 | 62.10 | 95.15 |
| WAKVQ | RTN | AbsMax | 28.00 | 61.87 | 63.96 | 68.71 | 65.43 | 57.59 | 88.24 |
| WAKVQ | RTN | 4/6 | 30.44 | 67.32 | 60.44 | 69.46 | 67.32 | 59.00 | 90.39 |
| WAKVQ | RTN | ScaleSweepMSE | 31.33 | 68.31 | 66.17 | 69.13 | 66.69 | 60.33 | 92.43 |
| WAKVQ | RTN | ScaleSweep | 31.93 | 69.90 | 66.91 | 69.73 | 66.38 | 60.97 | 93.41 |
| WAKVQ | GPTQ | AbsMax | 29.81 | 62.62 | 61.74 | 69.05 | 65.35 | 57.71 | 88.43 |
| WAKVQ | GPTQ | 4/6 | 30.73 | 66.11 | 65.80 | 69.01 | 64.80 | 59.29 | 90.84 |
| WAKVQ | GPTQ | ScaleSweepMSE | 32.21 | 68.76 | 62.66 | 69.25 | 65.82 | 59.74 | 91.53 |
| WAKVQ | GPTQ | ScaleSweep | 33.02 | 71.11 | 65.99 | 69.43 | 66.30 | 61.17 | 93.72 |
| WAKVQ | GPTQ | Table 8: Comparison results of ScaleSweep and baseline initialization methods under RTN and GPTQ across different settings on Llama-3.2-3B-Instruct. | Setting | Method | Init Method |

*表 8：在 Llama-3.2-3B-Instruct 上，ScaleSweep 与基线初始化方法在不同设置下于 RTN 和 GPTQ 中的比较结果。*

### 表 9（Qwen3-8B 与 Qwen3-4B，非思考模式）

**Qwen3-8B**

| Setting | Method | Init Method | MMLU Pro | GSM8k | IFEval | HellaS | WinoG | Avg | Recovery (%) |
|---|---|---|---|---|---|---|---|---|---|
| - | BF16 | - | 61.99 | 91.28 | 81.70 | 74.91 | 68.11 | 75.60 | 100 |
| WA | RTN | AbsMax | 58.78 | 89.31 | 81.33 | 73.20 | 68.19 | 74.16 | 98.10 |
| WA | RTN | 4/6 | 59.38 | 89.61 | 81.15 | 73.37 | 68.03 | 74.31 | 98.30 |
| WA | RTN | ScaleSweepMSE | 59.67 | 89.23 | 82.62 | 73.66 | 67.64 | 74.57 | 98.63 |
| WA | RTN | ScaleSweep | 59.57 | 90.37 | 83.18 | 73.68 | 69.30 | 75.22 | 99.50 |
| WA | GPTQ | AbsMax | 58.29 | 88.78 | 80.41 | 73.50 | 66.77 | 73.55 | 97.29 |
| WA | GPTQ | 4/6 | 52.24 | 89.23 | 81.52 | 73.31 | 67.25 | 72.71 | 96.18 |
| WA | GPTQ | ScaleSweepMSE | 56.91 | 89.99 | 82.44 | 73.97 | 67.96 | 74.25 | 98.22 |
| WA | GPTQ | ScaleSweep | 57.95 | 89.31 | 82.07 | 73.41 | 67.80 | 74.11 | 98.03 |
| WAKV | RTN | AbsMax | 56.48 | 86.81 | 80.59 | 72.34 | 68.59 | 72.96 | 96.51 |
| WAKV | RTN | 4/6 | 56.09 | 89.46 | 80.59 | 73.54 | 66.14 | 73.17 | 96.78 |
| WAKV | RTN | ScaleSweepMSE | 57.50 | 89.16 | 81.70 | 73.50 | 65.98 | 73.57 | 97.31 |
| WAKV | RTN | ScaleSweep | 58.05 | 89.61 | 83.73 | 73.79 | 65.90 | 74.22 | 98.17 |
| WAKV | GPTQ | AbsMax | 54.90 | 88.55 | 83.92 | 72.97 | 67.40 | 73.55 | 97.29 |
| WAKV | GPTQ | 4/6 | 47.91 | 88.55 | 81.33 | 73.04 | 67.25 | 71.62 | 94.73 |
| WAKV | GPTQ | ScaleSweepMSE | 55.49 | 88.40 | 79.48 | 73.56 | 66.30 | 72.65 | 96.09 |
| WAKV | GPTQ | ScaleSweep | 51.95 | 89.31 | 80.96 | 73.88 | 66.93 | 72.61 | 96.04 |
| WAKVQ | RTN | AbsMax | 52.98 | 87.11 | 82.62 | 71.83 | 67.48 | 72.40 | 95.77 |
| WAKVQ | RTN | 4/6 | 53.71 | 87.64 | 80.41 | 72.92 | 66.46 | 72.23 | 95.54 |
| WAKVQ | RTN | ScaleSweepMSE | 56.81 | 88.70 | 81.70 | 72.84 | 66.69 | 73.35 | 97.02 |
| WAKVQ | RTN | ScaleSweep | 57.34 | 88.86 | 80.96 | 72.66 | 65.98 | 73.16 | 96.77 |
| WAKVQ | GPTQ | AbsMax | 51.19 | 88.32 | 82.07 | 72.58 | 67.56 | 72.34 | 95.69 |
| WAKVQ | GPTQ | 4/6 | 48.09 | 88.25 | 80.59 | 72.78 | 67.17 | 71.38 | 94.41 |
| WAKVQ | GPTQ | ScaleSweepMSE | 53.55 | 88.48 | 80.22 | 73.18 | 65.98 | 72.28 | 95.61 |
| WAKVQ | GPTQ | ScaleSweep | 56.08 | 88.48 | 80.59 | 73.20 | 66.69 | 73.01 | 96.57 |

**Qwen3-4B**

| Setting | Method | Init Method | MMLU Pro | GSM8k | IFEval | HellaS | WinoG | Avg | Recovery (%) |
|---|---|---|---|---|---|---|---|---|---|
| - | BF16 | - | 57.86 | 88.25 | 79.85 | 68.32 | 66.06 | 72.07 | 100 |
| WA | RTN | AbsMax | 52.86 | 86.58 | 79.67 | 65.77 | 62.51 | 69.48 | 96.40 |
| WA | RTN | 4/6 | 54.21 | 86.73 | 78.56 | 66.02 | 63.85 | 69.87 | 96.95 |
| WA | RTN | ScaleSweepMSE | 53.37 | 86.05 | 78.93 | 66.67 | 63.30 | 69.66 | 96.66 |
| WA | RTN | ScaleSweep | 54.69 | 88.02 | 76.52 | 66.61 | 61.25 | 69.42 | 96.32 |
| WA | GPTQ | AbsMax | 53.74 | 85.82 | 77.82 | 66.48 | 64.09 | 69.59 | 96.56 |
| WA | GPTQ | 4/6 | 54.16 | 86.88 | 77.82 | 66.37 | 65.43 | 70.13 | 97.31 |
| WA | GPTQ | ScaleSweepMSE | 54.75 | 86.28 | 79.11 | 66.34 | 65.51 | 70.40 | 97.68 |
| WA | GPTQ | ScaleSweep | 54.95 | 87.04 | 77.26 | 66.98 | 62.98 | 69.84 | 96.91 |
| WAKV | RTN | AbsMax | 49.33 | 84.23 | 76.52 | 65.12 | 62.43 | 67.53 | 93.70 |
| WAKV | RTN | 4/6 | 51.38 | 83.78 | 79.85 | 65.46 | 61.72 | 68.44 | 94.96 |
| WAKV | RTN | ScaleSweepMSE | 51.02 | 85.37 | 78.19 | 65.64 | 62.12 | 68.47 | 95.00 |
| WAKV | RTN | ScaleSweep | 52.79 | 87.11 | 77.45 | 66.32 | 62.51 | 69.24 | 96.07 |
| WAKV | GPTQ | AbsMax | 51.18 | 84.31 | 74.68 | 65.52 | 64.56 | 68.05 | 94.42 |
| WAKV | GPTQ | 4/6 | 51.67 | 85.06 | 80.22 | 65.68 | 62.27 | 68.98 | 95.72 |
| WAKV | GPTQ | ScaleSweepMSE | 52.35 | 84.99 | 79.48 | 65.65 | 63.30 | 69.16 | 95.96 |
| WAKV | GPTQ | ScaleSweep | 53.25 | 86.35 | 78.19 | 66.73 | 65.04 | 69.91 | 97.01 |
| WAKVQ | RTN | AbsMax | 47.44 | 82.41 | 76.34 | 64.38 | 61.17 | 66.35 | 92.06 |
| WAKVQ | RTN | 4/6 | 46.88 | 83.02 | 77.45 | 65.21 | 63.06 | 67.12 | 93.14 |
| WAKVQ | RTN | ScaleSweepMSE | 49.29 | 84.08 | 77.63 | 65.07 | 62.04 | 67.62 | 93.83 |
| WAKVQ | RTN | ScaleSweep | 51.70 | 84.00 | 78.37 | 65.76 | 60.85 | 68.14 | 94.54 |
| WAKVQ | GPTQ | AbsMax | 46.96 | 81.12 | 77.82 | 65.24 | 61.48 | 66.52 | 92.30 |
| WAKVQ | GPTQ | 4/6 | 49.17 | 81.88 | 76.71 | 65.23 | 62.51 | 67.10 | 93.10 |
| WAKVQ | GPTQ | ScaleSweepMSE | 50.87 | 84.76 | 78.93 | 65.46 | 64.88 | 68.98 | 95.71 |
| WAKVQ | GPTQ | ScaleSweep | 51.53 | 83.70 | 76.34 | 65.91 | 64.96 | 68.49 | 95.03 |

*表 9：在非思考模式的 Qwen3-8B 和 Qwen3-4B 上，ScaleSweep 与基线初始化方法在不同设置下于 RTN 和 GPTQ 中的比较结果。*


