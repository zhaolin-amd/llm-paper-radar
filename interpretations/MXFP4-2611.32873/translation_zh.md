> 中文翻译（意译解读，非逐句直译）：[arXiv:2611.32873](https://arxiv.org/abs/2611.32873) "MXFP4 for LLM Inference: Complementary Post-Training Quantization Techniques and Their Interactions"（AMD Research，Natalia Frumkin 等）。本文按原文章节顺序用中文转述，公式、表格与数字保持原样。

# MXFP4 用于 LLM 推理：互补的训练后量化技术及其相互作用

## 摘要

近年出现了多种微缩放（microscaling）数值格式，让若干元素（16 或 32 个）共享一个缩放因子，从而在精度损失很小的前提下做到激进的低比特量化，配合现代 PTQ 算法时尤其明显。但这类格式最终精度，取决于数值格式与旋转、PTQ、缩放因子选择三者如何配合。

作者在 6 个 LLM、3 种微缩放格式（MXFP6、MXFP4、NVFP4）上，系统地改变 Hadamard 旋转粒度、PTQ 算法和 scale 选择策略，考察这些技术能否组合。核心结论是：有效的量化配方依赖于格式。MXFP4 与 NVFP4 都能支撑准确的 4 bit 推理，但对其中一种有效的技术不一定迁移到另一种。MXFP4 从旋转和带误差修正的 PTQ 中获益明显；NVFP4 从旋转中获益较少，原因与其更细粒度的 scale 已经捕获了更多块内变化一致。

在此基础上，作者提出 Midmax：一种无需校准数据的 scale 选择策略，用来缓解 2 的幂次块 scale 带来的截断（clipping）误差，在大多数被评估的 MXFP4 配置上提升了精度。另外，激活用 MXFP6、权重用 MXFP4 的混合方案，能找回 4 bit 损失的大部分精度，在 Llama-3.1-8B 上持平或超过作者自己的 BF16 基线。

附加实验发现：给 MXFP4 加上 NVFP4 内置的 per-tensor macroscale，并不能提升平均精度，说明单靠全局重缩放解决不了 E8M0 块 scale 对 MXFP4 的限制。总体上，这些结果为组合数值格式、旋转、PTQ 与 scale 选择以实现精确的低精度 LLM 推理提供了实用指导。

## 1 引言

内存带宽、能耗与硬件效率是神经网络推理（从单设备到大规模服务）的主要系统级约束。LLM 以稠密线性代数和数据搬运为主，访存量和算力开销都随操作数精度直接缩放，因此数值格式是系统级的核心决策，而不是底层实现细节。FP8 在近期硬件中的普及已经证明，低精度浮点可以在保持模型质量的同时显著提升吞吐与能效。受此鼓舞，已有工作进一步推到 4 bit：权重取整优化（GPTQ）、激活离群值平滑（SmoothQuant）、序列式误差修正（Qronos）等 PTQ 技术表明 Transformer 型 LLM 能在 4 bit 下保持精度。

块浮点（BFP）表示天然适合 4 bit 推理：不再使用单一全局 scale，而是让一小块元素共享 scale，既覆盖各块自己的动态范围，又便于硬件高效实现。OCP Microscaling（MX）规范把这种做法标准化，AMD Instinct 的 CDNA4 架构已原生支持 MXFP4 运算，使块缩放 4 bit 推理成为现实的部署目标。

本文研究三种微缩放格式：

- MXFP6 与 MXFP4 由 OCP 标准定义，使用 2 的幂次（E8M0）块 scale，每 32 个元素共享一个；区别在于元素类型分别是 6 bit 和 4 bit。
- NVFP4 使用更细的 FP8（E4M3）块 scale，每 16 个元素共享一个，外加一个高精度的 per-tensor macroscale。

已发表的结果表明：在 Llama-3 和 Qwen3 上，若两种 4 bit 格式配同一个现成 PTQ 方法，NVFP4 领先 MXFP4（文献 11）；同期工作在 Llama-3.1-8B-Instruct 与 Qwen3-8B 上发现，给 MXFP4 配上专门的 scale 技术，可以把差距缩小到 NVFP4 的 1% 以内（文献 12）。但这些比较通常都是每种格式只配一套固定的互补技术，因此很难分清，观察到的现象有多少来自格式本身，有多少来自同时使用的 Hadamard 旋转、PTQ 算法与 scale 选择。

本文改为研究 PTQ 技术与微缩放格式的可组合性：对每种格式，在 6 个 LLM 上分别改变 Hadamard 旋转粒度、PTQ 算法和 scale 选择策略，看这些技术如何叠加。核心发现是：只要配方合适，MXFP4 和 NVFP4 都是 4 bit（A4W4）推理的有力候选，MXFP6 则能在 6 bit 下补回剩余的大部分精度；但对两种格式而言，表现好的技术组合并不相同。对 A4W4 的 MXFP4，Midmax scale 选择、块级 Hadamard 旋转与 PTQ 三者累计比基线高约 3%；NVFP4 则受益于自带的 macroscale、更小的块，以及带误差修正的 PTQ 算法。所以，正确的训练后量化选择是一整套"格式 + 技术"的配方。

**贡献**

- 微缩放格式上 PTQ 技术的可组合性研究：测量 Hadamard 旋转、PTQ 算法、scale 选择与 MXFP6、MXFP4、NVFP4 的组合效果。配方得当时 MXFP4 与 NVFP4 在 A4W4 都可用，但有效配方因格式而异：MXFP4 大幅受益于块级旋转和带误差修正的 PTQ，同样的旋转对 NVFP4 往往多余甚至有害。另外，A4W4 下块 Hadamard 旋转比全尺寸旋转更好。
- Midmax 是有效的免校准 scale 选择：它把 2 的幂次 scale 的取整边界上移来减少截断误差，在 67% 的 A4W4 评估配置上优于 floor 取整，且无需校准数据。
- 混合精度 MXFP6/MXFP4 与 macroscale 研究：激活用 MXFP6、权重用 MXFP4（A6W4）是有效的折中，能持平或超过自家 BF16 基线。附带研究了 NVFP4 的 per-tensor macroscale 是否对 MXFP4 有用：它在个别任务和配置上偶有收益，但平均精度没有提升，说明有效的 MXFP4 配方不需要 macroscaling。

## 2 背景：块浮点与互补技术

本节建立量化框架，介绍 BFP 表示，并说明表 1 汇总的各种 PTQ 配置选项。

### 2.1 量化与反量化

文中使用对称量化，把浮点值对称地映射到零点两侧。将浮点值 $`x`$ 转成量化表示：

```math
x_q = \text{round}_F\left(\frac{x}{\Delta}\right)
```

其中 $`x_q`$ 是量化值， $`\Delta`$ 是量化 scale， $`\text{round}_F`$ 把输入取整到目标浮点字母表中的某个可表示值。对 FP4 的 E2M1 数据类型，目标字母表是 $`\lbrace \pm 0, \pm 0.5, \pm 1.0, \pm 1.5, \pm 2.0, \pm 3.0, \pm 4.0, \pm 6.0 \rbrace`$ 。重建值通过反量化得到：

```math
\hat{x} = \Delta \cdot x_q
```

实践中并非所有模型部件都被均匀量化：非线性层和 embedding 表对量化噪声敏感，通常保留在更高精度（如 BF16）。

### 2.2 块浮点表示

高精度浮点中每个数带自己私有的指数，提供逐元素的动态范围，代价是每个值都要存一个高精度指数（FP32、BF16 的 8 bit 指数）。块浮点（BFP）则缩减每个元素的动态范围，用一个由 $`k`$ 个元素共享的 scale $`\Delta`$ 来补偿，既摊薄 scale 的存储开销，又保持局部动态范围覆盖。例如 MXFP4 的 E2M1 只带 2 bit 元素指数，再配一个共享块 scale。OCP MX 规范把这套做法标准化，AMD Instinct CDNA4 提供原生硬件支持。

在 OCP MX 家族里，数值行为由三个配置轴决定：元素数据类型、scale 数据类型和块布局。NVFP4 则多了一个轴：额外的 per-tensor macroscale，同时它的块 scale 数据类型不同、块也更小。NVFP4 的 macroscale 是软件实现的，并非独占的硬件特性，所以可以用到别的块缩放格式上，本文也研究了加了 per-tensor macroscale 的 MXFP4。表 1 汇总了本文涉及的四种块缩放配置。

| Format | Element Datatype ($`x_q`$) | Block Layout (1 × k) | Scale Datatype ($`\Delta`$) | Macroscale |
|---|---|---|---|---|
| MXFP4 | E2M1 | 1 × 32 | E8M0 | None |
| MXFP4+Macroscale | E2M1 | 1 × 32 | E8M0 | BF16 |
| NVFP4 | E2M1 | 1 × 16 | E4M3 | BF16 |
| MXFP6 | E2M3 | 1 × 32 | E8M0 | None |

表 1：本文比较的 4 bit 与 6 bit 块浮点格式。MXFP4 与 MXFP4+macroscale 元素类型和块布局相同，区别只在有没有 per-tensor macroscale；NVFP4 使用更细的 E4M3 块 scale、更小的块和 per-tensor macroscale。

**Scale 的计算**：块 scale $`\Delta`$ 是块内 $`k`$ 个元素的函数。OCP MX 标准规定块 scale 用 2 的幂次（E8M0）类型。其配套论文给出对块 $`\lbrace x_1, \ldots, x_{32} \rbrace`$ 的两步算法：先取块最大绝对值的 log2 向下取整作为块指数：

```math
E_{block} = \left\lfloor \log_2 \max_{i=1}^{32} |x_i| \right\rfloor
```

再减去元素类型的最大可表示指数 $`e^{elem}_{max}`$ （FP4 E2M1 中 $`e^{elem}_{max} = 2`$ ）得到 scale：

```math
\Delta = 2^{E_{block} - e^{elem}_{max}}
```

这样做是把值相对块内最大幅值重新缩放，再取整与截断。由于每个块用自己局部统计量得出 scale，块缩放表示可以应对不同块之间范围的巨大差异，这对跨层、跨输入变化很大的 LLM 激活很有用。第 3 节会介绍 Midmax，它是这种 floor 取整 scale 选择的免校准替代。

NVFP4 采用两级缩放。首先由全张量最大值算出 per-tensor 高精度 macroscale $`\gamma`$ ：

```math
\gamma = \frac{\max(|X|)}{v^{FP4}_{max} \cdot v^{E4M3}_{max}}
```

其中 $`v^{FP4}_{max} = 6`$ 、 $`v^{E4M3}_{max} = 448`$ 分别是 E2M1 与 E4M3 的最大可表示值。然后每 16 个元素的块通过取整到最近的 E4M3 可表示值得到块 scale，用的仍是式 (1) 里的 $`\text{round}_F`$ ，只是 $`F = \text{E4M3}`$ ：

```math
\Delta = \text{round}_{E4M3}\left(\frac{\max_{i=1}^{16} |x_i|}{\gamma \cdot v^{FP4}_{max}}\right)
```

E4M3 允许非 2 的幂次块 scale，因此在每个块内提供更细的动态范围覆盖。

### 2.3 LLM 的训练后量化

PTQ 已成为高效部署 LLM 的关键手段。GPTQ 证明了 Transformer 权重可以量化到 3-4 bit 而损失很小，后续方法用别的重建目标来更好地保留层输出（文献 16、17）。针对激活量化的互补方法有：SmoothQuant 通过逐通道缩放把离群值难度从激活迁移到权重；LLM.int8() 把离群通道隔离出来用更高精度处理。量化误差并不局限在单层内，而是在网络中累积传播。序列式修正（文献 18）显式考虑前面层引入的噪声如何影响下游计算；Qronos 则说明，通过当前量化决策以及对尚未量化权重的更新来修正前面层累积的误差，可以显著改善低比特 PTQ。

这些方法虽然推进了低比特 PTQ 的水平，但大多是在固定格式配置下开发和评估的。PTQ 算法与 BFP 配置选择（块大小、scale 格式、macroscaling、scale 选择）之间的相互作用还缺乏研究。本文把 PTQ 算法作为扫描的一个维度：评估 GPTQ 与 Qronos，并和 RTN（就近取整，一个不学习的基线，逐个值独立取整到最近的可表示点，没有任何重建目标）比较，同时扫描格式与旋转选择。

### 2.4 Hadamard 旋转

Hadamard 之类的旋转变换已成为 PTQ 的重要预处理步骤：它把离群值摊到各个维度上，得到更平滑、对量化更友好的分布（文献 19、20、21）。Hadamard 矩阵 $`R`$ 是正交矩阵，元素为 $`\pm 1/\sqrt{h}`$ ，每个输入坐标以幅度 $`1/\sqrt{h}`$ 的系数混入每个输出坐标。集中在某一通道的大值因此会分散到许多旋转后的坐标里，降低了决定块 scale 的峰值通道幅度，使张量更容易量化。

对输入张量 $`X \in \mathbb{R}^{n \times d}`$ ，旋转实现为 $`\tilde{X} = XR`$ ，逆旋转被吸收到后续权重中： $`\tilde{W} = WR`$ ，于是 $`\tilde{X}\tilde{W}^{\top} = XW^{\top}`$ 精确保持不变。实践中 Hadamard 维度 $`h`$ 可能不等于 $`d`$ ，此时 $`R`$ 是块对角矩阵，用 $`h \times h`$ 的 Hadamard 块平铺 $`X`$ 的最后一维。块大小 $`h`$ 决定了离群值再分配的粒度：较小的块（如 $`h = 16`$ 或 $`h = 32`$ ）只在特征维度的子集内旋转，而全维旋转（ $`h = d`$ ）则全局地重新分布离群值，QuaRot（文献 20）等已有工作采用的就是后者。

## 3 面向有效 MXFP4 推理的 PTQ 配置

作者沿五个配置轴评估训练后量化表现：块 scale 格式、scale 选择、旋转、PTQ 算法和精度。表 2 给出汇总，下文逐项说明。

| 配置项 | 取值 |
|---|---|
| Rotation | None, Block-16, Block-32, Full |
| PTQ algorithm | RTN, Qronos, GPTQ |
| Activation precision | 4-bit, 6-bit |
| Weight precision | 4-bit, 6-bit |
| Block-scale datatype | E8M0, E4M3 |
| Scale selection | Stats, MSE, Midmax |
| Macroscaling | Yes, No |

表 2：PTQ 配置设置汇总。

**Macroscaling。** 已有工作研究过 Macro Block Scaling，即让 1 × 128 个元素共享一个更高精度的 scale（文献 12）。本文的 macroscale 则是每个张量一个高精度 scale。因为权重的 macroscale 可以离线算出，而激活的 macroscale 必须在线计算，所以对激活用一个计算更轻的方法，直接由张量级最大幅值得到 $`\gamma_{activation}`$ ：

```math
\gamma_{activation} = \frac{\max |X|}{v^{FP4}_{max}}
```

对权重 macroscale $`\gamma_{weight}`$ ，考虑每个块的绝对最大值 $`m_b`$ ，并令 $`s_b = m_b / v^{FP4}_{max}`$ 作为能把块内数值归一化到 FP4 范围的高精度 scale。E8M0 块 scale 没有尾数位，无法精确表示 $`s_b`$ ，所以由高精度 macroscale 来承接。 $`\gamma_{weight}`$ 取张量内全部 $`B`$ 个块的 $`s_b`$ 的几何平均；每个块相对 $`\gamma_{weight}`$ 的剩余差异，再由 E8M0 块 scale 在 2 的幂次精度内表示：

```math
\gamma_{weight} = 2^{\frac{1}{B}\sum_{b=1}^{B} \log_2(s_b)}
```

两种情形下的复合反量化都是 $`\hat{x} = \gamma \cdot \Delta_i \cdot x_q`$ ，其中 $`\Delta_i`$ 是第 $`i`$ 块的 E8M0 块 scale， $`\gamma`$ 是 $`\gamma_{activation}`$ 或 $`\gamma_{weight}`$ 。

**Scale 选择。** 考虑三种选择块 scale $`\Delta`$ 的策略：

- Stats：免校准，直接用块绝对最大值，按式 (4) 的 floor 取整规则算 scale。
- MSE：用一个校准集在少量候选 scale 里搜索，选使反量化块均方重建误差最小的那个，沿用标准的基于校准的取整做法（文献 16、17）。
- Midmax：Stats 的免校准改进，只适用于 2 的幂次 scale 格式。

对 2 的幂次块 scale，Stats 对 $`E_{block}`$ 做 floor 取整，这会使块内最大绝对值缩放后总是落在 $`[4, 8)`$ 里，因此超过 $`v_{max}`$ 的值会被截断。任何缩放后刚好略高于 $`v_{max}`$ 的值都被硬截断，尽管把块 scale 向上取整到下一个 2 的幂次本可以几乎不损失精度地容纳它。这种在可表示范围边界处的系统性截断，文献 12 也独立指出过。

作者提出 Midmax，一种免校准的 scale 选择策略：把取整判定边界上移到 $`v_{max}`$ 与下一个 2 的幂次的中点：

```math
v_{mid} = \frac{v_{max} + 2^{e_{max}+1}}{2}
```

其中 $`e_{max}`$ 是元素数据类型的最大指数。当（初始缩放后） $`\max_i |x_i| \lt v_{mid}`$ 时保留较紧的 scale；当 $`\max_i |x_i| \geq v_{mid}`$ 时 scale 向上取整到下一个 2 的幂次。这用小幅增加的取整误差换取了边界附近数值截断误差的降低。对 E2M1： $`v_{max} = 6.0`$ ， $`v_{mid} = 7.0`$ ；对 E2M3： $`v_{max} = 7.5`$ ， $`v_{mid} = 7.75`$ 。

与整数量化中最优截断阈值的已有工作（文献 22）不同，Midmax 工作在 BFP 硬件强加的离散 2 的幂次约束之内，不需要改动硬件数据通路。它只适用于 2 的幂次 scale 格式；E4M3 自带尾数位，不需要边界修正。对所有 E8M0 配置，权重使用 Midmax，激活仍用 Stats。

**Hadamard 旋转。** 按 2.4 节的方式在四种粒度上应用：不旋转、block-16（ $`h = 16`$ ）、block-32（ $`h = 32`$ ）和全尺寸（ $`h = d`$ ）。每种粒度都与扫描中所有 PTQ 算法、块 scale 格式、精度配置交叉评估。4.2 节说明 $`h`$ 的选择如何与块 scale 格式和 PTQ 算法相互作用。

**PTQ 算法。** 评估 GPTQ 与 Qronos 两种算法，对照基线是不带优化的 RTN。RTN 把每个值独立取整到最近的可表示点，用作衡量两种 PTQ 算法的基准。GPTQ（文献 6）是流行的误差修正方法，通过逐列求解加权最小二乘来最小化层级权重重建误差，并补偿之前已量化列产生的误差。Qronos（文献 8）在其基础上，通过当前量化决策及对未量化权重的更新来修正前面层累积的误差，并让这些修正考虑量化噪声向前传播的方式。这些方法在精度配置、scale 格式、scale 选择策略和旋转的各种组合下评估，从而既能测出每种 PTQ 算法的主效应，也能测出它们与格式和旋转选择的交互。

**精度配置。** 评估三种精度配置，以拆开激活与权重精度的影响：

- A4W4：激活和权重都用 E2M1（FP4）。
- A6W4：激活用 E2M3（FP6），权重仍是 E2M1，用来隔离"只提高激活精度、权重存储不变"的效果。
- A6W6：激活和权重都用 E2M3，作为更高精度的参考，衡量激活已为 FP6 时再提高权重精度带来的额外收益。

三者合起来勾勒出从 A4W4 到 A6W6 的两步路径：先提高激活精度，再提高权重精度。

## 4 结果

**实验设置。** 评估 6 个模型，涵盖两个家族、三种参数规模：Llama 家族的 Llama-3.2-1B、Llama-3.2-3B、Llama-3.1-8B，以及 Qwen 家族的 Qwen3-1.7B、Qwen3-4B、Qwen3-8B。除非另行说明，使用 base 模型，并会明确标注是否为指令微调版本。所有权重被量化到目标格式和精度，非线性层保持 BF16。对给定格式和精度，把"baseline" PTQ 配置定义为：不旋转、RTN、MSE scale 选择、该格式的默认 macroscaling 配置。

零样本精度在五个常识基准上报告：ARC-Easy、ARC-Challenge（文献 23）、HellaSwag（文献 24）、PIQA（文献 25）和 WinoGrande（文献 26），主指标是这五项的平均精度。全部结果用 LM evaluation harness、PyTorch 2.9.1 与 ROCm 6.4 得到。对 Llama-3.1-8B 指令微调版，另外评估 GSM8K 数学推理（文献 27）。全文中所有报告的精度变化（如 "+1.3%"）都是精度百分点的绝对差，而不是相对提升。

### 4.1 配方与格式同样重要

本研究的核心观察是：微缩放格式的精度强烈依赖量化配方。图 1 对每个模型画出了所有评估的 PTQ 配置在 MXFP4 与 NVFP4 下的平均基准精度。有两个现象引出后续分析。其一，同一格式内部不同配方之间的精度差异，与格式之间的差距相当甚至更大，凸显了选配方的重要性。其二，有效配方依赖格式：例如对 Llama-3.2-3B，最强的 NVFP4 配置使用 Qronos，而最强的 MXFP4 配置使用 GPTQ 加 Midmax scale 选择。配方合适时，两种格式精度都有竞争力，没有一方在所有模型和任务上始终领先。

这些观察促使作者研究每种格式对所搭配技术的响应。后续小节依次考察旋转、PTQ 算法、scale 选择、macroscaling 与精度的作用以及它们与底层格式的交互；4.6 节再总结每种数据类型表现最好的配方。

![图 1：每个点是某模型的一种 PTQ 配置在 MXFP4（横轴）与 NVFP4（纵轴）下的平均精度；对角线之上的点表示 NVFP4 得分更高，高亮点是该模型找到的最佳配置。每个面板内点的大幅分散说明量化配方对精度的影响与块格式选择相当，且 MXFP4 与 NVFP4 的最佳配方不必相同。配方合适时两种格式都能达到有竞争力的精度，没有哪一个在所有模型上都领先。](images/fig1.png)

### 4.2 旋转与 PTQ 算法互补

如上所述，为一种格式调好的配方不能直接迁移到另一种，Hadamard 旋转就是一个清楚的例子。如图 2 所示，A4W4 下旋转对两种格式的影响截然不同。

对 MXFP4，每种旋转粒度在三种 PTQ 方法下都提高了平均精度，其中 Block-16 与 Block-32 的收益最强也最稳定。配合 GPTQ 或 Qronos 时，这些块级旋转相对不旋转提升约 0.9-1.1%，而 RTN 下只有 0.44-0.64%。这说明旋转和 PTQ 处理的是互补的误差来源：旋转在量化前重新分布离群值，PTQ 则降低剩下的重建误差。

NVFP4 呈现相反趋势：在图 2 的九个配置中，旋转让平均精度下降的有八个。GPTQ 和 Qronos 相对 RTN 缓和了这种退化，但没能让旋转稳定变为有益。只有 Block-32 配 Qronos 带来正的平均增益，且仅为 0.10%。这与 Egiazarian 等人（文献 11）一致，他们同样观察到对 NVFP4 做 Hadamard 旋转会降低性能。一个可能的解释是：NVFP4 较小的块与更细的 E4M3 scale 已经捕获了更多局部变化，留给旋转去修正的残余误差更少。

![图 2：Hadamard 旋转 × PTQ 方法。A4W4 下 NVFP4（左）与 MXFP4（右）在不同 Hadamard 尺寸（横轴）上相对不旋转的平均精度增益。平均而言，Hadamard 旋转对 NVFP4 没有正面作用，却给 MXFP4 带来显著收益。这些是对所有配置取平均得到的趋势，针对某个模型的最佳 PTQ 配方未必遵循此趋势（见表 6）。](images/fig2.png)

旋转粒度还会进一步塑造这种交互。对 MXFP4，全尺寸旋转的增益小于块级旋转；对 NVFP4，它造成了一些最大的精度下降。可见，宽范围的离群值再分配并不天然优于块内旋转。总体而言，块级旋转是 MXFP4 上 GPTQ 与 Qronos 的有效补充，而同样的预处理对 NVFP4 基本多余或有害。这些聚合趋势提供了有用的默认选择，不过表 6 中针对模型的配方也确认，没有哪种旋转与 PTQ 组合是处处最优的。

### 4.3 PTQ 算法的效果取决于模型与格式

接下来单独看 PTQ 算法本身的作用。图 3 表明，GPTQ 与 Qronos 在不同模型或格式上都没有一方始终最优：Qwen3-8B 的最佳整体配置是 GPTQ 配 MXFP4，而 Llama-3.1-8B 用 Qronos 配 NVFP4 达到最高精度。配置的分布还显示，对一种格式表现好的 PTQ 方法不一定能迁移到另一种。尽管有这种配置依赖性，两种方法相对 RTN 都带来明确提升。在整个 MXFP4 扫描上平均，GPTQ 提升 1.32%，Qronos 提升 1.03%；NVFP4 也受益，但幅度较小，GPTQ 平均 0.78%，Qronos 平均 0.88%。因此 PTQ 给 MXFP4 带来更大的平均精度恢复，GPTQ 尤其明显，这表明其更粗的 2 的幂次缩放留下了更多可通过重建感知优化来纠正的量化误差。

此外图 3（右）显示 PTQ 增益的大小在不同模型间差异很大：较小的模型通常从 GPTQ 与 Qronos 获得更大的精度提升，模型变大后收益收窄。尽管如此，两种技术在所有被评估的 MXFP4 模型上都有益。

![图 3：A4W4 下的 PTQ 算法表现。左与中：Qwen3-8B 与 Llama-3.1-8B 的最佳配置分别是 GPTQ + MXFP4 与 Qronos + NVFP4，没有哪种 PTQ 方法在所有模型或数据类型上都最优。右：对 MXFP4，GPTQ 与 Qronos 相对 RTN 都取得明确的平均精度增益，说明 PTQ 算法是最大化量化模型表现的必备工具。](images/fig3.png)

### 4.4 Midmax 提供免校准的 scale 选择

图 4 比较了 Midmax 与标准 floor 取整 scale 选择在不同模型、旋转粒度和 PTQ 方法下的表现。在整个扫描上平均，Midmax 提升精度 0.12%，并在 67% 的"模型、旋转、PTQ"组合上优于 floor 取整。平均提升虽不大，但增益的一致性表明，即使已做旋转和 PTQ，scale 选择仍然重要。

Midmax 的收益强烈依赖周围配置。不旋转时，Midmax 平均提升 0.25%，其中 Qwen3-8B 提升 0.62%；Block-16 旋转下增益可以忽略，但 Block-32 旋转下又回升到 0.20%。所以 Midmax 与 Hadamard 旋转既不是完全可加，也不是完全冗余：二者都降低离群值带来的误差，但作用在量化的不同阶段，在部分配置中仍然互补。

与 PTQ 的交互更为突出：搭配 Qronos 时 Midmax 提升 0.30%，GPTQ 为 0.06%，RTN 为 0.02%。这说明在 Qronos 修正了重建与误差传播效应之后，减少 2 的幂次 scale 边界附近的截断仍有价值。Midmax 并非处处优于 MSE 这类需要校准的策略，但它在无需校准数据或额外预处理的情况下，对 floor 取整给出了可靠提升。因此它最适合作为对敏感 MXFP4 配置的低成本 scale 选择，尤其是在旋转之后仍残留离群值时。

![图 4：不同 Hadamard 尺寸 {无(-)、16、32、全尺寸(F)} 与 PTQ 方法 {RTN、GPTQ、Qronos} 下 Midmax 在 Qwen 与 Llama 家族上的表现。Midmax 有能力显著提高 A4W4 下 MXFP4 的平均精度，尤其是 Qronos 配置。](images/fig4.png)

### 4.5 把 NVFP4 式 macroscaling 用到 MXFP4 上

作者给 MXFP4 加上软件辅助的 per-tensor macroscale，把得到的 MXFP4+macroscale 配置与标准 MXFP4 比较。这个改动并没有把 MXFP4 变成 NVFP4（二者的块大小和块 scale 数据类型仍然不同），目的是检验 NVFP4 内在的缩放机制对 MXFP4 是否也有益。

A4W4 下，macroscaling 一般会降低 MXFP4 的平均基准精度。图 5 在 Qwen3-4B、Qwen3-8B、Llama-3.2-3B 和 Llama-3.1-8B 上比较了加与不加 macroscaling 的 MXFP4 配置。所有模型中，带 macroscale 的配置大多位于其标准 MXFP4 对应点的左侧，平均下降 0.66-0.85%，取决于模型。这一趋势在精度最高的那批 MXFP4 配置中同样成立：macroscaling 并没有系统性地使它们靠近 NVFP4，反而常常拉大差距。

效果并非在所有配置上一致：图 5 里少数向右的偏移表明个别配置有孤立的提升，但这些收益不足以逆转任何一个模型的总体趋势。因此，尽管 macroscaling 是完整 NVFP4 格式的重要组成，其收益并不会直接迁移到 MXFP4。

![图 5：NVFP4 式 macroscaling 对 MXFP4 的影响。在与图 1 相同的实验设置下，比较原始 MXFP4 结果与加了 NVFP4 式 macroscaling 的 MXFP4。每个配置的水平位移表示应用 macroscale 带来的 MXFP4 精度变化。在表现最好的 MXFP4 PTQ 配置中，macroscaling 并不能提升平均精度。](images/fig5.png)

尽管平均精度下降，macroscaling 对个别任务仍可能有益。在 Llama-3.1-8B-Instruct 上，它把作者最佳 MXFP4 的精度从 77.0% 提高到 77.2%（WinoGrande），从 78.7% 到 78.8%（HellaSwag），从 79.6% 到 81.9%（GSM8K）（表 3）。因此最大的收益在 GSM8K，两个常识基准上的提升较小。作为对照，带 macroscale 的 MXFP4 在 WinoGrande 上超过了 Egiazarian 等人（文献 11）报告的最佳逐任务 NVFP4 结果（77.2% 对 75.2%），在 HellaSwag（78.8% 对 79.5%）和 GSM8K（81.9% 对 82.6%）上则仍低于他们。这些比较取的是每个任务、每种格式的最佳报告值，所以不一定对应同一种 PTQ 配方。

表 3：Llama-3.1-8B 指令微调版在 WinoGrande、HellaSwag 和 GSM8K 上的精度（%）。"in-house" 使用作者的最佳配置。Egiazarian 等人（文献 11）的每个条目是该任务与格式的最佳报告结果，可能来自不同的 PTQ 方法。

| Format | Source | WinoGrande | HellaSwag | GSM8K |
|---|---|---|---|---|
| BF16 | in-house | 78.1 | 80.1 | 85.4 |
| NVFP4 | Egiazarian et al. (11) | 75.2 | 79.5 | 82.6 |
| NVFP4 | in-house | 75.6 | 79.3 | 82.7 |
| MXFP4 | Egiazarian et al. (11) | 74.8 | 75.3 | 75.7 |
| MXFP4 | in-house | 77.0 | 78.7 | 79.6 |
| MXFP4 + macroscale | in-house | 77.2 | 78.8 | 81.9 |
| MXFP6 act + MXFP4 wt | in-house | 78.3 | 80.1 | 85.7 |

### 4.6 配置选择必须联合评估

表 4 把扫描中观察到的主要效应放在同一尺度上。在保持 A4W4 精度的改动里，GPTQ 与 Block-32 旋转对 MXFP4 的平均增益最大，分别提升 1.32% 与 1.17%；Midmax 增益较小，但免校准，不旋转时为 0.25%。对 NVFP4 效果不同：GPTQ 只带来较小的 0.78%，而 Block-32 旋转使平均精度下降 0.45%。这些差异解释了为什么同一套量化配方不能在两种格式间等同迁移。

当有更多精度可用时，把激活精度从 A4W4 提升到 A6W4，MXFP4 精度提高 1.74%；随后把权重精度从 A6W4 提升到 A6W6，再增加 1.26%。

表 4：不同 PTQ 配置下观察到的一般趋势。报告主要配置选择带来的平均精度变化，结果是在其余兼容配置上取平均。

| Configuration change | MXFP4 | NVFP4 |
|---|---|---|
| Activation precision: A4W4 to A6W4 | +1.74 | – |
| Weight precision: A6W4 to A6W6 | +1.26 | – |
| GPTQ over RTN | +1.32 | +0.78 |
| Block 32 over no rotation | +1.17 | −0.45 |
| Midmax over floor, without rotation | +0.25 | – |
| Adding a macroscale at A4W4 | −0.66 | built in |

平均效应提供了有用的指引，但并不构成通用配方。表 5 表明，六个模型中有五个的最佳 MXFP4 配置选用 GPTQ，而有五个的最佳 NVFP4 配置选用 Qronos。六个最佳 MXFP4 配置中有五个用到块级旋转，而 NVFP4 偏好的旋转涵盖不旋转、Block-16、Block-32 与全尺寸。Scale 选择同样依赖模型：最佳 MXFP4 配置在 MSE 与 Midmax 之间平分，NVFP4 主要偏好 Stats，但在两个 Llama 模型上选了 MSE。

表 5：各模型下 MXFP4 与 NVFP4 的最佳配置。

| Model | MXFP4 PTQ Method | MXFP4 Rotation | MXFP4 Scale | NVFP4 PTQ Method | NVFP4 Rotation | NVFP4 Scale |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | GPTQ | Block 16 | MSE | Qronos | Block 32 | Stats |
| Qwen3-4B | GPTQ | Block 16 | Midmax | Qronos | None | Stats |
| Qwen3-8B | GPTQ | Full | MSE | Qronos | Full | Stats |
| Llama-3.2-1B | GPTQ | Block 16 | MSE | GPTQ | Block 16 | MSE |
| Llama-3.2-3B | GPTQ | Block 32 | Midmax | Qronos | None | Stats |
| Llama-3.1-8B | Qronos | Block 32 | Midmax | Qronos | Block 32 | MSE |

这些结果指向一个有用的默认配方，但如表 5 所示，没有哪个配置对每个模型都最优。对 A4W4 的 MXFP4，PTQ 与块级旋转带来最大且最一致的增益，Midmax 再提供一份免校准的额外提升，三者合计使精度比基线提高约 3%。对 NVFP4，Qronos 被选中更多，旋转则需要更针对模型的谨慎处理。如果这套 A4W4 配方精度不够，转到 A6W4 是有效的下一步，不过作者没有评估互补的 A4W6 配置，因此无法判断先提高权重精度是否同样甚至更有效。Macroscaling 则应保留给那些其针对性收益值得为 MXFP4 增加它的任务和精度区间。因此恰当的比较单位是完整的量化配置，而非块格式本身：格式、PTQ 算法、旋转粒度、scale 选择、macroscaling 与元素精度共同决定最终精度。

## 5 结论

精确的微缩放量化需要联合选择数值格式、PTQ 算法、旋转与 scale 选择策略。在所评估的六个语言模型上，MXFP4 与 NVFP4 都没有一方始终精度更高，两者最强的配方也不同。结果给出三个实用结论：

1. GPTQ 配块级旋转是 MXFP4 的强起点，而 NVFP4 更常偏好 Qronos，并且从旋转中获益通常较少。
2. 免校准的 Midmax 在 67% 的评估配置上优于基于 floor 的 scale 选择；而为 MXFP4 增加 per-tensor macroscale 虽有选择性的任务级收益，平均精度并未提高。
3. A6W4 在保留 4 bit 权重存储的同时恢复精度，在 Llama-3.1-8B-Instruct 的三个评估任务上持平或超过作者的 BF16 基线。

总之，这些发现支持选择并评估完整的量化配方，把针对格式的默认值作为按模型调优的起点。

## 参考文献

原文列出 27 篇参考文献（含 OCP MX 规范、GPTQ、SmoothQuant、Qronos、QuaRot、SpinQuant、Egiazarian 等 "Bridging the gap between promise and performance for microscaling FP4 quantization"、Chhugani 等的 MXFP4 误差降低策略工作等），此处不逐条转写，编号见正文引用。

## 附录

### 附录 A：扩展到全部六个模型的 MXFP4 与 NVFP4 对比

附录把图 1 的比较扩展到 Qwen3 与 Llama 家族的更多模型。图 6 给出成对比较：每个点代表同一模型、同一 PTQ 配置分别在 MXFP4 与 NVFP4 下的结果。点到对角线的距离因此衡量了在其他量化选择固定时，只换块格式带来的影响。

扩展结果再次说明两种格式没有谁全面占优：MXFP4 在 Qwen3-4B 和 Qwen3-8B 上达到最高峰值精度，而 NVFP4 在 Qwen3-1.7B 以及评估的 Llama 模型上达到最高峰值。同时，每个模型内部的大幅分散表明，PTQ 配置对精度的影响可以与 MXFP4/NVFP4 的选择一样大。因此，基于单一共享 PTQ 配方的比较，可能无法反映任一格式所能达到的最佳性能。

![图 6：MXFP4（横轴）与 NVFP4（纵轴）在各 PTQ 配置下的平均基准精度，扩展到全部六个模型；对角线之上的点是 NVFP4 得分更高的配置，高亮点标出每个模型找到的最佳配置。MXFP4 在 Qwen3-4B 与 Qwen3-8B 上达到最高峰值精度，NVFP4 在 Qwen3-1.7B 与所评估的 Llama 模型上达到最高峰值。每个面板内的大幅分散说明 PTQ 配方对精度的影响与块格式选择相当。](images/fig6.png)

### 附录 B：macroscale 的更多结果

NVFP4 与 MXFP4 的一个核心差别在于 scale 的表示方式：NVFP4 把 E4M3 块 scale 与高精度的 per-tensor macroscale 结合起来（文献 11），而标准 MXFP4 用 E8M0 块 scale、没有额外的张量级 scale。由此自然会问：macroscale 的好处是专属于它与 NVFP4 格式的交互，还是也能改善 MXFP4？为了隔离这一设计选择，作者给 MXFP4 加上类似的软件辅助 macroscale，并与其他条件完全相同的标准 MXFP4 配置比较。得到的格式仍不同于 NVFP4，因为它的块大小和块 scale 数据类型没变。

汇总结果起初表明这种收益不会迁移：图 8 显示，A4W4 下加 macroscale 一般会降低平均基准精度。对 Llama-3.2-1B，更广的配置扫描产生的平均下降为 0.66% 到 0.85%。所以，虽然 macroscaling 是 NVFP4 的有机组成，把它加到 MXFP4 上并不是普遍的改进。它与 MXFP4 更大的块和 2 的幂次 E8M0 scale 的交互，看来不同于它在 NVFP4 里的角色。

![图 7：NVFP4 式 macroscaling 对 MXFP4 的影响。使用与图 1 相同的 PTQ 配置，比较 Llama-3.2-1B 上原始 MXFP4 结果与应用 macroscaling 后的结果。水平位移表示给定配置下 macroscale 引起的 MXFP4 精度变化。分别展示 WinoGrande、ARC-Challenge 与平均精度。NVFP4 式 macroscaling 一般会降低 MXFP4 的平均精度，但带来与任务相关的收益，尤其在 WinoGrande 上，说明其效果同时取决于 PTQ 配置和下游任务。](images/fig7.png)

![图 8：NVFP4 式 macroscaling 对 MXFP4 的影响：平均精度。使用与图 6 相同的 PTQ 配置，比较每个模型上原始 MXFP4 结果与应用 macroscaling 后的结果。水平位移表示给定配置下 macroscale 引起的 MXFP4 精度变化。展示的是平均精度。NVFP4 式 macroscaling 一般会降低 MXFP4 的平均精度，但带来与任务相关的收益，尤其在 WinoGrande 上（见图 9），说明其效果同时取决于 PTQ 配置与下游任务。](images/fig8.png)

不过平均值掩盖了更有选择性的任务级效应。如图 7 和图 9 所示，在 WinoGrande 上，macroscaling 对 Llama-3.2-1B 在每一个评估配置下都提升了精度，即使总体精度下降也是如此；ARC-Challenge 与平均精度上的偏移较小，也不太一致。因此 macroscaling 并非均匀地改善 MXFP4，而是以可能有利于特定下游任务的方式改变了量化误差。

![图 9：NVFP4 式 macroscaling 对 MXFP4 的影响：WinoGrande。与图 8 相同，但在 WinoGrande 任务上评估。](images/fig9.png)

这种有条件的收益在不同精度区间和模型设置里也出现：在 A6W6 下，平均效应反转，macroscaling 带来 0.69% 的平均提升。表 3 在指令微调的 Llama-3.1-8B 上给出了另一个例子，并包含 Egiazarian 等人（文献 11）报告的逐任务最佳 MXFP4 与 NVFP4 结果；已发表条目在不同任务上可能使用不同的 PTQ 方法。作者自己最佳的标准 MXFP4 在 WinoGrande、HellaSwag 和 GSM8K 上分别是 77.0%、78.7% 和 79.6%，最佳带 macroscale 的 MXFP4 则为 77.2%、78.8% 和 81.9%。相对每个任务的最佳报告 NVFP4 结果，带 macroscaling 的 MXFP4 在 WinoGrande 上更高（77.2% 对 75.2%），在 HellaSwag（78.8% 对 79.5%）和 GSM8K（81.9% 对 82.6%）上更低。作者自己的 NVFP4 配置在 HellaSwag 和 GSM8K 上也高于带 macroscaling 的 MXFP4。

这些结果把 NVFP4 式 macroscaling 定位为 MXFP4 的"有针对性的扩展"，而不是普遍有益的附加项：其价值取决于下游任务与精度区间。它在评估中最清晰的收益是 Llama-3.1-8B-Instruct 的 GSM8K，可能是因为块缩放之后张量级的范围变化仍然重要，但作者没有评估足够多的模型和数学基准，因而不能断言这种模式在一般的数学推理上成立。

### 附录 C：PTQ 方法与旋转的更多结果

图 10 按 PTQ 方法拆分 A4W4 结果。GPTQ 与 Qronos 的相对优劣在不同模型与格式上会变化：GPTQ 更常产生最强的 MXFP4 配置，Qronos 更常产生最强的 NVFP4 配置，但这两种模式都不是普适的。这种交互说明，为一种块格式选定的 PTQ 方法，不应被默认为能最优地迁移到另一种。

![图 10：A4W4 下的 PTQ 方法表现。没有哪种 PTQ 方法在所有模型或数据类型上都最优。](images/fig10.png)

图 11 给出 Hadamard 旋转相对相应无旋转配置的平均精度增益。对 NVFP4，各旋转尺寸下的平均效应很小或为负；MXFP4 的获益更一致，其中 Block-32 旋转的平均提升最强。增益也依赖于 PTQ 方法，表明旋转与基于重建的量化应被看作 PTQ 配方中相互作用的组成部分。

这些聚合趋势并不意味着 Block-32 旋转对每个模型都最优：个别配置可能偏好不旋转、Block-16 或全尺寸旋转。表 6 把旋转结果放进完整配置扫描的背景中，并报告每个模型与数据类型下观察到的最佳与最差精度。

![图 11：Hadamard 旋转 × PTQ 方法。展示 NVFP4（下）与 MXFP4（上）在 A4W4 下，不同 Hadamard 尺寸相对不旋转的平均精度增益，按模型分列。平均而言，Hadamard 旋转对 NVFP4 没有正面作用，却给 MXFP4 带来显著收益。这些是对所有配置平均得到的趋势，针对某个模型的最佳 PTQ 配方未必遵循此趋势，如表 6 所示。](images/fig11.png)

表 6 中的配置差距量化了联合调节 PTQ 方法、旋转与 scale 选择的重要性。对每个被评估的模型，MXFP4 的"最佳到最差"差距都大于 NVFP4，说明它对 PTQ 配方更敏感。这种敏感性既带来配方不匹配时更大的风险，也带来针对格式调优时更大的潜在收益，Qwen3-4B 与 Qwen3-8B 上最强的结果就是例证。

表 6：对模型与数据类型并不存在唯一胜出的 PTQ 配方，这强化了为每个模型评估多种 PTQ 配置的必要性。Gap 为各配置平均精度的最佳值与最差值之差。原文以粗体标出每个模型的最高峰值精度（此处对应：Qwen3-1.7B 为 NVFP4 46.80，Qwen3-4B 为 MXFP4 49.49，Qwen3-8B 为 MXFP4 54.00，Llama-3.2-1B 为 NVFP4 53.94，Llama-3.2-3B 为 NVFP4 61.68，Llama-3.1-8B 为 NVFP4 67.40）。

| Model | Datatype | Best Acc. (%) | Worst Acc. (%) | Gap | Best Configuration |
|---|---|---|---|---|---|
| Qwen3-1.7B | NVFP4 | 46.80 | 43.32 | 3.48 | Block-32 + Qronos + Stats |
| Qwen3-1.7B | MXFP4 | 46.66 | 40.99 | 5.67 | Block-16 + GPTQ + MSE |
| Qwen3-4B | NVFP4 | 49.32 | 46.63 | 2.69 | No rotation + Qronos + Stats |
| Qwen3-4B | MXFP4 | 49.49 | 46.23 | 3.27 | Block-16 + GPTQ + Midmax |
| Qwen3-8B | NVFP4 | 52.91 | 51.08 | 1.83 | Full + Qronos + Stats |
| Qwen3-8B | MXFP4 | 54.00 | 49.54 | 4.46 | Full + GPTQ + MSE |
| Llama-3.2-1B | NVFP4 | 53.94 | 50.89 | 3.05 | Block-16 + GPTQ + MSE |
| Llama-3.2-1B | MXFP4 | 53.36 | 47.49 | 5.87 | Block-16 + GPTQ + MSE |
| Llama-3.2-3B | NVFP4 | 61.68 | 58.70 | 2.98 | No rotation + Qronos + Stats |
| Llama-3.2-3B | MXFP4 | 61.25 | 57.04 | 4.21 | Block-32 + GPTQ + Midmax |
| Llama-3.1-8B | NVFP4 | 67.40 | 65.28 | 2.12 | Block-32 + Qronos + MSE |
| Llama-3.1-8B | MXFP4 | 66.59 | 62.40 | 4.19 | Block-32 + Qronos + Midmax |
