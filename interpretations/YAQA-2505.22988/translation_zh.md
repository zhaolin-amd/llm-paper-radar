# 模型保持型自适应取整（Model-Preserving Adaptive Rounding，YAQA）

> 中文翻译 — arXiv:2505.22988v3，原文许可 CC BY 4.0（作者 Albert Tseng, Zhaofeng Sun, Christopher De Sa），本译文为完整中文翻译，公式与表格数字照录原文。
>
> 原文链接：https://arxiv.org/abs/2505.22988

作者：Albert Tseng, Zhaofeng Sun, Christopher De Sa（Cornell）

## 摘要

LLM 量化的目标，是得到一个压缩后的模型，使其输出分布尽可能接近原模型。为了让问题可解，大多数量化算法把每一层的即时激活误差（immediate activation error）最小化，以此作为端到端误差的代理。然而这忽略了后续各层的影响，因此是一个很差的代理。本文提出 Yet Another Quantization Algorithm（YAQA），一种直接考虑网络输出处误差的新型自适应取整算法。YAQA 给出了一系列理论结果，最终得到量化算法的首个端到端误差界。首先，我们通过自适应取整算法所用 Hessian 近似的结构，刻画其收敛时间。随后我们证明，端到端误差可以由该近似与真实 Hessian 的余弦相似度来界定。这自然导出一种 Kronecker 分解近似，以及相应的近似最优 Hessian 草图（sketch）。YAQA 可证明优于 GPTQ/LDLQ，并在经验上相对这些方法把 KL 散度降低约 $`30\%`$ 。YAQA 甚至取得了比量化感知训练更低的 KL。这转化为下游任务上的最先进表现，并且不增加任何推理开销。

关键词：机器学习，ICML，量化，压缩，Hessian

## 1 引言

现代大语言模型（LLM）包含数十亿参数，给高效部署带来挑战（Team et al., 2025；Tseng and De Sa, 2026）。改善 LLM 推理成本收益权衡的一种方式，是把高精度模型参数 $`\theta^{*}`$ 量化为低精度表示。在访存受限的场景中，这降低了带宽需求；在计算受限的场景中，硬件支持的数据类型提高了吞吐。从根本上说，量化框架（例如 QuIP#）由两部分组成：一个量化器 $`\mathcal{Q}`$ （例如 E8P），它定义一组可表示的点 $`C`$ ；以及一个取整算法（例如 LDLQ），它把 $`\theta^{*}\to C`$ 做分配。量化器受推理约束的限制，而取整算法则为最终模型提供了灵活性。

取整算法的目标是尽可能保持原模型的输出：

```math
\hat{\theta}\leftarrow\arg\min_{\theta\in C}\;\mathbb{E}_{X\sim\mathcal{D}}\left[D_{\text{KL}}(M(\theta^{*},X)\|M(\theta,X))\right]\qquad(1)
```

其中 $`M`$ 是模型架构， $`M(\theta^{*},X)`$ 是原模型输出， $`M(\theta,X)`$ 是量化模型输出， $`X`$ 是从数据分布 $`\mathcal{D}`$ 中采样的输入样本。由于离散优化的组合性质，精确求解式 (1) 是不可行的。现代量化框架转而采用两类方法：一类是一阶的下降式方法，例如量化感知训练（QAT）；另一类是二阶的自适应取整算法，例如 GPTQ（Team et al., 2025；Frantar et al., 2023）。前者需要大量计算来"学习"量化表示，后者则用二阶统计量对各个层逐层做算法式取整。

要用二阶统计量对一层取整，令 $`\mathcal{L}(W)`$ 表示把该层权重改为 $`W`$ 、其余所有权重保持 $`\theta^{*}`$ 中的取值时，式 (1) 的损失。则

```math
\mathcal{L}(W)\approx\frac{1}{2}\mathrm{vec}(W-W^{*})^{T}(\nabla^{2}\mathcal{L}(W^{*}))\mathrm{vec}(W-W^{*})\qquad(2)
```

其中 $`W^{*}\in\mathbb{R}^{m\times n}`$ 是原始权重；由于 $`D_{\text{KL}}`$ 在原模型处取最小值，涉及 $`\nabla\mathcal{L}(W^{*})`$ 的一阶项为 0。注意，这只是对单层端到端损失的标准二阶近似。由于 $`\nabla^{2}\mathcal{L}(W^{*})\in\mathbb{R}^{mn\times mn}`$ 太大而无法直接操作，现代自适应取整算法使用对 $`\nabla^{2}\mathcal{L}(W^{*})`$ 的结构化近似（俗称"Hessian"）所提供的信息来对 $`W^{*}`$ 的元素取整。

例如，被广泛使用的 GPTQ 算法用即时逐层激活误差的 Hessian 来代替 $`\nabla^{2}\mathcal{L}(W^{*})`$ （Frantar et al., 2023）。与 $`\mathcal{L}`$ 一样，该目标的最小值也在原模型处取得，但由于它忽略了量化对后续层的影响，所以并不是一个很好的代理。较新的方法如 GuidedQuant 和 SqueezeLLM，探索了用经验 Fisher 的块对角近似来引入 $`\nabla^{2}\mathcal{L}(W^{*})`$ 的更多信息（Kim et al., 2025；Kim et al., 2023）。遗憾的是，这些结构化近似大多是临时拼凑的（ad-hoc），无论是其结构还是所用的近似，都缺乏理论依据。因此它们的表现不及 YAQA。

这引出一个问题：Hessian 草图具备哪些基本性质，才能得到易于处理、且能产出高质量模型的自适应取整算法？本文的回答是 Yet Another Quantization Algorithm（YAQA）——一种面向仅权重 LLM 训练后量化的新型自适应取整算法，它首次为量化算法给出了端到端量化误差的界。YAQA 把 LDLQ 推广为考虑整个模型的误差，在渐近开销相同的前提下，可证明地更好地最小化 KL。

YAQA 依赖几个关键的理论洞见。我们首先刻画 LDLQ 的收敛时间，并指出要使其可行，Hessian 近似必须具有某些结构性质。这自然导出一种 Kronecker 分解的 Hessian 近似，它允许在取整时进行对称的输入侧与输出侧反馈。接着我们证明，YAQA 自适应取整算法的 KL 可以由其 Hessian 与 $`\nabla^{2}\mathcal{L}(W^{*})`$ 之间的余弦相似度来界定。这启发了 YAQA 的 Hessian 草图：它们对 $`\nabla^{2}\mathcal{L}(W^{*})`$ 做幂迭代，以得到近似最优的 Hessian。经验上，YAQA 相对 LDLQ 把 KL 降低约 $`30\%`$ ，取得比 QAT 更低的 KL，并在 PTQ 质量上创下新的最先进水平。总结起来，我们：

1. 提出 YAQA，一种新的量化算法，它把局部自适应取整方法推广为优化端到端 KL，并且可证明优于 GPTQ 和 LDLQ。

2. 刻画了既能使自适应取整算法易于处理、又能得到高质量量化模型的 Hessian 草图所需满足的条件（desiderata），并证明了首个关于端到端量化误差的理论界。

3. 证明 YAQA 取得了显著低于现有取整算法（包括 QAT）的 KL，并取得最先进的下游结果。

## 2 背景

### 2.1 大语言模型量化

LLM 量化方法大体分为两类：训练后量化（PTQ）和量化感知训练（QAT）。在 PTQ 中，模型在训练完成之后被压缩；而 QAT 以及低精度训练方法则通过修改训练配方，直接产出原生量化的模型（Nagel et al., 2022；Tseng et al., 2025）。虽然 PTQ 凭借较强的质量和相对较低的成本而流行，QAT 能以大量额外计算为代价产出更好的模型。然而，PTQ 与 QAT 并非完全正交。近来出现了一类 PTQ 方法，其权重在一个受限的子空间上被"学习"。例如，DiscQuant 对完整模型的 KL 做下降，但限制参数只能向上或向下取整；PV-Tuning 在每一步只优化选定的参数子集（Chee et al., 2025；Malinovskii et al., 2024）。

#### 2.1.1 局部逐层取整

大多数量化算法使用 $`H_{1}`$ ——即时激活误差（ $`\|x(W-W^{*})^{T}\|_{F}^{2}`$ ）的 Hessian——作为 $`\nabla^{2}\mathcal{L}(W^{*})`$ 的近似。 $`H_{1}\in\mathbb{R}^{n\times n}=\mathbb{E}[x^{T}x]`$ ，其中 $`x\in\mathbb{R}^{1\times n}`$ 是该层的输入激活，期望取自某个数据分布。 $`H_{1}`$ 只需前向传播即可算出，因此获取成本很低。在 GPTQ 和 LDLQ（二者等价）中， $`W^{*}`$ 的各列依次被取整，并带有来自 $`H_{1}`$ 的 Cholesky 分解的线性反馈。在本文余下部分，我们采用 Chee et al. (2023) 对 LDLQ 的表述来同时指代二者。AWQ 用 $`H_{1}`$ 的对角线给输入通道加权（Lin et al., 2023）。Chee et al. (2023) 证明了 LDLQ 的误差可由 $`H_{1}`$ 的非相干性（incoherence）的一个增函数来界定，直观上，它度量重要取整方向的均匀程度。

**定义 2.1**（（Chee et al., 2023））。如果 Hessian $`H\in\mathbb{R}^{n\times n}`$ 的特征分解 $`H=Q\Lambda Q^{T}`$ 满足 $`\max_{i,j}\;|Q_{ij}|=\max_{i,j}\;|e_{i}^{T}Qe_{j}|\leq\mu/\sqrt{n}`$ ，则称 $`H`$ 是 $`\mu`$-非相干的。

为了降低 $`H_{1}`$ 的 $`\mu`$ ，Chee et al. (2023) 提出了非相干处理（incoherence processing），它通过快速随机正交变换使 $`H_{1}`$ 和 $`W^{*}`$ 的分布更集中。在 QuIP# 中，Tseng et al. (2024a) 用随机 Hadamard 变换（RHT）实现了这一点，它同时使 $`W`$ 近似服从高斯分布。

#### 2.1.2 全模型自适应取整

由于 $`H_{1}`$ 忽略了后续层对量化的影响，用 $`H_{1}`$ 量化并不总能降低 KL。OBS、AdaRound、SqueezeLLM 和 GuidedQuant 等方法探索了使用任务损失（下一 token 交叉熵）上的经验 Fisher 矩阵所提供的额外信息，而它与 $`\nabla^{2}\mathcal{L}(W^{*})`$ 在本质上是不同的（Hassibi et al., 1993；Nagel et al., 2020；Kim et al., 2023；Kim et al., 2025；Kunstner et al., 2020）。这些方法假设模型已训练至收敛，而对 LLM 来说这几乎从不成立（Hoffmann et al., 2022），并且它们用块对角近似来保持可处理性。虽然这些方法可以优于 LDLQ，但它们通常不带误差界，这使得很难分析其特性。此外，它们的 Hessian 草图大多是临时拼凑的，因此并不清楚所得近似是好是坏。例如，提高 GuidedQuant 的 Hessian 近似精度并不能稳定地降低误差。相比之下，如 3.1 节所示，YAQA 的 KL 由其 Hessian 与 $`\nabla^{2}\mathcal{L}(W^{*})`$ 之间的余弦相似度所界定，而 YAQA 在构造上就是在优化该相似度。

#### 2.1.3 基于梯度下降的方法

在上述所有方法中，量化表示都是在不经"学习"的情况下得到的，一旦得到便不再更新。相比之下，某些算法本质上是在小得多的计算预算下执行受约束的 QAT。在 PV-Tuning 中，可学习的码本与码字分配被联合优化，以最小化端到端 KL（Malinovskii et al., 2024）。在 DiscQuant 中，模型权重在一个受约束的子空间内用梯度下降更新（Chee et al., 2025）。在 CBQ 中，量化权重在 AdaRound 风格的设置下，通过 LoRA 适配器和正则项来学习（Ding et al., 2025）。总的来说，这些方法局限于次优的标量或非结构化向量量化器。最后，尽管其中一些方法保证执行局部下降，但 QAT 一般并不是一种下降方法。

### 2.2 Hessian 近似

量化工作大多使用 $`H_{1}`$ 或块对角的 Hessian 近似，而此前的优化类工作在学习算法的语境下提出了种类繁多的 Kronecker 分解 Hessian 草图（ $`H\approx H_{O}\otimes H_{I}`$ ）。大多数草图基于 Fisher 信息矩阵 $`\mathbb{E}[\mathrm{vec}(\nabla_{W^{*}}\ell)\mathrm{vec}(\nabla_{W^{*}}\ell)^{T}]`$ 。在真实 Fisher（它等于 $`\nabla^{2}\mathcal{L}(W^{*})`$ （Gourieroux and Monfort, 1995））中， $`\ell`$ 是用模型输出 logits 上的蒙特卡洛样本算出的。在经验 Fisher 中， $`\ell`$ 是下一 token 交叉熵。在 KFAC 中，作者证明对 MLP 的线性层有 $`H=\mathbb{E}[x^{T}x\otimes(\nabla_{y}\ell)^{T}(\nabla_{y}\ell)]`$ ，由此得到近似 $`H_{I}=\mathbb{E}[x^{T}x]`$ 和 $`H_{O}=\mathbb{E}[(\nabla_{y}\ell)^{T}(\nabla_{y}\ell)]`$ （Martens and Grosse, 2015）。在 Shampoo 中，作者提出用 $`H_{I}=\mathbb{E}[(\nabla_{W^{*}}\ell)^{T}(\nabla_{W^{*}}\ell)],H_{O}=\mathbb{E}[(\nabla_{W^{*}}\ell)(\nabla_{W^{*}}\ell)^{T}]`$ 来近似经验 Fisher（Gupta et al., 2018）。最后，这些近似还有"特征值校正"（eigencorrected）版本（George et al., 2018；Vyas et al., 2025），不在此讨论范围内。

## 3 Yet Another Quantization Algorithm

本节描述 YAQA，一种逐层的自适应取整方法，它通过取整各层来最小化完整模型的 KL 散度。YAQA 由两部分组成：1) 一个有理论依据的取整算法，把 LDLQ 推广为考虑整个模型的误差；2) 一系列近似最优的 Hessian 草图，可供该取整算法使用，并且能在大型现代 LLM 上以可承受的代价算出。由于 YAQA 只是在量化空间内选取表示，它可以搭配任意量化器使用。这意味着 YAQA 不影响量化模型的推理效率，推理效率由量化器决定。

### 3.1 端到端逐层自适应取整

在最先进的局部逐层自适应取整算法 LDLQ 中，每个线性层权重矩阵 $`W^{*}\in\mathbb{R}^{m\times n}`$ 被独立取整，通过下面的不动点迭代得到 $`W`$ ：

```math
W=\mathcal{Q}\left(W^{*}+(W^{*}-W)(L_{1}-I)\right)\qquad(3)
```

其中 $`L_{1}`$ 是 $`H_{1}`$ 的 LDL 分解中的三角分量，它规定了沿 $`W^{*}`$ 输入通道方向的线性反馈。这里 $`\mathcal{Q}`$ 是一个标量量化器；向量量化的情形见附录。LDLQ 的作用是最小化损失 $`\mathrm{tr}((W^{*}-W)H_{1}(W^{*}-W)^{T})`$ ，它是式 (2) 中端到端误差 $`\mathcal{L}(W)`$ 的代理。

我们希望把它推广到其他 Hessian 草图，使其为 $`\mathcal{L}(W)`$ 提供更好的二次代理损失。考虑一个 Hessian 草图 $`\tilde{H}\in\mathbb{R}^{mn\times mn}`$ ，其 LDL 分解为 $`\tilde{H}=LDL^{T}`$ ，以及不动点迭代

```math
W=\mathrm{vec}^{-1}\left(\mathcal{Q}\left(\mathrm{vec}(W^{*})+\mathrm{vec}(W^{*}-W)(L-I)\right)\right)\qquad(4)
```

其中 $`\mathrm{vec}^{-1}`$ 把向量恢复为原始形状。按此写法，这一更新需要 $`\mathcal{O}(m^{2}n^{2})`$ 次运算，显然不可行：我们关心的是， $`\tilde{H}`$ 具有怎样的结构时自适应取整才是高效的。

#### 3.1.1 自适应取整何时是快的？

要使式 (4) 快速，需要两个性质成立。第一， $`L`$ 必须允许在 $`o(m^{2}n^{2})`$ 时间内完成快速矩阵-向量乘法。第二，不动点迭代应在较少的步数内终止。满足前者的结构化矩阵已有充分研究（De Sa et al., 2017），因此我们关注后者。我们需要的关键性质是一个称为"结构幂零度"（structural nilpotence degree，SND）的度量：

**定义 3.1**（SND）。设 $`L`$ 为单位三角矩阵。 $`\mathsf{snd}(L)`$ 是二元幂零矩阵 $`N`$ 的幂零度，其中 $`N`$ 与 $`L-I`$ 具有相同的支撑（非零掩码）。

SND 界定了式 (4) 收敛所需的步数，这是因为 $`N=L-I`$ 是式 (4) 更新的依赖图的邻接矩阵。

**引理 3.2。** 式 (3) 在 $`\leq\mathsf{snd}(L)`$ 步之后收敛。

容易看出，对一般的稠密下三角矩阵 $`L\in\mathbb{R}^{mn\times mn}`$ ， $`\mathsf{snd}(L)=mn`$ ，这与我们此前对在 $`\tilde{H}`$ 和 $`\mathrm{vec}(W^{*})`$ 上运行 LDLQ 的分析一致。引理 3.2 把"寻找使 LDLQ 可行的 $`\tilde{H}`$"归结为"寻找一个矩阵-向量乘法快且 SND 低的 $`\tilde{H}`$"。下面的引理帮助我们做到这一点。

**引理 3.3。** 设 $`L_{1},L_{2}`$ 为单位三角矩阵。则 $`\mathsf{snd}(L_{1}\otimes L_{2})`$ $`=`$ $`\mathsf{snd}(L_{1})+\mathsf{snd}(L_{2})`$ 。

这一结果促使我们在 YAQA 中使用 Kronecker 分解近似 $`\tilde{H}=H_{O}\otimes H_{I}`$ ，其中 $`H_{O}\in\mathbb{R}^{m\times m}`$ ， $`H_{I}\in\mathbb{R}^{n\times n}`$ 。由于该 $`\tilde{H}`$ 的 LDL 分解为 $`H_{O}\otimes H_{I}=(L_{O}\otimes L_{I})(D_{O}\otimes D_{I})(L_{O}\otimes L_{I})^{T}`$ ，其中 $`L_{O}D_{O}L_{O}^{T}`$ 是 $`H_{O}`$ 的 LDL 分解， $`H_{I}`$ 同理，于是对 $`L=L_{O}\otimes L_{I}`$ ，有 $`\mathsf{snd}(L)=\mathsf{snd}(L_{O})+\mathsf{snd}(L_{I})\leq m+n-1`$ 。我们还可以看到它支持快速乘法：在该 $`\tilde{H}`$ 上运行式 (4)（下文称为"YAQA"）等价于

```math
W=\mathrm{vec}^{-1}\left(\mathcal{Q}(\mathrm{vec}(W^{*})+\mathrm{vec}(\Delta)(L_{O}\otimes L_{I}-I))\right)\qquad(5)
```

```math
\phantom{W}=\mathcal{Q}(W^{*}+{L_{O}^{\prime}}^{T}\Delta L_{I}^{\prime}+{L_{O}^{\prime}}^{T}\Delta+\Delta L_{I}^{\prime})\qquad(6)
```

其中 $`L_{O}^{\prime}=L_{O}-I`$ ， $`L_{I}^{\prime}=L_{I}-I`$ ， $`\Delta=W^{*}-W`$ 。这意味着"YAQA"可以在 $`m+n`$ 个迭代步内运行，每一步都是小而高度可并行的矩阵乘法。

与 LDLQ 相比，式 (5) 多出两个"输出侧"反馈分量： $`L_{O}^{T}\Delta`$ 和 $`L_{O}^{T}\Delta L_{I}`$ 。这在概念上很漂亮，因为反馈在输入与输出通道之间是对称的。经验上，尽管量化时间在实践中可以忽略不计，YAQA 的耗时也大约是 LDLQ（SND $`=n`$ ）的两倍，这与二者 SND 的预测相符。相比之下，GuidedQuant 也可以在我们的 SND 框架中表示为在块对角近似上运行 LDLQ（见附录），无论分块数是多少，它都没有输出侧反馈。事实上，GuidedQuant 的性能在仅 4 个块之后就趋于平台。

#### 3.1.2 端到端界与 Hessian 条件

与 LDLQ 类似，我们可以界定 YAQA 的代理误差 $`\mathrm{vec}(\Delta)\tilde{H}\mathrm{vec}(\Delta)^{T}=\mathrm{tr}(\Delta^{T}H_{O}\Delta H_{I})`$ （见附录）。然而，我们还可以用代理误差以及 $`H_{O}\otimes H_{I}`$ 与 $`H`$ 之间的余弦相似度，来界定"真实二阶误差" $`\mathrm{vec}(\Delta)H\mathrm{vec}(\Delta)^{T}`$ （其中"真实 Hessian"为 $`H=\nabla^{2}\mathcal{L}(W^{*})`$ ），这给出了**任何量化算法的首个端到端误差界**。

**定理 3.4。** 设 $`H\in\mathbb{R}^{mn\times mn}=\nabla^{2}\mathcal{L}(W^{*})`$ 为线性层 $`W`$ 关于到原模型输出的 KL 的 Hessian， $`H_{O}\in\mathbb{R}^{m\times m}`$ 和 $`H_{L}\in\mathbb{R}^{n\times n}`$ 为两个正定矩阵， $`\mathcal{Q}`$ 执行最近取整或随机取整，且 $`\mathbb{E}[(\mathcal{Q}(x)-x)^{2}]\leq\sigma^{2}`$ 。此外，设 $`W`$ 是式 (5) 的输出，其中 $`L_{O}^{\prime},L_{I}^{\prime}`$ 分别来自 $`H_{O},H_{I}`$ 的 LDL 分解。则

```math
\mathrm{vec}(\Delta)H\mathrm{vec}(\Delta)^{T}\leq\|H\|_{F}\left(\|\Delta\|_{F}^{2}\sqrt{2-2c}+\frac{\mu_{I}^{2}\mu_{O}^{2}}{mn\|H_{I}\|_{F}\|H_{O}\|_{F}}\mathrm{tr}(H_{I}^{1/2})^{2}\mathrm{tr}(H_{O}^{1/2})^{2}\sigma^{2}\right)
```

其中 $`c=\frac{\langle H,H_{O}\otimes H_{I}\rangle}{\|H\|_{F}\|H_{O}\|_{F}\|H_{I}\|_{F}}`$ 是 $`H`$ 与 $`H_{O}\otimes H_{I}`$ 之间的余弦相似度。

定理 3.4 说明了两件事。第一， $`H_{O}\otimes H_{I}`$ 在方向上越接近 $`H`$ ，YAQA 对式 (2) 的最小化效果就越好。直观上这是合理的： $`H`$ 刻画了重要的取整方向，一个与 $`H`$ 方向相近的近似应当给出更好的量化模型。第二， $`H_{O}`$ 和 $`H_{I}`$ 都应具有较低的非相干性，并且（如后文将展示的）近似低秩。前者直接来自 $`\mu_{O}`$ 和 $`\mu_{I}`$ ，后者来自如下事实：常规 LDLQ 等价于取 $`H_{O}=I`$ 、 $`H_{I}=H_{1}`$ 的 YAQA。

利用这一等价关系，YAQA 与 LDLQ 界中"迹部分"的比值为

```math
\frac{\mu_{O}^{2}\mu_{I}^{2}\mathrm{tr}(H_{I}^{1/2})^{2}\|H_{1}\|\mathrm{tr}(H_{O}^{1/2})^{2}}{m\sqrt{m}\mu_{1}^{2}\mathrm{tr}(H_{1}^{1/2})^{2}\|H_{I}\|\|H_{O}\|}\qquad(7)
```

由 Cauchy-Schwarz 不等式， $`\mathrm{tr}(H_{O}^{1/2})^{2}\leq k_{O}\mathrm{tr}(H_{O})`$ ，所以如果 $`H_{O}`$ 的秩 $`k_{O}\leq\frac{m\mu_{1}^{2}\mathrm{tr}(H_{1}^{1/2})^{2}\|H_{I}\|}{\mu_{O}^{2}\mu_{I}^{2}\mathrm{tr}(H_{I}^{1/2})^{2}\|H_{1}\|}`$ ，则式 (7) $`\leq 1`$ 。当 $`H_{O}`$ 低秩时（经验上确实如此），YAQA 取得比 LDLQ 更低的误差界。

这些性质为 YAQA 构造一个好的 Kronecker 分解 Hessian 草图给出了清晰的目标：我们希望最大化 $`c`$ ，并最小化 $`H_{O},H_{I}`$ 的非相干性与秩。虽然我们无法轻易控制任一因子的秩，但可以通过幂迭代来最大化 $`c`$ 。具体地，Kronecker 积是一个重排后的秩 1 乘积（Loan, 2000），因此我们可以通过对 $`H`$ 做幂迭代来求得 $`H_{O}`$ 和 $`H_{I}`$ 。下一节我们描述如何在现代 LLM 上以可承受的代价做到这一点。

### 3.2 可扩展的近似最优 Kronecker 分解 Hessian 草图

![图 1：来自草图 A 和 B 的真实 $`H_{O}`$ 近似低秩，且谱相似。](images/fig1.png)

*图 1：来自 A 和 B 的真实世界 $`H_{O}`$ 近似低秩，并具有相似的谱。*

我们希望求 $`H_{I},H_{O}=\arg\min_{H_{I},H_{O}}\|H-H_{O}\otimes H_{I}\|_{F}^{2}`$ 。这可以用幂迭代完成：

```math
(H_{I})_{i}\leftarrow H(H_{O})_{i-1}/\|(H_{O})_{i-1}\|_{F}^{2}\qquad(8)
```

```math
(H_{O})_{i}\leftarrow(H_{I})_{i-1}H/\|(H_{I})_{i-1}\|_{F}^{2}\qquad(9)
```

该迭代保证收敛到最优的 $`H_{O},H_{I}`$ 。然而，在 $`H`$ 上做幂迭代在实践中很困难。回忆 $`H`$ 等于真实 Fisher 信息矩阵，即 $`\mathbb{E}[\mathrm{vec}(\nabla_{W^{*}}\ell)\mathrm{vec}(\nabla_{W^{*}}\ell)^{T}]`$ ，其中期望取自独立样本， $`\ell`$ 是用输出 logits 上的蒙特卡洛样本算出的交叉熵。在 LLM 中，由于序列混合（例如注意力），序列内的 token 并不相互独立。因此， $`H`$ 必须在整条序列上而非单个 token 上计算，这会增大估计的方差。

为了解决这一问题，我们提出两种 Hessian 草图，二者都与 $`H`$ 有很高的余弦相似度，同时又易于计算。草图 A 假设在一个线性层内 token 相互独立，这把方差降到 $`O(1/\#\text{tokens})`$ ，代价是估计略有偏差。草图 B 从单位矩阵初始化出发，对 $`\nabla^{2}\mathcal{L}(W^{*})`$ 做一轮幂迭代，只需在数据集上过一遍即可算出。这让我们能用足够多的序列得到低方差，同时成本不会爆炸。我们证明，在数据充足时，草图 B 无论在理论上还是经验上都优于草图 A。不过二者都显著优于此前最先进的取整算法。

#### 3.2.1 Hessian 草图 A

草图 A 在一个假设序列内 token 相互独立的 Hessian 估计上做幂迭代。在这一设定下， $`(\nabla^{2}\mathcal{L}(W^{*}))_{A}=\mathbb{E}_{x\sim D}\left[x^{T}x\otimes(\nabla_{y}\ell)^{T}(\nabla_{y}\ell)\right]`$ ，其中 $`\ell`$ 仍用与之前相同的蒙特卡洛样本算出，但每个 $`x,y`$ 对对应的是单个 **token**。该草图显然有偏，但通过把样本量增大到 token 数而降低了方差。此外， $`(\nabla^{2}\mathcal{L}(W^{*}))_{A}`$ 仍然含有来自 $`(\nabla_{y}\ell)`$ 的序列信息，所以经验上它依然接近 $`\nabla^{2}\mathcal{L}(W^{*})`$ 。要在 $`(\nabla^{2}\mathcal{L}(W^{*}))_{A}`$ 上做幂迭代，我们计算

```math
(H_{I})_{i}\leftarrow\frac{\mathbb{E}_{x\sim D}\left[x^{T}x\left\langle(H_{O})_{i-1},(\nabla_{y}\ell)^{T}(\nabla_{y}\ell)\right\rangle\right]}{\|(H_{O})_{i-1}\|_{F}^{2}}\qquad(10)
```

```math
(H_{O})_{i}\leftarrow\frac{\mathbb{E}_{x\sim D}\left[(\nabla_{y}\ell)^{T}(\nabla_{y}\ell)\left\langle(H_{I})_{i-1},x^{T}x\right\rangle\right]}{\|(H_{I})_{i-1}\|_{F}^{2}}\qquad(11)
```

式 (10) 和 (11) 只需要输入 $`x`$ 和误差信号 $`\frac{d\ell}{dy}`$ ，因此我们可以用修改后的反向传播来做完全分布式的幂迭代。为加速收敛，我们用 LDLQ 的 Hessian 初始化 $`H_{O},H_{I}`$ ： $`(H_{I})_{0}\leftarrow H_{1},(H_{O})_{0}\leftarrow I`$ 。经验上，草图 A 在 $`\leq 3`$ 次完整迭代内收敛；对一个 10B 参数模型和 20M token 的数据集，约需 20 GPU 小时，不过使用显著更少的序列也是可能的，且不影响质量。

#### 3.2.2 Hessian 草图 B

草图 B 直接计算从 $`H_{I},H_{O}\leftarrow I`$ 出发、对 $`\nabla^{2}\mathcal{L}(W^{*})`$ 做一轮幂迭代的结果。在 $`\nabla^{2}\mathcal{L}(W^{*})`$ 上做幂迭代计算如下更新

```math
(H_{I})_{i}\leftarrow\frac{\mathbb{E}_{s\sim D}\left[(\nabla_{W^{*}}\ell)^{T}(H_{O})_{i-1}(\nabla_{W^{*}}\ell)\right]}{\|(H_{O})_{i-1}\|_{F}^{2}}\qquad(12)
```

```math
(H_{O})_{i}\leftarrow\frac{\mathbb{E}_{s\sim D}\left[(\nabla_{W^{*}}\ell)(H_{I})_{i-1}(\nabla_{W^{*}}\ell)^{T}\right]}{\|(H_{I})_{i-1}\|_{F}^{2}}\qquad(13)
```

如果 $`(H_{I})_{0}`$ 和 $`(H_{O})_{0}`$ 都是 $`I`$ ，则 $`(H_{I})_{1}=\mathbb{E}_{s\sim D}\left[(\nabla_{W^{*}}\ell)^{T}(\nabla_{W^{*}}\ell)\right]/m`$ ， $`(H_{O})_{1}=\mathbb{E}_{s\sim D}\left[(\nabla_{W^{*}}\ell)(\nabla_{W^{*}}\ell)^{T}\right]/n`$ ，其中期望和 $`\nabla_{W^{*}}\ell`$ 都是在序列上计算的。二者可以在同一次反向传播中算出，使我们**只需在数据集上过一遍，就能对 $`H_{O}`$ 和 $`H_{I}`$ 各做一轮幂迭代**。该草图在概念上类似于 Shampoo 中的预条件基（Gupta et al., 2018；Morwani et al., 2025），不同之处在于我们是按序列而非按 batch 计算梯度，并且使用的是真实 Fisher 而非经验 Fisher。对一个 10B 模型和 64K 条 2K token 的序列，草图 B 约需 30 GPU 小时。与草图 A 一样，使用远少得多的序列（少至 2K 条，即 1 GPU 小时）仍然能取得最先进的结果（见附录）。

#### 3.2.3 评估草图 A 和 B

![图 2：跨线性层的 $`\frac{\mathrm{tr}(D_{O}^{\text{IP}})\mathrm{tr}(D_{I}^{\text{IP}})}{\mathrm{tr}(D_{O})\mathrm{tr}(D_{I})}`$ 的经验 CDF，其中 $`D^{\text{IP}}`$ 表示对 $`H`$ 做 RHT 非相干处理之后的 $`D`$ 。比值 $`\lt 1`$ 表示误差界降低。](images/fig2.png)

*图 2：跨线性层的 $`\frac{\mathrm{tr}(D_{O}^{\text{IP}})\mathrm{tr}(D_{I}^{\text{IP}})}{\mathrm{tr}(D_{O})\mathrm{tr}(D_{I})}`$ 的经验 CDF，其中 $`D^{\text{IP}}`$ 表示对 $`H`$ 做 RHT 非相干处理之后的 $`D`$ 。比值 $`\lt 1`$ 表示误差界降低。（图中左上子图为 Llama 3.1 8B Inst.，下方子图为 Llama 3.1 70B Inst.，横轴为比值（Ratio），纵轴为经验 CDF。）*

在 3.1 节中，我们希望找到一个低秩、低非相干性、并与真实 Hessian 有高余弦相似度的 Kronecker 分解草图。这里我们评估草图 A 和 B 在多大程度上达成了这些目标。图 1 表明，经验上真实世界的 $`H_{O}`$ 矩阵具有很强的谱衰减，是近似低秩的。图 2 展示了比值 $`\frac{\mathrm{tr}(D_{O}^{\text{IP}})\mathrm{tr}(D_{I}^{\text{IP}})}{\mathrm{tr}(D_{O})\mathrm{tr}(D_{I})}`$ 跨层的经验 CDF，其中 $`D_{I}^{\text{IP}}`$ 表示用 RHT 对 $`H_{I}`$ 做非相干处理后的 $`D_{I}`$ ， $`D_{O}^{\text{IP}}`$ 与 $`H_{O}`$ 同理。通过应用 IP，我们可以界定 $`H_{O}`$ 和 $`H_{I}`$ 的非相干性，经验上这转化为更低的迹界。

图 3 的 L 和 C 两幅子图给出了 A、B 以及 $`I\otimes H_{1}`$ （LDLQ 的 Hessian）的"归一化"余弦相似度。这里归一化余弦相似度指 $`\frac{\langle H,H_{O}\otimes H_{I}\rangle}{\|H_{O}\|\|H_{I}\|}`$ ，并缩放使得最大的数据点为 1.0。这避免了计算 $`\|H\|`$ ，那是不必要的。A 和 B 的余弦相似度都远高于 $`I\otimes H_{1}`$ ，其中 A 略低于 B。在某些数据受限的情形下，例如 Llama 3.1 8B Instruct 的第 24 层 Down，A 的余弦相似度高于 B。此时 A 的偏差小于 B 的方差。最后，图 3 R 表明 A 和 B 彼此之间有很高的余弦相似度，其中注意力得分之前的层（Q, K）比注意力得分之后的层相似度更高。这与我们对 A 的构造相吻合，因为 A 忽略了序列混合。事实上，在所有这些条件上，YAQA 都可证明优于 LDLQ。

![图 3：(L, C) $`I\otimes H_{1}`$ 、A 以及不同序列数下的 B 相对于 $`H`$ 的归一化余弦相似度。A 和 B 都比 $`I\otimes H_{1}`$ 远为接近 $`H`$ 。(R) A 与 B 之间的平均余弦相似度，按线性层分组。](images/fig3.png)

*图 3：(L, C) $`I\otimes H_{1}`$ 、A 以及不同序列数下的 B 相对于 $`H`$ 的归一化余弦相似度。A 和 B 都比 $`I\otimes H_{1}`$ 远为接近 $`H`$ 。(R) A 与 B 之间的平均余弦相似度，按线性层分组。*

## 4 实验

为测试 YAQA，我们量化了 Llama、Gemma 和 Qwen 模型，并评估了下游表现（困惑度、零样本准确率）以及相对原模型输出的 KL 散度。Llama 和 Gemma 的结果在正文中，Qwen 的结果在附录中。KL 考虑的是整个输出空间上的分布，而困惑度和零样本准确率只考虑单个"真值"token 的概率质量（见附录）。由于我们的目标是产出尽可能接近原模型的模型，并且几乎所有真实世界的 LLM 使用场景都涉及从整个分布中采样，KL 更适合衡量模型之间有多接近。

**基线与设置** YAQA 的重点是 Hessian 估计与权重取整算法，因此我们的主要实验执行的是不带任何额外微调的仅权重 PTQ。不过，我们也包含了带恢复微调的实验，以说明 YAQA 可以与微调组合。对于 YAQA-A，我们使用 8K 上下文长度、20M token 和 3 整轮幂迭代。对于 YAQA-B，我们使用 2K 上下文长度和 64K 条序列。

在接下来的各节中，我们与 LDLQ（Chee et al., 2023）、GuidedQuant（Kim et al., 2025）、DiscQuant（Chee et al., 2025）以及 Google 的 Gemma 3 QAT 配方（Team et al., 2025）做对比，它们分别代表执行局部自适应取整、端到端自适应取整、受约束的基于梯度的取整以及 QAT 的最先进算法。LDLQ 等价于 GPTQ，并且是**几乎所有最先进的仅权重量化工作所使用的取整算法**，包括 GPTQ、QuIP、QuIP#、QTIP，以及 QuaRot、SpinQuant、NestQuant 等权重-激活量化工作（Chee et al., 2023；Tseng et al., 2024a；Tseng et al., 2024b；Ashkboos et al., 2024；Liu et al., 2025；Savkin et al., 2025）。在我们的基线中，只有 LDLQ 不需要计算梯度，并且 QAT 需要的数据显著多于其他方法。尽管如此，YAQA 取得的 KL 低于**所有**所列基线，同时取得最先进的下游表现。

我们不与 AQLM、AWQ 和 SmoothQuant 等工作对比，因为上述基于 LDLQ 的方法已经优于它们（Egiazarian et al., 2024；Lin et al., 2023；Xiao et al., 2024）。同样，我们也不与 LSQ 和 LLM-QAT 等较早的 QAT 方法对比，因为它们并不能稳定地优于现有基于 LDLQ 的基线，并且在概念上不同于工业界实验室现今所使用的"持续预训练"式 QAT（Esser et al., 2020；Liu et al., 2023；Bondarenko et al., 2024；Team et al., 2025）。与 CBQ（Ding et al., 2025）和 PV-Tuning（Malinovskii et al., 2024）的额外实验与对比见附录。

### 4.1 二阶量化算法

**表 1：** 使用非相干处理、QTIP 量化器、不做微调的结果。YAQA 显著优于 LDLQ 和 GuidedQuant 这两种最先进的局部与全局自适应取整方法。YAQA 相对 LDLQ 把 KL 降低 30%。各项零样本结果见附录。

| 算法 | 比特 | $`D_{\text{KL}}\downarrow`$ | PPL↓ W2 | PPL↓ C4 | 0-Shot↑ Avg | $`D_{\text{KL}}\downarrow`$ | PPL↓ W2 | PPL↓ C4 | 0-Shot↑ Avg |
|---|---|---|---|---|---|---|---|---|---|
| | | **3.1 70B Inst.** | | | | **3.2 3B Inst.** | | | |
| BF16 | 16 | 0 | 3.52 | 6.46 | 67.67 | 0 | 9.58 | 10.62 | 63.79 |
| LDLQ | 2 | 0.497 | 6.02 | 7.82 | 65.45 | 0.455 | 15.30 | 14.69 | 55.68 |
| | 3 | 0.138 | 4.26 | 6.74 | 67.58 | 0.085 | 10.69 | 11.44 | 62.46 |
| | 4 | 0.045 | 3.74 | 6.54 | 67.58 | 0.021 | 9.78 | 10.79 | 63.70 |
| GuidedQuant | 2 | 0.383 | 5.59 | 7.51 | 65.44 | 0.342 | 13.56 | 13.96 | 57.72 |
| | 3 | 0.111 | 4.10 | 6.68 | 67.33 | 0.070 | 10.48 | 11.19 | 63.48 |
| | 4 | 0.035 | 3.72 | 6.53 | 67.80 | 0.019 | 9.84 | 10.80 | 64.10 |
| YAQA-A | 2 | 0.378 | 5.56 | 7.51 | 65.92 | 0.333 | 13.75 | 13.56 | 58.29 |
| | 3 | 0.110 | 4.10 | 6.68 | 67.69 | 0.059 | 10.37 | 11.14 | 62.51 |
| | 4 | 0.036 | 3.73 | 6.52 | 67.50 | 0.015 | 9.78 | 10.76 | 63.28 |
| YAQA-B | 2 | 0.335 | 5.30 | 7.34 | 66.19 | 0.288 | 13.18 | 13.10 | 59.11 |
| | 3 | 0.094 | 4.01 | 6.64 | 67.24 | 0.047 | 10.15 | 11.09 | 62.74 |
| | 4 | 0.030 | 3.69 | 6.51 | 67.73 | 0.014 | 9.80 | 10.75 | 63.31 |
| | | **3.1 8B Inst.** | | | | **3.2 1B Inst.** | | | |
| BF16 | 16 | 0 | 6.50 | 8.02 | 69.82 | 0 | 11.57 | 13.20 | 54.79 |
| LDLQ | 2 | 0.356 | 9.39 | 10.70 | 62.51 | 0.527 | 19.86 | 19.66 | 49.60 |
| | 3 | 0.069 | 7.05 | 8.50 | 69.29 | 0.109 | 12.95 | 14.44 | 52.89 |
| | 4 | 0.019 | 6.63 | 8.15 | 69.41 | 0.032 | 12.05 | 13.63 | 53.47 |
| GuidedQuant | 2 | 0.317 | 9.03 | 10.42 | 63.12 | 0.473 | 18.95 | 19.54 | 48.76 |
| | 3 | 0.062 | 6.98 | 8.44 | 68.53 | 0.095 | 12.82 | 14.33 | 53.48 |
| | 4 | 0.018 | 6.65 | 8.14 | 69.05 | 0.027 | 11.93 | 13.54 | 54.18 |
| YAQA-A | 2 | 0.284 | 8.79 | 10.09 | 64.06 | 0.371 | 17.22 | 17.64 | 50.02 |
| | 3 | 0.050 | 6.89 | 8.38 | 69.09 | 0.072 | 12.56 | 14.02 | 53.86 |
| | 4 | 0.015 | 6.62 | 8.13 | 69.62 | 0.021 | 11.83 | 13.44 | 54.17 |
| YAQA-B | 2 | 0.241 | 8.39 | 9.83 | 64.32 | 0.334 | 16.66 | 17.36 | 50.90 |
| | 3 | 0.044 | 6.85 | 8.34 | 69.31 | 0.065 | 12.51 | 13.97 | 53.41 |
| | 4 | 0.013 | 6.61 | 8.12 | 69.78 | 0.019 | 11.83 | 13.41 | 53.84 |

表 1 把 YAQA 与 LDLQ 和 GuidedQuant 做了对比，二者在自适应取整过程中分别使用局部和全局的二阶信息。YAQA 在所有指标上都稳定地优于 LDLQ 和 GuidedQuant，并且如预期那样 YAQA-B 优于 YAQA-A。在第 2 节中我们指出 LDLQ 可证明地差于 YAQA；实验上确实反映了这一点。GuidedQuant 使用经验 Fisher 的块对角近似，并在每个块上运行 LDLQ。尽管 GuidedQuant 优于 LDLQ 以及 SqueezeLLM 等此前的"端到端"方法，但它的 Hessian 与取整算法都不带易于计算的端到端误差界。相比之下，YAQA 既带有理论保证，经验上也优于 GuidedQuant。

### 4.2 一阶量化方法

**表 2：** 使用非相干处理、INT4 量化器、不做微调时 Llama 3.1 8B Instruct 的结果。YAQA 与量化器无关，可配合 INT4 等标准数据类型使用。

| 算法 | $`D_{KL}\downarrow`$ | Ppl↓ W2 | Ppl↓ C4 | 0-shot Acc↑ Avg | ArcC | ArcE | BoolQ | HSwag | PiQA |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 0 | 6.50 | 8.02 | 69.82 | 51.37 | 78.03 | 82.05 | 57.74 | 79.92 |
| LDLQ | 0.038 | 6.76 | 8.26 | 67.99 | 50.00 | 76.94 | 77.01 | 56.83 | 79.16 |
| DiscQuant | 0.061 | 6.83 | 8.37 | 67.68 | 50.34 | 77.44 | 74.12 | 56.55 | 79.92 |
| YAQA-A | 0.028 | 6.71 | 8.21 | 69.11 | 50.68 | 78.11 | 79.65 | 57.13 | 79.98 |
| YAQA-B | 0.029 | 6.72 | 8.23 | 68.92 | 49.49 | 77.31 | 81.01 | 56.98 | 79.82 |

**表 3：** 不做微调时 Gemma 3 12B Inst. 的 INT4 结果。尽管 QAT 模型是在原模型输出上训练的，它与原模型之间的 KL 仍高于 YAQA。

| 算法 | 量化类型 | 比特 | $`D_{KL}\downarrow`$ | Ppl↓ W2 | Ppl↓ C4 | 0-shot Acc↑ Avg | ArcC | ArcE | BoolQ | HSwag | PiQA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | None | 16 | 0 | 7.85 | 8.61 | 70.22 | 54.01 | 78.79 | 87.25 | 54.27 | 76.77 |
| Google QAT | QAT | 4.5 | 0.089 | 7.56 | 8.52 | 70.83 | 54.52 | 79.76 | 86.82 | 54.77 | 78.29 |
| YAQA-A | PTQ | 4 | 0.058 | 7.96 | 8.69 | 70.12 | 53.90 | 78.83 | 87.09 | 53.68 | 77.09 |
| YAQA-B | PTQ | 4 | 0.056 | 7.94 | 8.67 | 69.90 | 54.10 | 78.66 | 86.91 | 54.13 | 75.68 |

表 2 和表 3 把 YAQA 与下降式方法做了对比。由于这些方法在每一步都需要重新量化或投影，它们实际上局限于次优的标量量化器。相比之下，YAQA 是一种通用的取整算法，可以配合任意量化器使用。尽管如此，即使 YAQA 也使用标量量化器，它仍优于这些方法。表 2 把 YAQA 与 DiscQuant 做了对比，后者在局部子空间内对 KL 做梯度下降。YAQA 和 LDLQ 都优于 DiscQuant，说明与 YAQA 不同，基于下降的方法并不总是优于局部自适应取整。表 3 把 YAQA 与 Google 的 QAT 版 Gemma 3 12B Instruct（Team et al., 2025）做了对比。我们估计 QAT 过程使用的数据比 YAQA 多 100 $`\times`$ 。尽管 QAT 模型在下游任务上居然优于原模型，但即使**不做微调**，YAQA 模型与原模型之间的 KL 散度也更低。YAQA 还保持了更小的下游性能差距，这表明 QAT 实际上产出了一个相当不同的模型，而 YAQA 更好地保持了原模型。

### 4.3 微调

近期的 PTQ 工作包含一个"恢复微调"步骤，它在量化之前调整未量化的参数，以补偿已量化层的影响（Tseng et al., 2024a；Tseng et al., 2024b；Egiazarian et al., 2024；Malinovskii et al., 2024）。这实际上引入了跨层信息，于是产生一个问题：微调与 YAQA 之间有多大重叠？表 4 展示了使用 QuIP# 的恢复微调算法、以及表 1 设置的一项实验。对于两个模型，恢复微调都缩小了 LDLQ 与 YAQA 之间的差距。然而，YAQA 相对 LDLQ 仍把 KL 降低约 10-20%，并在下游任务上保持较大差距，这表明 YAQA 使用了恢复微调时无法获得的全局信息。最后，该表中的 LDLQ 结果对应于最先进的 QTIP 论文中的结果，因此表 4 中 YAQA 的结果在所有 PTQ 方法和量化器中创下了新的最先进水平。

**表 4：** 使用 QTIP 量化器、非相干处理和恢复微调的结果。尽管微调缩小了 YAQA 与 LDLQ 之间的差距，YAQA 仍取得最先进的结果。

| 算法 | 比特 | $`D_{\text{KL}}\downarrow`$ | PPL↓ W2 | PPL↓ C4 | 0-Shot↑ Avg | $`D_{\text{KL}}\downarrow`$ | PPL↓ W2 | PPL↓ C4 | 0-Shot↑ Avg |
|---|---|---|---|---|---|---|---|---|---|
| | | **Llama 3.1 70B Instruct** | | | | **Llama 3.1 8B Instruct** | | | |
| BF16 | 16 | 0 | 3.52 | 6.46 | 67.67 | 0 | 6.50 | 8.02 | 69.82 |
| LDLQ | 2 | 0.302 | 5.01 | 7.16 | 66.11 | 0.185 | 7.82 | 9.20 | 65.44 |
| | 3 | 0.101 | 3.96 | 6.64 | 67.46 | 0.048 | 6.80 | 8.31 | 68.42 |
| | 4 | 0.036 | 3.71 | 6.54 | 67.64 | 0.016 | 6.61 | 8.13 | 69.47 |
| YAQA-A | 2 | 0.279 | 4.92 | 7.10 | 66.26 | 0.163 | 7.63 | 9.06 | 67.54 |
| | 3 | 0.098 | 3.88 | 6.63 | 66.94 | 0.042 | 6.78 | 8.28 | 69.23 |
| | 4 | 0.032 | 3.68 | 6.52 | 67.59 | 0.014 | 6.58 | 8.10 | 69.50 |
| YAQA-B | 2 | 0.266 | 4.82 | 7.07 | 66.99 | 0.147 | 7.60 | 8.96 | 66.38 |
| | 3 | 0.091 | 3.87 | 6.61 | 67.42 | 0.038 | 6.74 | 8.27 | 68.88 |
| | 4 | 0.029 | 3.67 | 6.52 | 67.69 | 0.012 | 6.56 | 8.11 | 70.12 |

## 5 结论

本文提出 YAQA，一种新的取整算法，它把最先进的局部逐层量化方法推广为最小化端到端误差。YAQA 给出了一系列理论结果，首次为量化算法提供了端到端误差界。这些结果自然导出一种 Kronecker 分解的 Hessian 结构（供自适应取整算法使用），以及相应的近似最优 Hessian 草图。YAQA 可证明优于 GPTQ/LDLQ，并在经验上相对这些方法把 KL 降低约 $`30\%`$ 。更进一步，YAQA 取得了比 QAT 更低的 KL，并在 PTQ 方法的下游任务上创下新的经验最先进水平，同时不增加任何推理开销。

## 影响声明

本文所呈现的工作旨在推动机器学习领域的发展。我们的工作可能带来许多社会影响，但我们认为没有哪一项需要在此特别强调。

## 致谢


AT 得到 NSF Graduate Research Fellowship 资助。CD 得到 DARPA YFA D24AP00259 与 NSF Career Award 2046760 资助。我们感谢 Together AI 提供计算资源。

## 参考文献

（参考文献列表为引用条目，按惯例不逐条翻译，请见原文 https://arxiv.org/abs/2505.22988 。正文中的引用均保留原文作者-年份形式。）

## 附录 A

### A.1 实验设置与实现细节

所有 Hessian 都是用 RedPajama v1 数据集（Computer, 2023）收集的。对于 A.5 节所述非相干处理中的"基础 Hadamard 矩阵"，我们使用 Neil Sloane 网站上的 Hadamard 矩阵（Sloane）。我们使用 OPTQ 的 "Wikitext2" 和 "C4" 数据集划分来计算 KL 散度与困惑度（Frantar et al., 2023）。所有 KL 散度与困惑度评估都使用 8192 的序列长度。所有零样本结果都是在套用聊天模板的情况下评估的。对于微调实验，我们使用与 QTIP 相同的设置，只是由于默认 Adam $`\epsilon=10^{-8}`$ 带来的数值不稳定，我们对激活误差做了归一化。对于所有 Llama 3.1 70B Instruct 实验，我们不量化 0_v 层。Gemma QAT 对比使用 Huggingface 上的 google/gemma-3-12b-it-qat-q4_0-gguf 模型，并使用 4.52.0.dev0 nightly 版本的 Transformers 做了反量化。我们的代码见 https://github.com/Cornell-RelaxML/yaqa-quantization 。

### A.2 Hessian 草图的内存与计算需求

YAQA 需要为 $`H_{I}`$ 存储 $`O(n^{2})`$ 内存，为 $`H_{O}`$ 存储 $`O(m^{2})`$ 内存。实践中，由于 $`H_{I}`$ 和 $`H_{O}`$ 是对称的，我们只需存储它们的下三角部分。LDLQ 和其他逐层激活方法只需存储 $`H_{I}`$ ，所以 YAQA 的 Hessian 存储量大约是它们的两倍。我们发现，用 FP32 计算并存储 Hessian，再加上对角线上的小正则项（ $`\approx 10^{-4}\mathrm{tr}(H)/n`$ ），足以保持数值稳定性和正定性，但计算时使用 TF32 则不行。用草图 B 计算 Hessian 的计算成本，在一次前向和反向传播的成本之上，为 $`O(btmn+bn^{2}m+bm^{2}n)`$ ，其中 $`b`$ 是序列数， $`t`$ 是每条序列的平均 token 数。用草图 A 计算 Hessian 的计算成本，同样在一次前向和反向传播之上，为 $`O(pbt(n^{2}+m^{2}))`$ ，其中 $`p`$ 是幂迭代的步数。由于草图 B 必须使用比草图 A 更大的 $`b`$ 才能得到可接受的方差，草图 B 在经验上比草图 A 更慢。

### A.3 把 GuidedQuant 看作 LDLQ

在 GuidedQuant 中， $`W^{*}`$ 的输出通道被分成 $`g`$ 组，每组共享一个用于 LDLQ 的输入 Hessian。这对应于一个块对角的 Hessian 近似，其中有 $`g\leq m`$ 个互不相同的 $`n\times n`$ 块。由于矩阵 LDL 分解中的 L 部分是分块下单位三角矩阵，可以看出该近似的 SND 就是任一块的 SND 中最大的那个。这个值是 $`n`$ ，与 GuidedQuant 的最优实现（在各组之间并行运行 LDLQ）相吻合。然而请注意，尽管串行步数是 $`n`$ ，FLOPs 却增加了 $`g`$ 倍，这意味着当 $`g>1`$ 时 GuidedQuant 仍然比普通 LDLQ 更昂贵。

### A.4 KL 散度与困惑度

虽然完整模型的 KL 散度与困惑度在概念上相关，但它们度量的是两种本质上不同的量。KL 度量两个分布之间的差异，定义在分布的整个支撑集上： $`D_{\text{KL}}(p\|q)=\sum_{x\in\mathcal{X}}p(x)\log\frac{p(x)}{q(x)}`$ 。困惑度度量单个概率分布 $`p`$ 中"真值"目标 $`\tau`$ 上的质量： $`1/p(\tau)`$ 。因此，两个模型可以具有非常相近的困惑度，但彼此完全不同。例如，Llama 1 7B 的 Wikitext 2 困惑度为 5.68，Llama 2 7B 为 5.47，但它们是分别从头预训练的。事实上，它们的 KL 散度为 0.197，远高于困惑度之差所暗示的值（ $`\log\left(\frac{5.68}{5.47}\right)=0.038`$ ）。

### A.5 用随机 Hadamard 变换做非相干处理

虽然我们在正文中描述的是对 Hessian 的非相干处理，但非相干处理同时也会修改权重。包含权重非相干性在内的非相干性完整定义如下：

**定义 A.1**（Chee et al. (2023)）。如果 Hessian $`H\in\mathbb{R}^{n\times n}`$ 的特征分解 $`H=Q\Lambda Q^{T}`$ 满足 $`\max_{i,j}\;|Q_{ij}|=\max_{i,j}\;|e_{i}^{T}Qe_{j}|\leq\mu/\sqrt{n}`$ ，则称 $`H`$ 是 $`\mu`$-非相干的。如果权重矩阵 $`W\in\mathbb{R}^{m\times n}`$ 满足 $`\max_{i,j}\;\textstyle|W_{ij}|=\max_{i,j}\;|e_{i}^{T}We_{j}|\leq\mu\|W\|_{F}/\sqrt{mn}`$ ，则称 $`W`$ 是 $`\mu`$-非相干的。

用 RHT 做非相干处理，是对 $`W`$ 和 $`H`$ 施加随机 Hadamard 变换。设 $`\mathsf{H}`$ 为 Hadamard 矩阵，定义如下：

```math
\mathsf{H}_{1}=\begin{bmatrix}1\end{bmatrix}\qquad\qquad\mathsf{H}_{n}=\frac{1}{\sqrt{2}}\begin{bmatrix}\mathsf{H}_{n-1}&\mathsf{H}_{n-1}\\ \mathsf{H}_{n-1}&-\mathsf{H}_{n-1}\end{bmatrix}\qquad(14)
```

于是，RHT 执行 $`x\leftarrow\mathsf{H}_{\log_{2}n}Sx`$ ，其中 $`S`$ 是随机符号向量 $`\in\lbrace\pm 1\rbrace^{n}`$ ， $`x\in\mathbb{R}^{n}`$ ， $`n`$ 是 2 的幂。对于非 2 的幂的 $`n`$ ，我们遵循 QuIP#，使用一个固定的"小"Hadamard 矩阵作为基底来代替 $`\mathsf{H}_{1}`$ 。关于 RHT 行为的界的完整证明可在 QuIP# 中找到。

### A.6 YAQA 取整算法

YAQA 取整算法可以写成不动点迭代（算法 1）。它也可以用迭代方式实现（Python 代码），对于较慢的量化器，这比上面的不动点迭代实现更快。

**算法 1** YAQA 取整算法（不动点迭代）

输入：权重矩阵 $`W\in\mathbb{R}^{m\times n}`$ ，正定 $`H_{O}\in\mathbb{R}^{m\times m}`$ ，正定 $`H_{I}\in\mathbb{R}^{n\times n}`$ ，量化器 $`\mathcal{Q}`$ ，量化器块大小 $`g_{x}\in\mathbb{Z}^{+}\mid m,\;g_{y}\in\mathbb{Z}^{+}\mid n`$ 。

1. $`L_{O},D_{O}\leftarrow\text{BlockLDL}(H_{O},g_{x})`$
2. $`L_{I},D_{I}\leftarrow\text{BlockLDL}(H_{I},g_{y})`$
3. $`\hat{W}\leftarrow\mathcal{Q}(W)`$
4. converged $`\leftarrow`$ FALSE
5. $`\hat{W}^{*}\leftarrow\hat{W}`$
6. while $`\neg`$ converged do
7. $`\quad\Delta W\leftarrow W-\hat{W}`$
8. $`\quad\hat{W}=\mathcal{Q}(W+L_{O}^{T}\Delta WL_{I}+L_{O}^{T}\Delta W+\Delta WL_{I})`$
9. $`\quad`$converged $`\leftarrow(\hat{W}==\hat{W}^{*})`$
10. $`\quad\hat{W}^{*}\leftarrow\hat{W}`$
11. end while
12. 输出：量化后的 $`\hat{W}`$ 。

```python
def YAQA_iterative(W, Lin, Lout, td_x, td_y, cb):
    m, n = W.shape
    hatW = torch.zeros_like(W)
    Qidxs = torch.zeros(m, n, dtype=cb.idx_dtype, device=W.device)
    assert m % td_x == 0 and n % td_y == 0
    starts = [*[(m//td_x-i-1, n//td_y-1) for i in range(m//td_x)], *[(0, n//td_y-i-1) for i in range(n//td_y)]]

    for i in tqdm(range(m//td_x + n//td_y)):
        target = []
        target_idx = []
        start = starts[i]
        jmax = max(start[0], start[1])
        jm, jn = start
        while 0 <= jm < m//td_x and 0 <= jn < n//td_y:
            thing = W[jm*td_x:(jm+1)*td_x, jn*td_y:(jn+1)*td_y] + (Lout[jm*td_x:, jm*td_x:(jm+1)*td_x].T @ (W[jm*td_x:, jn*td_y:] - hatW[jm*td_x:, jn*td_y:]) @ Lin[jn*td_y:, jn*td_y:(jn+1)*td_y] + Lout[jm*td_x:, jm*td_x:(jm+1)*td_x].T @ (W[jm*td_x:, jn*td_y:(jn+1)*td_y] - hatW[jm*td_x:, jn*td_y:(jn+1)*td_y]) + (W[jm*td_x:(jm+1)*td_x, jn*td_y:] - hatW[jm*td_x:(jm+1)*td_x, jn*td_y:]) @ Lin[jn*td_y:, jn*td_y:(jn+1)*td_y])
            target.append(thing)
            target_idx.append((jm, jn))
            jm += 1
            jn -= 1

        target = torch.stack(target, dim=0).reshape(-1, td_x * td_y)
        qtarget, target_idx = cb.quantize(target)
        qtarget = qtarget.reshape(-1, td_x, td_y)
        target_idx = target_idx.reshape(-1, td_x, td_y)

        for j in range(len(target_idx)):
            jm, jn = target_idx[j]
            hatW[jm*td_x:(jm+1)*td_x, jn*td_y:(jn+1)*td_y] = qtarget[j]
            Qidxs[jm*td_x:(jm+1)*td_x, jn*td_y:(jn+1)*td_y] = target_idx[j]

    return hatW, Qidxs
```

### A.7 证明

**引理 3.2 的证明。** 考虑与 $`L-I`$ 具有相同支撑的二元矩阵 $`B`$ 。它构成 LDLQ 依赖图的邻接矩阵，其中 $`B_{i,j}=1`$ 当且仅当权重 $`i`$ 的取整带有来自权重 $`j`$ 的反馈。由于 $`B`$ 的幂零度为 $`k=\mathsf{snd}(L)`$ ，与该依赖图对应的 DAG 的深度等于 $`k`$ 。LDLQ 的每一步对应于在依赖 DAG 中前进一层，因此 LDLQ 在 $`k`$ 步内收敛。 $`\blacksquare`$

**引理 3.3 的证明。** 设 $`N_{1}^{k_{1}}=(L_{1}-I)^{k_{1}}=0`$ ，且对 $`N_{2}`$ 和 $`k_{2}`$ 类似。则当 $`k=k_{1}+k_{2}-1`$ 时，

```math
\left(L_{1}\otimes L_{2}-I\right)^{k}=\left((L_{1}-I)\otimes(L_{2}-I)+(L_{1}-I)\otimes I+I\otimes(L_{2}-I)\right)^{k}\qquad(15)
```

```math
{}=\left(N_{1}\otimes N_{2}+N_{1}\otimes I+I\otimes N_{2}\right)^{k}\qquad(16)
```

```math
{}=\sum_{i,j}{k\choose i,j}\left(N_{1}\otimes N_{2}\right)^{k-i-j}\cdot\left(N_{1}\otimes I\right)^{i}\cdot\left(I\otimes N_{2}\right)^{j}\qquad(17)
```

```math
{}=\sum_{i,j}{k\choose i,j}\left(N_{1}^{k-j}\otimes N_{2}^{k-i}\right)\qquad(18)
```

这里可以对该矩阵幂应用多项式定理，因为这些矩阵（ $`N_{1}\otimes N_{2}`$ 、 $`N_{1}\otimes I`$ 和 $`I\otimes N_{2}`$ ）两两可交换。但由于该求和遍历 $`i+j\leq k`$ ，必有 $`(k-j)+(k-i)=2k-i-j\geq k=k_{1}+k_{2}-1`$ 。这意味着要么 $`k-j\geq k_{1}`$ ，要么 $`k-i\geq k_{2}`$ （否则 $`k-j\leq k_{1}-1`$ 且 $`k-i\leq k_{2}-1`$ ，两式相加会产生矛盾）。于是在每一项中， $`N_{1}^{k-j}`$ 或 $`N_{2}^{k-i}`$ 必有一个为零，从而 $`\left(L_{1}\otimes L_{2}-I\right)^{k}=0`$ 。 $`\blacksquare`$

**定理 A.2。** 设 $`H_{O}\in\mathbb{R}^{m\times m}`$ 和 $`H_{L}\in\mathbb{R}^{n\times n}`$ 为两个正定矩阵，设 $`\mathcal{Q}`$ 在 $`g_{x}\times g_{y}`$ 的块上独立地执行最近取整或随机取整，且 $`\mathbb{E}[(\mathcal{Q}(\mathrm{vec}(x)-\mathrm{vec}(x)))(\mathcal{Q}(\mathrm{vec}(x))-\mathrm{vec}(x))^{T}]\preceq\sigma^{2}I`$ 。此外，设 $`W`$ 是式 (5) 的输出，其中 $`L_{O}`$ 和 $`L_{I}`$ 分别来自 $`H_{O}`$ 和 $`H_{I}`$ 的 $`g_{x}`$ 块与 $`g_{y}`$ 块 LDL 分解。则

```math
\Delta W(H_{O}\otimes H_{I})\Delta W^{T}\leq\mathrm{tr}(D_{I})\mathrm{tr}(D_{O})g_{x}g_{y}\sigma^{2}\leq\frac{g_{x}g_{y}\mu_{I}^{2}\mu_{O}^{2}}{mn}\mathrm{tr}(H_{I}^{1/2})^{2}\mathrm{tr}(H_{O}^{1/2})^{2}\sigma^{2}
```

其中 $`\Delta W=W^{*}-W`$ ， $`\mu_{O},\mu_{I}`$ 是 $`H_{O},H_{I}`$ 的非相干性（定义 A.1）。

*证明。* 令

```math
\eta=W^{*}+L_{O}^{T}\Delta WL_{I}+L_{O}^{T}\Delta W+\Delta WL_{I}-W\qquad(19)
```

```math
{}=(L_{O}+I)^{T}\Delta W(L_{I}+I)\qquad(20)
```

则

```math
\Delta W(H_{O}\otimes H_{I})\Delta W^{T}=\mathrm{tr}(\Delta WH_{I}\Delta W^{T}H_{O})\qquad(21)
```

```math
{}=\mathrm{tr}(\Delta W(L_{I}+I)D_{I}(L_{I}+I)^{T}\Delta W^{T}(L_{O}+I)H_{O}(L_{O}+I)^{T})\qquad(22)
```

```math
{}=\mathrm{tr}(\eta D_{I}\eta^{T}D_{O})=\mathrm{tr}(\eta^{T}\eta(D_{O}\otimes D_{I}))\qquad(23)
```

由于

```math
\eta=W^{*}+L_{O}^{T}\Delta WL_{I}+L_{O}^{T}\Delta W+\Delta WL_{I}-W\qquad(24)
```

```math
{}=W^{*}+L_{O}^{T}\Delta WL_{I}+L_{O}^{T}\Delta W+\Delta WL_{I}-\mathcal{Q}(W^{*}+L_{O}^{T}\Delta WL_{I}+L_{O}^{T}\Delta W+\Delta WL_{I})\qquad(25)
```

```math
{}=\star-Q(\star)\qquad(26)
```

并且 $`\mathcal{Q}`$ 在 $`g_{x}\times g_{y}`$ 大小的块上独立运作，我们有 $`\mathrm{tr}(\eta^{T}\eta(D_{O}\otimes D_{I}))\leq g_{x}g_{y}\sigma^{2}\mathrm{tr}(D_{O}\otimes D_{I})=g_{x}g_{y}\sigma^{2}\mathrm{tr}(D_{O})\mathrm{tr}(D_{I})`$ 。由 Chee et al. (2023)，对任意正定 $`H\in\mathbb{R}^{k\times k}`$ 有

```math
\mathrm{tr}(D)\leq\frac{\mu}{k}\mathrm{tr}(H^{1/2})^{2}\qquad(27)
```

所以

```math
\mathrm{tr}(D_{O})\mathrm{tr}(D_{I})g_{x}g_{y}\sigma^{2}\leq\frac{g_{x}g_{y}\mu_{I}^{2}\mu_{O}^{2}}{mn}\mathrm{tr}(H_{I}^{1/2})^{2}\mathrm{tr}(H_{O}^{1/2})^{2}\sigma^{2}\qquad(28)
```

$`\blacksquare`$

**定理 A.3。** 设 $`H_{O}\in\mathbb{R}^{m\times m}`$ 和 $`H_{L}\in\mathbb{R}^{n\times n}`$ 为两个正定矩阵，设 $`\mathcal{Q}`$ 执行最近取整或随机取整，且 $`\mathbb{E}[(\mathcal{Q}(x)-x)^{2}]\leq\sigma^{2}`$ 。此外，设 $`W`$ 是式 (5) 的输出，其中 $`L_{O}`$ 和 $`L_{I}`$ 分别来自 $`H_{O}`$ 和 $`H_{I}`$ 的 LDL 分解。则

```math
\Delta W(H_{O}\otimes H_{I})\Delta W^{T}\leq\mathrm{tr}(D_{I})\mathrm{tr}(D_{O})\sigma^{2}\leq\frac{\mu_{I}^{2}\mu_{O}^{2}}{mn}\mathrm{tr}(H_{I}^{1/2})^{2}\mathrm{tr}(H_{O}^{1/2})^{2}\sigma^{2}
```

其中 $`\Delta W=W^{*}-W`$ ， $`\mu_{O},\mu_{I}`$ 是 $`H_{O},H_{I}`$ 的非相干性（定义 A.1）。

*证明。* 在定理 A.2 中令 $`g_{x}=g_{y}=1`$ 即得。 $`\blacksquare`$

**引理 A.4。** 设 $`A,B\in\mathbb{R}^{n\times n}`$ 为正定矩阵， $`x\in\mathbb{R}^{n}`$ 为向量。则 $`\left|x^{T}\frac{A}{\|A\|}x-x^{T}\frac{B}{\|B\|}x\right|\leq\|x\|_{F}^{2}\sqrt{2-2c}`$ ，其中 $`\frac{\langle A,B\rangle}{\|A\|\|B\|}=c`$ 。

*证明。*

```math
\left|x^{T}\frac{A}{\|A\|}x-x^{T}\frac{B}{\|B\|}x\right|=\left|x^{T}\left(\frac{A}{\|A\|}-\frac{B}{\|B\|}\right)x\right|\qquad(29)
```

```math
{}\leq\left\|\frac{A}{\|A\|}-\frac{B}{\|B\|}\right\|_{F}\|x\|_{F}^{2}\qquad(30)
```

```math
{}\leq\|x\|_{F}^{2}\sqrt{2-2c}\qquad(31)
```

$`\blacksquare`$

**定理 3.4 的证明。** 由引理 A.4，我们有

```math
\left|\frac{\Delta WH\Delta W^{T}}{\|H\|}-\frac{\Delta W(H_{O}\otimes H_{I})\Delta W^{T}}{\|H_{O}\|\|H_{I}\|}\right|\leq\|\Delta W\|_{F}^{2}\sqrt{2-2c}\qquad(32)
```

于是，

```math
\Delta WH\Delta W^{T}\leq\|H\|\left(\|\Delta W\|_{F}^{2}\sqrt{2-2c}+\frac{\Delta W(H_{O}\otimes H_{I})\Delta W^{T}}{\|H_{O}\|\|H_{I}\|}\right)\qquad(33)
```

```math
\Delta WH\Delta W^{T}\leq\|H\|\left(\|\Delta W\|_{F}^{2}\sqrt{2-2c}+\frac{\mu_{I}^{2}\mu_{O}^{2}}{mn\|H_{I}\|\|H_{O}\|}\mathrm{tr}(H_{I}^{1/2})^{2}\mathrm{tr}(H_{O}^{1/2})^{2}\sigma^{2}\right)\qquad(34)
```

$`\blacksquare`$

### A.8 用于计算草图 A 的修改版 PyTorch 反向传播

```python
class LinearNoBias(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def forward(ctx, input, weight, mode, parent_class):
        ctx.save_for_backward(input, weight)
        ctx.mode = mode
        ctx.parent_class = parent_class

        return input @ weight.T

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, grad_output):
        it, reset, div = ctx.mode
        is_buffer = local_rank == ctx.parent_class.buffer_dev

        input, weight = ctx.saved_tensors
        ws = weight.shape
        grad_input = grad_output @ weight
        del weight

        if ctx.parent_class.collect_hess:
            grad_output = grad_output.reshape(-1, grad_output.shape[-1])
            input = input.reshape(-1, input.shape[-1])
            op_dtype = ctx.parent_class.op_dtype
            with torch.amp.autocast('cuda', enabled=False):
                grad_output = grad_output.float()
                input = input.float()
                bs = input.shape[0]
                if it == 0:
                    del grad_output
                    if reset and is_buffer:
                        ctx.parent_class.hin.mul_(0)

                    in_hess = sym_to_flat(input.T @ input) / ctx.parent_class.scale
                    del input
                    torch.distributed.reduce(in_hess, ctx.parent_class.buffer_dev, op=ReduceOp.AVG)

                    if is_buffer:
                        ctx.parent_class.hin.add_(in_hess.to(ctx.parent_class.hin.device).to(op_dtype))
                        ctx.parent_class.ct += bs / ctx.parent_class.scale
                        if div:
                            ctx.parent_class.hin.div_(ctx.parent_class.ct)
                            ctx.parent_class.ct = 0

                    del in_hess
                    torch.cuda.empty_cache()
                else:
                    if it % 2 == 0:
                        if reset and is_buffer:
                            ctx.parent_class.hin.mul_(0)

                        if not is_buffer:
                            out_hess = torch.zeros(ctx.parent_class.out_features * (ctx.parent_class.out_features + 1)//2, dtype=op_dtype, device=local_rank)
                        else:
                            out_hess = ctx.parent_class.hout.to(local_rank)

                        torch.distributed.broadcast(out_hess, ctx.parent_class.buffer_dev)
                        out_hess = flat_to_sym(out_hess, ws[0]).float()
                        in_hess = input.T @ (input * ((grad_output @ out_hess) * grad_output).sum(dim=-1, keepdims=True)) / out_hess.norm()**2
                        del input, grad_output, out_hess
                        in_hess = sym_to_flat(in_hess) / ctx.parent_class.scale
                        torch.distributed.reduce(in_hess, ctx.parent_class.buffer_dev, op=ReduceOp.AVG)
                        if is_buffer:
                            ctx.parent_class.hin.add_(in_hess.to(ctx.parent_class.hin.device).to(op_dtype))
                            ctx.parent_class.ct += bs / ctx.parent_class.scale
                            if div:
                                ctx.parent_class.hin.div_(ctx.parent_class.ct)
                                ctx.parent_class.ct = 0

                        del in_hess
                    else:
                        if reset and is_buffer:
                            ctx.parent_class.hout.mul_(0)

                        if not is_buffer:
                            in_hess = torch.zeros(ctx.parent_class.in_features * (ctx.parent_class.in_features + 1)//2, dtype=op_dtype, device=local_rank)
                        else:
                            in_hess = ctx.parent_class.hin.to(local_rank)
                        torch.distributed.broadcast(in_hess, ctx.parent_class.buffer_dev)
                        in_hess = flat_to_sym(in_hess, ws[1]).float()
                        out_hess = grad_output.T @ (grad_output * ((input @ in_hess) * input).sum(dim=-1, keepdims=True)) / in_hess.norm()**2
                        del input, grad_output, in_hess
                        out_hess = sym_to_flat(out_hess) / ctx.parent_class.scale
                        torch.distributed.reduce(out_hess, ctx.parent_class.buffer_dev, op=ReduceOp.AVG)
                        if is_buffer:
                            ctx.parent_class.hout.add_(out_hess.to(ctx.parent_class.hout.device).to(op_dtype))
                            ctx.parent_class.ct += bs / ctx.parent_class.scale
                            if div:
                                ctx.parent_class.hout.div_(ctx.parent_class.ct)
                                ctx.parent_class.ct = 0

                        del out_hess

        torch.cuda.empty_cache()
        return grad_input.to(local_rank), None, None, None
```

### A.9 用于计算草图 B 的修改版反向传播

```python
class LinearNoBias(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def forward(ctx, input, weight, mode, parent_class):
        ctx.save_for_backward(input, weight)
        ctx.mode = mode
        ctx.parent_class = parent_class

        return input @ weight.T

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, grad_output):
        it, reset, div = ctx.mode
        is_buffer = local_rank == ctx.parent_class.buffer_dev

        input, weight = ctx.saved_tensors
        ws = weight.shape
        grad_input = grad_output @ weight
        del weight

        if ctx.parent_class.collect_hess:
            op_dtype = ctx.parent_class.op_dtype
            bs = input.shape[0]
            with torch.amp.autocast('cuda', enabled=False):
                if it == 0:
                    if reset and is_buffer:
                        ctx.parent_class.hin.mul_(0)

                    grad_output = grad_output.float()
                    input = input.float()
                    in_hess = sym_to_flat(torch.einsum('btm,btn,bsm,bsk->nk', grad_output, input, grad_output, input))
                    handle_in = torch.distributed.reduce(in_hess, ctx.parent_class.buffer_dev, op=ReduceOp.AVG, async_op=True)
                    out_hess = sym_to_flat(torch.einsum('btm,btn,bsk,bsn->mk', grad_output, input, grad_output, input))
                    handle_out = torch.distributed.reduce(out_hess, ctx.parent_class.buffer_dev, op=ReduceOp.AVG, async_op=True)
                    del grad_output, input
                    handle_in.wait()
                    handle_out.wait()

                    if is_buffer:
                        ctx.parent_class.hin.add_(in_hess.to(ctx.parent_class.hin.device).to(op_dtype))
                        ctx.parent_class.hout.add_(out_hess.to(ctx.parent_class.hout.device).to(op_dtype))
                        ctx.parent_class.ct += bs
                        if div:
                            ctx.parent_class.hin.div_(ctx.parent_class.ct)
                            ctx.parent_class.hout.div_(ctx.parent_class.ct)
                            ctx.parent_class.ct = 0

                    del in_hess, out_hess
                    torch.cuda.empty_cache()

        torch.cuda.empty_cache()
        return grad_input.to(local_rank), None, None, None
```

### A.10 补充结果

表 7 给出了正文"不做微调"表格（表 1）的完整零样本结果。表 8 给出 Qwen 3 8B 上的结果。与 Llama 和 Gemma 一样，YAQA 在 Qwen 上优于 LDLQ。表 5 给出了 YAQA 与 CBQ 的对比结果，CBQ 是一种较早的方法，在解码器块的"滑动窗口"上执行 AdaRound 风格的取整。这使它能够捕捉超出即时激活误差的跨块依赖。CBQ 表现不错，但局限于标量量化器，并且被 YAQA 超越。另一种类似的方法 PV-Tuning 在端到端误差上做解码器块级别的量化。PV-Tuning 依赖学习得到的向量量化器，在较大的模型上效果较差。此外，没有使用"标准"量化器的 PV-Tuning 模型可供比较。不过，使用固定网格（trellis）量化器（即 QTIP）的 LDLQ 已经优于 PV-Tuning，因此以此类推，YAQA 也优于它。最后，表 6 给出了一个不做非相干处理的实验。该表中所有量化模型都使用 INT4 量化器，并带有 16 位的分组 absmax 缩放因子，由 32 个连续元素共享，有效比特数为每权重 4.5 位。我们对所有方法使用 $`g_{x}=1`$ 和 $`g_{y}=32`$ 。即使不做非相干处理，YAQA 也优于 LDLQ。

**表 5：** Llama 2 7B 上不做微调的结果。

| 算法 | INT2 W2 | INT2 C4 | INT3 W2 | INT3 C4 | INT4 W2 | INT4 C4 |
|---|---|---|---|---|---|---|
| CBQ | 8.01 | 11.30 | 5.89 | 7.56 | 5.52 | 7.05 |
| YAQA-B | 7.45 | 9.22 | 5.82 | 7.38 | 5.54 | 7.04 |

**表 6：** 不做非相干处理的结果。所有结果均不做微调，并使用 INT4 量化器，带有 16 位的分组缩放因子，由 32 个连续元素共享（4.5 位）。

| 算法 | $`D_{KL}\downarrow`$ | Ppl↓ W2 | Ppl↓ C4 | 0-shot Acc↑ Avg | ArcC | ArcE | BoolQ | HSwag | PiQA |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 0 | 6.50 | 8.02 | 69.82 | 51.37 | 78.03 | 82.05 | 57.74 | 79.92 |
| LDLQ | 0.033 | 6.75 | 8.21 | 68.35 | 49.74 | 77.36 | 78.35 | 56.83 | 79.49 |
| YAQA-A | 0.025 | 6.67 | 8.17 | 69.36 | 49.74 | 77.65 | 81.62 | 57.16 | 80.63 |
| YAQA-B | 0.021 | 6.65 | 8.15 | 68.95 | 50.68 | 78.20 | 79.72 | 57.06 | 79.11 |

**表 7：** 表 1 的完整零样本准确率结果。越高越好。

| 模型 | 算法 | 量化器 | ArcC | ArcE | BoolQ | HSwag | PiQA |
|---|---|---|---|---|---|---|---|
| 3.1 70B Inst | BF16 | | 56.40 | 75.34 | 62.20 | 61.51 | 82.92 |
| | LDLQ | QTIP 2 | 52.05 | 73.91 | 62.17 | 58.10 | 81.01 |
| |  | QTIP 3 | 56.06 | 75.88 | 62.23 | 61.00 | 82.70 |
| |  | QTIP 4 | 55.72 | 75.63 | 62.29 | 61.18 | 83.08 |
| | YAQA-A | QTIP 2 | 52.82 | 74.07 | 62.17 | 58.27 | 82.26 |
| |  | QTIP 3 | 56.07 | 75.88 | 62.20 | 61.84 | 82.46 |
| |  | QTIP 4 | 56.06 | 75.42 | 62.17 | 61.11 | 82.75 |
| | YAQA-B | QTIP 2 | 54.44 | 73.44 | 62.17 | 59.24 | 81.66 |
| |  | QTIP 3 | 55.72 | 74.33 | 62.17 | 60.91 | 83.08 |
| |  | QTIP 4 | 56.31 | 76.09 | 62.29 | 61.10 | 82.86 |
| 3.1 8B Inst | BF16 | | 51.37 | 78.03 | 82.05 | 57.74 | 79.92 |
| | LDLQ | QTIP 2 | 41.89 | 74.28 | 67.98 | 51.67 | 76.71 |
| |  | QTIP 3 | 50.34 | 77.61 | 82.05 | 56.57 | 79.87 |
| |  | QTIP 4 | 50.68 | 78.07 | 80.98 | 57.32 | 79.98 |
| | YAQA-A | QTIP 2 | 45.39 | 73.91 | 70.34 | 52.59 | 78.07 |
| |  | QTIP 3 | 49.83 | 77.23 | 81.76 | 56.85 | 79.76 |
| |  | QTIP 4 | 50.34 | 78.32 | 82.45 | 57.35 | 79.65 |
| | YAQA-B | QTIP 2 | 44.20 | 75.08 | 70.64 | 52.91 | 78.78 |
| |  | QTIP 3 | 51.02 | 77.86 | 81.04 | 57.24 | 79.38 |
| |  | QTIP 4 | 50.94 | 78.49 | 82.02 | 57.47 | 79.98 |
| 3.2 3B Inst | BF16 | | 44.45 | 71.42 | 76.18 | 51.19 | 75.73 |
| | LDLQ | QTIP 2 | 32.00 | 58.50 | 69.42 | 45.57 | 72.91 |
| |  | QTIP 3 | 41.72 | 70.66 | 74.19 | 50.46 | 75.24 |
| |  | QTIP 4 | 43.52 | 71.80 | 75.93 | 51.03 | 76.22 |
| | YAQA-A | QTIP 2 | 38.65 | 66.46 | 66.76 | 45.98 | 73.61 |
| |  | QTIP 3 | 42.15 | 69.70 | 74.92 | 50.04 | 75.73 |
| |  | QTIP 4 | 42.66 | 70.24 | 76.57 | 50.85 | 76.06 |
| | YAQA-B | QTIP 2 | 38.05 | 68.22 | 68.75 | 47.11 | 73.39 |
| |  | QTIP 3 | 42.75 | 69.95 | 75.66 | 50.38 | 74.97 |
| |  | QTIP 4 | 43.60 | 71.04 | 75.96 | 50.74 | 75.19 |
| 3.2 1B Inst | BF16 | | 32.85 | 57.24 | 66.09 | 44.74 | 73.01 |
| | LDLQ | QTIP 2 | 27.30 | 51.60 | 61.71 | 38.66 | 68.72 |
| |  | QTIP 3 | 29.44 | 54.42 | 65.47 | 43.31 | 71.82 |
| |  | QTIP 4 | 30.46 | 54.76 | 65.84 | 43.70 | 72.58 |
| | YAQA-A | QTIP 2 | 27.59 | 51.55 | 62.84 | 39.28 | 68.86 |
| |  | QTIP 3 | 32.17 | 56.02 | 65.47 | 43.51 | 72.14 |
| |  | QTIP 4 | 32.51 | 56.86 | 64.37 | 44.33 | 72.80 |
| | YAQA-B | QTIP 2 | 27.47 | 54.46 | 62.51 | 39.89 | 70.18 |
| |  | QTIP 3 | 31.31 | 56.44 | 62.60 | 43.20 | 73.50 |
| |  | QTIP 4 | 31.48 | 55.18 | 64.86 | 43.42 | 74.27 |

**表 8：** Qwen 3 8B 上使用 QTIP 量化器、非相干处理、不做微调的结果。与在 Llama 和 Gemma 模型上一样，YAQA 在 Qwen 模型上取得最先进的表现。

| Qwen3 8B | 比特 | W2 PPL (4k ctx) | W2 KL (4k ctx) | MMLU 0 shot | GSM8K 4 shot COT Exact Match |
|---|---|---|---|---|---|
| Unquantized | 16 | 9.00 | 0 | 72.99 | 84.31 |
| LDLQ | 2 | 10.81 | 0.285 | 63.94 | 56.31 |
| YAQA-B | 2 | 10.16 | 0.205 | 66.75 | 66.07 |
| LDLQ | 3 | 9.31 | 0.0681 | 70.40 | 80.81 |
| YAQA-B | 3 | 9.20 | 0.0479 | 71.36 | 82.55 |
| LDLQ | 4 | 9.07 | 0.0216 | 73.04 | 82.38 |
| YAQA-B | 4 | 9.04 | 0.0153 | 72.78 | 83.81 |

### A.11 草图 B 所需的序列数

表 9 度量了用于草图 B 的序列数的影响。虽然我们的主要结果使用了 64K 条序列，但只用 2K 条序列（其成本甚至比 LDLQ 更低）也能得到最先进的 KL 散度和下游表现。

**表 9：** 用 QTIP 量化器、非相干处理、不做微调将 Qwen 3 8B 量化到 2 比特的结果。草图 B 对用于 Hessian 草图的序列数具有鲁棒性。

| Qwen3 8B | 序列数 | GPU 小时 | 比特 | W2 PPL (4k ctx) | W2 KL (4k ctx) | MMLU 0 shot | GSM8K 4 shot COT Exact Match |
|---|---|---|---|---|---|---|---|
| Original | | | 16 | 9.00 | 0 | 72.99 | 84.31 |
| LDLQ | 4K | 1.5 | 2 | 10.81 | 0.285 | 63.94 | 56.31 |
| YAQA-B | 2K | 1 | 2 | 10.33 | 0.227 | 65.74 | 62.14 |
| YAQA-B | 4K | 2 | 2 | 10.32 | 0.221 | 66.04 | 63.82 |
| YAQA-B | 8K | 4 | 2 | 10.34 | 0.212 | 66.65 | 63.34 |
| YAQA-B | 16K | 7 | 2 | 10.15 | 0.210 | 66.29 | 64.86 |
| YAQA-B | 32K | 15 | 2 | 10.20 | 0.206 | 66.59 | 67.02 |
| YAQA-B | 64K | 30 | 2 | 10.16 | 0.205 | 66.75 | 66.07 |
