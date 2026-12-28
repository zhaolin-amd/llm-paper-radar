# SQuant 中文翻译（arXiv:2202.07471v1）

> 本文为 CC-BY 4.0 授权论文的中文全文翻译（含附录），原文 https://arxiv.org/abs/2202.07471 ；公式、表格数字照录原文。

# SQuant：基于对角 Hessian 近似的即时（On-the-Fly）无数据量化

*发表于 ICLR 2022*

郭聪（Cong Guo） $`^{1,2}`$ 、仇宇贤（Yuxian Qiu） $`^{1,2}`$ 、冷静文（Jingwen Leng） $`^{1,2,*}`$ 、高晓田（Xiaotian Gao） $`^3`$ 、张晨（Chen Zhang） $`^4`$ 、刘云新（Yunxin Liu） $`^5`$ 、杨凡（Fan Yang） $`^3`$ 、朱宇浩（Yuhao Zhu） $`^6`$ 、过敏意（Minyi Guo） $`^{1,2,*}`$

1 上海交通大学；2 上海期智研究院；3 微软亚洲研究院；4 阿里巴巴达摩院；5 清华大学智能产业研究院（AIR）；6 罗切斯特大学

（ $`^*`$ 冷静文与过敏意为通讯作者）

## 摘要

深度神经网络（DNN）量化已被证明能有效压缩并加速 DNN 模型。无数据量化（Data-Free Quantization, DFQ）是一种在隐私敏感和保密场景下无需原始数据集的有前景的方法。然而，现有的 DFQ 方案会损失精度、需要合成数据来校准网络，并且耗时且代价高昂。本文提出一种量化时间在亚秒级的即时（on-the-fly）DFQ 框架，称为 SQuant，它可以在仅支持推理的设备上以较低的计算与内存需求完成网络量化。通过对 DNN 任务损失二阶信息的理论分析，我们将基于 Hessian 的优化目标分解并近似为三个对角子项，它们的作用范围分别对应权重张量的三个维度：逐元素（element-wise）、逐卷积核（kernel-wise）和逐输出通道（output channel-wise）。然后，我们逐步组合这些子项，并在离散域中提出一种新的无数据优化目标——最小化受约束的误差绝对值之和（Constrained Absolute Sum of Error，简称 CASE），它出人意料地既不需要任何数据集，甚至不感知网络结构。我们还设计了一种无需反向传播的高效算法，进一步降低该目标求解器的计算复杂度。最终，在不进行微调、不使用合成数据集的情况下，SQuant 将无数据量化过程加速到亚秒级，并且在所评估模型的 4 比特量化下，相比现有无数据训练后量化工作取得了 > 30% 的精度提升。我们已开源 SQuant 框架 $`^1`$ 。

$`^1`$ https://github.com/clevercool/SQuant

## 1 引言

随着 DNN 的广泛应用，越来越多的 DNN 模型被部署在计算受限和内存受限的环境中，例如智能手机、物联网设备和自动驾驶汽车。人们对轻量且节能的 DNN 部署方案的需求与日俱增。量化是最有前景的技术之一，它把权重和激活值转换为更低比特的格式，同时降低计算时间与内存消耗。量化分为两类：训练后量化（Post-training quantization, PTQ）（Banner et al., 2018；Choukroun et al., 2019；Zhao et al., 2019；Nagel et al., 2020）和量化感知训练（Quantization-aware training, QAT）（Gupta et al., 2015；Jacob et al., 2018；Wang et al., 2019；Zhuang et al., 2021）。QAT 需要在训练过程中模拟量化，这会带来耗时的重训练与超参数调节。相比之下，PTQ 直接量化训练好的模型，无需重训练。然而，PTQ 仍需训练数据集来校准量化后的模型（Nagel et al., 2020），而这些数据集由于隐私与安全问题（如医疗和保密场景）往往无法获得。

相比之下，无数据量化（DFQ）近来被视为一种无需原始数据集即可量化模型的有前景的方式（Nagel et al., 2019；Cai et al., 2020；Zhang et al., 2021；Xu et al., 2020；Liu et al., 2021；Qin et al., 2021；Choi et al., 2020）。从部署角度看，DFQ 是最有吸引力的量化方法，因为我们可以把它作为黑盒后处理步骤应用于任何训练好的模型。然而，当前的 DFQ 方法无法同时取得高精度和快速处理。传统的 DFQ（Nagel et al., 2019）采用取整量化，即就近取整策略（rounding-to-nearest），这会造成显著的精度损失，在低比特设置下尤甚。为缩小无数据量化与数据驱动量化之间的精度差距，研究者提出了一系列数据生成式 DFQ 方法。它们用基于梯度的方法为训练好的模型生成伪数据集，有了合成数据，就可以采用数据驱动的校准和微调策略来提升精度。然而，数据生成通常采用耗时的基于梯度的方法，每生成一个输入都需要多次迭代。例如，已有工作经常要花数小时来生成校准数据集并微调网络（Xu et al., 2020；Liu et al., 2021；Zhang et al., 2021）。

为解决这一两难困境，我们提出 SQuant，一个面向卷积神经网络的快速且精确的无数据量化框架，它采用权重的受约束误差绝对值之和（constrained absolute sum of error, CASE）作为取整度量。借助量化引起的网络损失的 Hessian 信息，我们提出一种新的对角 Hessian 近似，将优化目标分解为三个无数据的子项：逐元素、逐卷积核和逐输出通道，每个子项对应权重张量的单个或一组维度。我们在离散空间中逐步组合并优化这三个子项。最终的近似目标不再需要数据生成。我们提出一种具有线性复杂度的渐进式算法来求解该优化目标，将 DFQ 时间进一步加速到亚秒级。例如，SQuant 量化 ResNet18 的单层和整个网络平均分别只需 4 ms 和 84 ms。由于它既不需要反向传播也不需要微调，SQuant 可以在计算和内存资源有限的仅推理设备上即时运行，这为量化的应用开辟了新的机会和场景。

与最先进的 DFQ 方法相比，SQuant 在 4/6/8 比特设置下的所有评估模型上都取得了更高的精度。在 8 比特设置下，SQuant 平均只引入 0.1% 的精度损失；比特数更少时，SQuant 的优势进一步扩大：在 6 比特设置下平均只引入 1.8% 的精度损失；在 4 比特设置下，SQuant 相比无数据 PTQ 方法可取得超过 30% 的精度提升。总之，SQuant 将 DFQ 的精度和处理时间推向了新的前沿。

## 2 预备知识

### 2.1 符号约定

我们用 $`x`$ 、 $`y`$ 和 $`w`$ 分别表示输入、输出和权重变量。常量和标量用斜体字母表示，如 $`c`$ 、 $`M`$ 。列向量和展平后的矩阵用粗体小写字母表示，如 $`\mathbf{w}`$ ，矩阵（或张量）用大写字母表示，如 $`W`$ 。下标和上标可以进一步表示元素索引和网络层，如 $`W^\ell_{i,j}`$ 。 $`\mathbb{E}[\cdot]`$ 表示期望算子，网络损失函数记为 $`\mathcal{L}(\cdot)`$ 。为方便起见，本文把 FC（全连接层）权重的行称为输出通道，把 FC 权重的列称为输入通道，它们分别对应 Conv（卷积层）权重的输出通道和输入通道。我们用 $`M`$ 、 $`N`$ 和 $`K`$ 分别表示输出通道数、输入通道数以及卷积核高 $`\times`$ 卷积核宽。具体地，FC 的形状为 $`(M, N, 1)`$ 。

### 2.2 量化

大多数已有工作采用就近取整方法量化深度神经网络，即把元素 $`w`$ 取整到定点数据类型的最近量化网格值上。量化元素 $`\hat{w}`$ 的量化与反量化过程可描述为 $`\hat{w} = s \cdot \mathrm{clip}(\lfloor \frac{w}{s} \rceil, \mathrm{min}, \mathrm{max})`$ ，其中 $`s`$ 表示量化缩放参数， $`\mathrm{min}`$ 和 $`\mathrm{max}`$ 是裁剪函数 $`\mathrm{clip}(\cdot)`$ 的下阈值和上阈值。算子 $`\lfloor\cdot\rceil`$ 表示就近取整，即最小化量化值与原始值之间的均方误差（MSE）。

### 2.3 神经网络的基于 Hessian 的优化

基于 Hessian 的方法是进一步提升量化（Dong et al., 2019b;a；Nagel et al., 2020；Shen et al., 2020；Qian et al., 2020；Wu et al., 2020；Hubara et al., 2020；Li et al., 2021；Yao et al., 2021）和剪枝（Yu et al., 2021）性能的最有前景的优化手段之一。其中一些工作利用 Hessian 矩阵，通过权重的量化扰动 $`\Delta W`$ 来近似损失的退化：

```math
\mathbb{E}[\mathcal{L}(X, Y, W + \Delta W) - \mathcal{L}(X, Y, W)] \approx \mathbb{E}\left[\Delta W \cdot \mathbf{g}^{W} + \frac{1}{2} \Delta W \cdot \mathbf{H}^{W} \cdot \Delta W^{T}\right], \qquad (1)
```

该式来自二阶泰勒展开，其中 $`\mathbf{g}^{W}`$ 是梯度， $`\mathbf{H}^{W}`$ 是关于原始权重 $`W`$ 的整个网络的 Hessian 矩阵。由于训练良好的模型已经收敛，梯度项接近 0，因此可以放心地忽略。然而，由于巨大的内存开销和计算复杂度，计算 $`\mathbf{H}^{W}`$ 是不可行的。为解决该问题，我们在跨层独立假设（Dong et al., 2017；Nagel et al., 2020）下，将 $`\mathbf{H}^{W}`$ 近似为逐层 Hessian 矩阵 $`\mathbf{H}^{W^\ell}`$ ，即 $`\mathbf{H}^{W^\ell} = \mathbf{x}^\ell \mathbf{x}^{\ell T} \otimes \nabla^2_{\mathbf{y}^\ell}\mathcal{L}`$ ，其中 $`\otimes`$ 表示两个矩阵的 Kronecker 积， $`\nabla^2_{\mathbf{y}^\ell}\mathcal{L}`$ 是任务损失关于 $`\mathbf{y}^\ell`$ 的 Hessian。

对于 Conv 或 FC 的第 $`m`$ 个输出通道， $`\mathbf{H}^{W^\ell}`$ 可以近似简化为逐输出通道的形式（Nagel et al., 2020；Yu et al., 2021；Wu et al., 2020；Qian et al., 2020）：

```math
\mathbf{H}^{W^\ell_m} \approx \nabla^2_{\mathbf{y}^\ell}\mathcal{L}_{m,m} \cdot \mathbf{x}^\ell \mathbf{x}^{\ell T} = l_m \cdot \mathbf{x}^\ell \mathbf{x}^{\ell T}, \qquad (2)
```

其中 $`\nabla^2_{\mathbf{y}^\ell}\mathcal{L}`$ 近似为对角矩阵。于是最终的优化目标为

```math
\widehat{\Delta W}^\ell_{m,:} = \arg\min_{\Delta W^\ell_{m,:}} \Delta W^\ell_{m,:} \, \mathbb{E}[\mathbf{H}^{W^\ell_m}] \, \Delta W^{\ell\,T}_{m,:} \qquad (3)
```

```math
= \arg\min_{\Delta W^\ell_{m,:}} \Delta W^\ell_{m,:} \, \mathbb{E}[\mathbf{x}^\ell \mathbf{x}^{\ell T}] \, \Delta W^{\ell\,T}_{m,:} = \arg\min_{\Delta W^\ell_{m,:}} \mathbb{E}\left[(\Delta W^\ell_{m,:} \mathbf{x}^\ell)^2\right], \qquad (4)
```

这就是由原始权重和量化权重产生的输出激活之间的 MSE。每个子问题只处理单个输出通道 $`\Delta W^\ell_{m,:}`$ 。我们将在第 3.2 节进一步近似式 (4)，以消除优化目标对任何输入数据的依赖。

## 3 方法

### 3.1 概述

虽然通过对每个输出通道最小化 MSE 可以获得良好的量化策略，但这是一个 NP 难的组合优化问题。即使只是逼近一个可接受的局部极小值也需要大量工作，并且涉及输入激活，违背了无数据的承诺。

为避免组合优化问题并消除对数据的需求，我们提出 SQuant 框架。首先，SQuant 在第 3.2 节中用与权重各维度对应的三个对角 Hessian 矩阵来近似式 (4)。由于采用定点数据类型量化，SQuant 将该问题转化为离散域中的无数据优化问题。SQuant 致力于采用翻转（flipping）方法（Nagel et al., 2020）在不使用任何输入激活的情况下优化每一层的权重。为实现我们提出的优化目标——最小化 CASE（Constrained Absolute Sum of Error，受约束的误差绝对值之和），SQuant 在放松约束的条件下逐步组合三个近似子项，这将在第 3.3 节介绍。最后，SQuant 需要找出一个翻转集合 $`f`$ ，以最小化每个卷积核和每个输出通道的 CASE。我们在第 3.4 节中基于式 (8) 设计了一个具有线性计算复杂度的高效算法来找到合适的 $`f`$ 。

### 3.2 对角 Hessian 近似

本工作提出一种新的 Hessian 矩阵近似，以覆盖非对角元素，并按权重张量的三个维度将式 (4) 分解为三个子项，如图 1 所示：用于逐元素优化的 SQuant-E 覆盖 $`\mathbf{H}^{w^\ell_m}`$ 的对角元素（H-E）；用于逐卷积核优化的 SQuant-K 覆盖 $`\mathbf{H}^{w^\ell_m}`$ 的对角块（H-K）；用于逐输出通道优化的 SQuant-C 覆盖整个 $`\mathbf{H}^{w^\ell_m}`$ （H-C）。

![图 1： $`\Delta W_{m,:} \cdot \mathbb{E}[\mathbf{x}\mathbf{x}^T] \cdot \Delta W_{m,:}^T`$ 的结构示意。SQuant-E、SQuant-K 和 SQuant-C 是三个近似子项，分别覆盖 H-E、H-K 和 H-C。](images/fig1.png)

**图 1：** $`\Delta W_{m,:} \cdot \mathbb{E}[\mathbf{x}\mathbf{x}^T] \cdot \Delta W_{m,:}^T`$ 。SQuant-E、SQuant-K 和 SQuant-C 是三个近似子项，分别覆盖 H-E、H-K 和 H-C。

$`\mathbb{E}[\mathbf{x}^\ell \mathbf{x}^{\ell T}]`$ 可以用下式近似：

```math
\mathbb{E}[\mathbf{x}^\ell \mathbf{x}^{\ell T}] \approx \mathbf{E} + \mathbf{K} + \mathbf{C}, \qquad (5)
```

其中 $`\mathbf{C} = c_m \mathbf{J}_{NK}`$ ，

```math
\mathbf{K} = \begin{bmatrix} k_1 \mathbf{J}_K & & \\ & \ddots & \\ & & k_N \mathbf{J}_K \end{bmatrix}, \quad \mathbf{E} = \begin{bmatrix} e_{1,1} & & \\ & \ddots & \\ & & e_{N,K} \end{bmatrix}.
```

在上述公式中， $`\mathbf{J}_{NK}`$ 是维度为 $`N \times K`$ （记为 $`NK`$ ）的全 1 矩阵， $`c_m`$ 是第 $`m`$ 个输出通道的常数。 $`\mathbf{K}`$ 是对角块矩阵，其中 $`\mathbf{J}_K`$ 表示维度为 $`K \times K`$ 的全 1 矩阵。第 $`n`$ 个对角块对应卷积中的第 $`n`$ 个卷积核，并有其自己的常数 $`k_n`$ 。 $`\mathbf{E}`$ 是对角矩阵，对角元素为 $`e_{n,i}`$ ，每个都是对应第 $`n`$ 个卷积核中第 $`i`$ 个元素的常数。

式 (5) 给出了一种近似，它尽可能多地保留了 $`\mathbb{E}[\mathbf{x}^\ell \mathbf{x}^{\ell T}]`$ 三个不同层次的信息，我们在附录 A.1 中对此作出解释。矩阵 $`\mathbf{C}`$ 捕获 Hessian 矩阵的公共分量，而矩阵 $`\mathbf{E}`$ 保留 Hessian 矩阵对角线上的个体分量。此外，我们通过矩阵 $`\mathbf{K}`$ 为卷积层考虑了逐卷积核的近似。每次推理时，一个卷积核的权重 $`W^\ell_{m,n,:}`$ 扫描同一张特征图。因此，对应的 $`\mathbf{x}`$ 在中心区域具有近似相同的期望值，仅在边缘区域因填充（padding）而存在小的扰动。所以， $`k_n \mathbf{J}_K`$ 作为逐卷积核近似，对卷积而言近似误差较低。对任意 $`\mathbb{E}[\mathbf{x}^\ell \mathbf{x}^{\ell T}]`$ ，我们总能找到满足 $`e_{n,i}, k_n, c_m \gt 0`$ 的分解，其分解方法见附录 A.2。将式 (5) 代入式 (4) 得到下式。

```math
\Delta W^\ell_{m,:} \, \mathbb{E}[\mathbf{x}^\ell \mathbf{x}^{\ell T}] \, \Delta W^{\ell\,T}_{m,:} \approx \sum_{n,i} e_{n,i} \Delta W^{\ell\,2}_{m,n,i} + \sum_n k_n \Delta W^\ell_{m,n,:} \mathbf{J}_K \Delta W^{\ell\,T}_{m,n,:} + c_m \Delta W^\ell_{m,:} \mathbf{J}_{NK} \Delta W^{\ell\,T}_{m,:}. \qquad (6)
```

### 3.3 无数据优化

为实现无数据优化目标，我们略去式 (6) 中的系数（ $`e_{n,i}`$ 、 $`k_n`$ 和 $`c_m`$ ），得到式 (8) 中的近似目标，并由我们的快速 SQuant 框架对其进行优化。我们在附录 A.2 和附录 A.3 中给出该略去过程，并通过实验验证该近似几乎不影响性能。可以很容易看出，最小化下式不需要训练样本：

```math
\arg\min_{\Delta W^\ell_{m,:}} \sum_{n,i} \Delta W^{\ell\,2}_{m,n,i} + \sum_n \Delta W^\ell_{m,n,:} \mathbf{J}_K \Delta W^{\ell\,T}_{m,n,:} + \Delta W^\ell_{m,:} \mathbf{J}_{NK} \Delta W^{\ell\,T}_{m,:} \qquad (7)
```

```math
= \arg\min_{\Delta W^\ell_{m,:}} \sum_{n,i} \Delta W^{\ell\,2}_{m,n,i} + \sum_n (\sum_i \Delta W^\ell_{m,n,i})^2 + (\sum_{n,i} \Delta W^\ell_{m,n,i})^2. \qquad (8)
```

接下来，我们在离散空间中变换整体目标式 (8)，并解释如何依次组合并优化这三个近似子项。不失一般性，我们假设所有权重已经用 $`W^\ell_{m,:}`$ 对应的缩放参数 $`s_m`$ 进行了缩放。

**子项分析** 对于逐元素项，即式 (8) 的第一项，问题简化为下面的目标，我们称之为 SQuant-E：

```math
\widehat{\Delta W}^\ell_{m,:} = \arg\min_{\Delta W^\ell_{m,:}} \sum_{n,i} \Delta W^{\ell\,2}_{m,n,i} = \arg\min_{\Delta W^\ell_{m,n,i}} |\Delta W^\ell_{m,n,i}| \Leftrightarrow \forall \widehat{\Delta W}^\ell_{m,n,i},\ |\widehat{\Delta W}^\ell_{m,n,i}| \le r_e = 0.5, \qquad (9)
```

当 $`r_e = 0.5`$ 时，SQuant-E 本质上就是取整方法。取整不引入任何近似误差，且每个权重元素的复杂度为 $`O(1)`$ 。然而，正如许多已有工作指出的（Nagel et al., 2020），就近取整并非最优，因为它只考虑了矩阵 $`\mathbb{E}[\mathbf{x}^\ell \mathbf{x}^{\ell T}]`$ 的对角元素，而忽略了其余大多数元素。

对于逐卷积核项（式 (8) 的第二项），我们有下面称为 SQuant-K 的目标：

```math
\widehat{\Delta W}^\ell_{m,:} = \arg\min_{\Delta W^\ell_{m,:}} \sum_n (\sum_i \Delta W^\ell_{m,n,i})^2 = \arg\min_{\Delta W^\ell_{m,n,:}} |\sum_i \Delta W^\ell_{m,n,i}| \Leftrightarrow \forall \widehat{\Delta W}^\ell_{m,n,:},\ |\sum_i \widehat{\Delta W}^\ell_{m,n,i}| \le r_k = 0.5, \qquad (10)
```

其中 $`|\sum_i \Delta W^\ell_{m,n,i}|`$ 是卷积中每个逐卷积核权重矩阵的误差绝对值之和（Absolute Sum of Error, ASE），由于量化是离散的， $`r_k`$ 等于 0.5。换言之，SQuant 基于的洞察是（带符号）误差之和，而非绝对（无符号）误差的累加。

类似地，对于逐输出通道项（式 (8) 的第三项），我们有 SQuant-C：

```math
\widehat{\Delta W}^\ell_{m,:} = \arg\min_{\Delta W^\ell_{m,:}} (\sum_{n,i} \Delta W^\ell_{m,n,i})^2 \Leftrightarrow \forall \widehat{\Delta W}^\ell_{m,:},\ |\sum_{n,i} \widehat{\Delta W}^\ell_{m,n,i}| \le r_c = 0.5. \qquad (11)
```

**约束放松（Relaxation）** 显然， $`r_e = 0.5`$ 与 $`r_k = 0.5`$ 相互冲突，因为取整（ $`r_e = 0.5`$ ）只能保证 SQuant-K 的上界 $`\dot{r}_k = 0.5K`$ 。一些元素需要把约束 $`r_e`$ 放松到更大的数，如 1.0，才能满足 $`r_k = 0.5`$ 。类似地，SQuant-C 也需要把 $`r_k`$ 放松到 1.0。

**CASE 翻转** 我们采用翻转方法（Nagel et al., 2020）来最小化 ASE。由于量化是离散的，已取整的元素可以通过 $`\pm 1`$ 的整数变动被翻转（从向上取整变为向下取整，反之亦然）。形式上，我们需要求出一个翻转集合 $`f_m`$ ，通过按顺序（SQuant-E $`\to`$ SQuant-K $`\to`$ SQuant-C）并在放松约束的条件下组合这三个子项，来满足整体目标式 (8)。优化之后， $`f_m`$ 将满足

```math
\forall (m,n,i) \notin f_m,\ |\widehat{\Delta W}^\ell_{m,n,i}| \le 0.5; \qquad \forall (m,n,j) \in f_m,\ 0.5 \le |\widehat{\Delta W}^\ell_{m,n,j}| \lt 1.0, \qquad (12)
```

其中 $`f_m`$ 是第 $`m`$ 个输出通道中被翻转元素的索引集合。具体地，我们需要翻转 $`k = \lfloor \mathrm{ASE} \rceil`$ 个元素，这些元素的扰动与 $`\sum_i \Delta W^\ell_{m,n,i}`$ 同号。我们在附录 B.1 中通过说明向离散问题的转换过程，证明了式 (10) 与式 (11) 的等价性。然而，任意 $`k`$ 个元素都能满足式 (10)，导致搜索空间很大。幸运的是，基于式 (9)，SQuant-K 可以选择扰动最大的前 $`k`$ 个元素，因为在 SQuant-E 的约束下，它们翻转后的扰动最小。因此，我们采用受约束的 ASE（Constrained ASE, CASE），通过 top-$`k`$ 扰动算法来优化 SQuant-E&K 的组合，附录 B.2 证明了这是最小化 CASE 的唯一解。显然，SQuant-E&K&C 需要在 SQuant-E&K 之后对“已 SQuant 的”卷积核进行“翻转”。注意，为满足约束 $`r_k = 1.0`$ ，我们对每个卷积核只能翻转一个元素。

下一节将介绍用于 CASE 翻转的、具有线性计算复杂度的高效 SQuant 算法。

### 3.4 即时（On-the-Fly）SQuant

**渐进式算法** 我们设计了算法 1 所示的渐进式算法，以满足既定的优化目标，即最小化权重扰动的 CASE。渐进式算法的关键洞察是，逐步校准由细粒度对角子项引入的、与全局最优解的偏差。为校准 SQuant-E，SQuant-K 翻转某些已取整的元素；SQuant-K 校准之后，SQuant-C 再进一步翻转已 SQuant 的卷积核。我们先对权重取整并更新其扰动以满足 $`r_e = 0.5`$ （第 4-5 行）。然后运行 SQuant-K（第 6 行），在 $`r_e = 1.0`$ 下翻转特定元素，满足 $`r_k = 0.5`$ ，并更新卷积核扰动（第 7 行）。随后的 SQuant-C（第 8 行）在 $`r_k = 1.0`$ 下进一步翻转特定卷积核，满足 $`r_c = 0.5`$ 。最后得到量化权重（第 9 行）。

**算法 1：渐进式 SQuant 算法（Progressive SQuant Algorithm）**

```text
输入：第 l 层的权重张量 W，第 l 层的缩放因子 s。
输出：第 l 层的量化权重张量 C。
1  foreach m ∈ [1, .., M] do                       // SQuant-C：对 M 个输出通道做 SQuant
2      foreach n ∈ [1, .., N] do                   // SQuant-K：对 N 个卷积核做 SQuant
3          foreach i ∈ [1, ..., K] do              // SQuant-E：对 K 个元素取整
4              E[m,n,i]  = round(W[m,n,i] / s[m])  // 缩放并 SQuant-E（取整）
5              ΔE[m,n,i] = E[m,n,i] - W[m,n,i]     // 元素扰动
6          K[m,n,:]  = SQuantFlip(E[m,n,:], ΔE[m,n,:])  // SQuant-K
7          ΔK[m,n,:] = UpdatePerturbation(ΔE[m,n,:])    // 卷积核扰动
8      C[m,:] = SQuantFlip(K[m,:], ΔK[m,:]) · s[m]      // SQuant-C
9  return C
```

**翻转算法** SQuant-K 与 SQuant-C 可以使用同一个翻转函数。翻转算法（算法 2）的目标是找到合适的待翻转元素集合 $`f`$ ，以最小化 CASE。首先，我们需要计算累积扰动 $`e`$ （第 2 行）。我们选择扰动为正的权重来减小正的 $`e`$ ，反之对负的 $`e`$ 亦然。因此，我们把符号不同的元素置 0 以禁用它们（第 3 行）。显然，我们只需要 $`k = \lfloor |e| \rceil`$ 个元素，并使 $`|e| \lt r_k = 0.5`$ （第 4 行）。最后，我们翻转 $`|p|`$ 最大的 $`k`$ 个权重（第 5-6 行）。至此，我们已经对卷积核完成 SQuant，并把卷积核 CASE 调到 $`|e| \le r_k = 0.5`$ 。特别地，对于 FC 以及卷积核大小为 $`(1, 1)`$ 的 Conv，可以跳过 SQuant-K。如第 3.3 节所述，SQuant-C 对每个卷积核只翻转一个元素。因此，我们为 SQuant-C 更新卷积核扰动（算法 1 的第 7 行）以翻转卷积核，详见附录 B.3。这样，SQuant 在较低的计算复杂度下成功找出了最优组合 $`f`$ ，复杂度分析见附录 B.4。

**算法 2：SQuant 翻转算法（SQuant Flip Algorithm）**

```text
输入：已取整/已 SQuant 的权重 w；权重扰动 p。
输出：更新后的量化权重 w。
1  def SQuantFlip(w, p):
2      e = sum_i p[i]            // 累积扰动
3      p[e · p < 0] = 0          // 禁用与 e 符号不同的元素/卷积核
4      k = round(|e|)            // 根据 CASE 翻转 k 个元素/卷积核
5      f = TopK(|p|, k).indices  // 扰动最大的 k 个元素的索引
6      w[f] = Flip(w[f])         // 翻转与 e 同号的 k 个元素/卷积核
7      return w
```

**即时（On-the-Fly）框架** 从整体优化的角度看，SQuant-K 有 $`MN`$ 个子问题，而 SQuant-C 有 $`M`$ 个子问题。由于子问题相互独立，SQuant 对 DNN 加速器（如 GPU）十分友好，每个子问题都可以并行加速。由于不需要反向传播也不需要微调，SQuant 可以在计算和内存资源受限的仅推理设备上即时运行，这为权重量化优化提供了新的机会。下一节我们将展示 SQuant 令人印象深刻的效率和精度。

## 4 实验

为展示 SQuant 的优势，我们评估了 SQuant 以及四种最先进（SOTA）方法：DFQ（Nagel et al., 2019）、ZeroQ（Cai et al., 2020）、DSG（Zhang et al., 2021；Qin et al., 2021）和 GDFQ（Xu et al., 2020），评估使用 5 个不同的 CNN 模型，包括 ResNet-18 与 50（He et al., 2016）、Inception V3（Szegedy et al., 2016）、SqueezeNext（Gholami et al., 2018）和 ShuffleNet（Zhang et al., 2018），数据集为公认的标准数据集 ImageNet（Krizhevsky et al., 2012）。

在我们的实验中，SQuant 专注于权重量化，包括设定量化范围，以及在逐通道（per-channel）量化下选择网格点，这对硬件加速器十分友好。对于基于 BN 的方法，我们采用 DFQ（Nagel et al., 2019）建议的简单取整方法和较宽的激活量化范围，同时不违背无数据前提。我们以逐层（per-tensor）方式对激活张量进行裁剪，并使用均匀分布作为激活量化范围的初始化。所有 DFQ 算法均用 PyTorch（Paszke et al., 2019）实现，并在 Nvidia GPU A100-40GB 上评估。除非另有说明，所有实验均同时对权重和激活值进行量化。此外，所有实验均使用均匀量化网格，所有 SQuant 实验的超参数（如 $`r_e = r_k = 1.0`$ 和 $`r_c = 0.5`$ ）均相同。

### 4.1 与 SOTA 方法的比较

表 1 和表 2 给出了 ImageNet 数据集上各种比特宽度选择下的结果，将我们的 SQuant 与其他无数据方法进行比较。这些方法中，ZeroQ、DSG 和 GDFQ 是带反向传播的数据生成式方法。前两者是 PTQ 方法，而后者是 QAT 方法，它用合成数据对网络进行重训练。DFQ 是唯一真正无数据的方法，采用权重均衡（weight equalization）和偏置校正（bias correction）。

**表 1：** ResNet18 与 ResNet50 上无数据方法的结果。“No BP”表示生成数据时不使用反向传播算法，“No FT”表示权重量化不做微调（重训练）。

| Arch | Method | No BP | No FT | W-bit | A-bit | Top-1 |
|---|---|---|---|---|---|---|
| ResNet18 | Baseline | – | – | 32 | 32 | 71.47 |
| ResNet18 | DFQ | ✓ | ✓ | 4 | 4 | 0.10 |
| ResNet18 | ZeroQ | ✗ | ✓ | 4 | 4 | 19.09 |
| ResNet18 | DSG | ✗ | ✓ | 4 | 4 | 34.53 |
| ResNet18 | GDFQ | ✗ | ✗ | 4 | 4 | 60.60 |
| ResNet18 | SQuant | ✓ | ✓ | 4 | 4 | **66.14** |
| ResNet18 | DFQ | ✓ | ✓ | 6 | 6 | 67.30 |
| ResNet18 | ZeroQ | ✗ | ✓ | 6 | 6 | 69.84 |
| ResNet18 | DSG | ✗ | ✓ | 6 | 6 | 70.46 |
| ResNet18 | GDFQ | ✗ | ✗ | 6 | 6 | 70.13 |
| ResNet18 | SQuant | ✓ | ✓ | 6 | 6 | **70.74** |
| ResNet18 | DFQ | ✓ | ✓ | 8 | 8 | 69.70 |
| ResNet18 | ZeroQ | ✗ | ✓ | 8 | 8 | 71.43 |
| ResNet18 | GDFQ | ✗ | ✗ | 8 | 8 | 70.68 |
| ResNet18 | SQuant | ✓ | ✓ | 8 | 8 | **71.47** |
| ResNet50 | Baseline | – | – | 32 | 32 | 77.74 |
| ResNet50 | ZeroQ | ✗ | ✓ | 4 | 4 | 7.75 |
| ResNet50 | DSG | ✗ | ✓ | 4 | 4 | 23.10 |
| ResNet50 | GDFQ | ✗ | ✗ | 4 | 4 | 55.65 |
| ResNet50 | SQuant | ✓ | ✓ | 4 | 4 | **70.80** |
| ResNet50 | ZeroQ | ✗ | ✓ | 6 | 6 | 72.93 |
| ResNet50 | DSG | ✗ | ✓ | 6 | 6 | 76.07 |
| ResNet50 | GDFQ | ✗ | ✗ | 6 | 6 | 76.59 |
| ResNet50 | SQuant | ✓ | ✓ | 6 | 6 | **77.05** |
| ResNet50 | ZeroQ | ✗ | ✓ | 8 | 8 | 77.65 |
| ResNet50 | DSG | ✗ | ✓ | 8 | 8 | 77.68 |
| ResNet50 | GDFQ | ✗ | ✗ | 8 | 8 | 77.51 |
| ResNet50 | SQuant | ✓ | ✓ | 8 | 8 | **77.71** |

**表 2：** InceptionV3、SqueezeNext 与 ShuffleNet 上无数据方法的结果。

| Arch | Method | No BP | No FT | W-bit | A-bit | Top-1 |
|---|---|---|---|---|---|---|
| Inception V3 | Baseline | – | – | 32 | 32 | 78.81 |
| Inception V3 | ZeroQ | ✗ | ✓ | 4 | 4 | 18.20 |
| Inception V3 | GDFQ | ✗ | ✗ | 4 | 4 | 70.39 |
| Inception V3 | SQuant | ✓ | ✓ | 4 | 4 | **73.26** |
| Inception V3 | ZeroQ | ✗ | ✓ | 6 | 6 | 74.94 |
| Inception V3 | GDFQ | ✗ | ✗ | 6 | 6 | 77.20 |
| Inception V3 | SQuant | ✓ | ✓ | 6 | 6 | **78.30** |
| Inception V3 | ZeroQ | ✗ | ✓ | 8 | 8 | 78.78 |
| Inception V3 | GDFQ | ✗ | ✗ | 8 | 8 | 78.62 |
| Inception V3 | SQuant | ✓ | ✓ | 8 | 8 | **78.79** |
| SqueezeNext | Baseline | – | – | 32 | 32 | 69.38 |
| SqueezeNext | ZeroQ | ✗ | ✓ | 4 | 4 | 0.09 |
| SqueezeNext | GDFQ | ✗ | ✗ | 4 | 4 | 28.93 |
| SqueezeNext | SQuant | ✓ | ✓ | 4 | 4 | **43.45** |
| SqueezeNext | ZeroQ | ✗ | ✓ | 6 | 6 | 16.54 |
| SqueezeNext | GDFQ | ✗ | ✗ | 6 | 6 | 65.46 |
| SqueezeNext | SQuant | ✓ | ✓ | 6 | 6 | **67.34** |
| SqueezeNext | ZeroQ | ✗ | ✓ | 8 | 8 | 68.18 |
| SqueezeNext | GDFQ | ✗ | ✗ | 8 | 8 | 68.22 |
| SqueezeNext | SQuant | ✓ | ✓ | 8 | 8 | **69.22** |
| ShuffleNet | Baseline | – | – | 32 | 32 | 65.07 |
| ShuffleNet | ZeroQ | ✗ | ✓ | 6 | 6 | 35.21 |
| ShuffleNet | GDFQ | ✗ | ✗ | 6 | 6 | 60.12 |
| ShuffleNet | SQuant | ✓ | ✓ | 6 | 6 | **60.25** |
| ShuffleNet | ZeroQ | ✗ | ✓ | 8 | 8 | 64.34 |
| ShuffleNet | GDFQ | ✗ | ✗ | 8 | 8 | 64.03 |
| ShuffleNet | SQuant | ✓ | ✓ | 8 | 8 | **64.68** |

实验表明，SQuant 显著优于所有其他 SOTA DFQ 方法，即使这些方法借助合成数据集来校准其网络。8 比特量化由于精度更高，比低比特量化能更好地保持网络精度。随着比特宽度降低，SQuant 的收益愈发显著。在 4 比特量化下，SQuant 在所有模型上都比 PTQ 方法（即 DFQ、ZeroQ 和 DSG）高出 30% 以上。值得注意的是，SQuant 在所有情形下都超过了 GDFQ，在 4 比特量化下的 ResNet50 上甚至超过 15% 以上，尽管 GDFQ 是一种量化感知训练方法。

表 1 和表 2 还显示，在较低比特设置（如 4 比特）下，GDFQ 显著优于 ZeroQ 和 DSG。由于我们对这些方法采用相同的激活量化方法进行评估，这一结果表明权重量化在整体模型量化中起着关键作用。然而，GDFQ 需要借助反向传播（BP）进行微调（FT）。相比之下，SQuant 采用对权重扰动的直接优化目标，既不需要微调也不需要 BP，并且在 4 比特设置下仍优于 GDFQ。这些结果清楚地说明了 SQuant 这一基于 CASE 的优化框架的优势，即最小化权重扰动的 CASE。

### 4.2 SQuant 的效率

效率与精度的权衡对以往的 DFQ 方法而言颇具挑战。在 SQuant 之前，DFQ 是最快的，因为它不需要反向传播和微调，但它表现不佳，尤其是在低比特情形下。GDFQ 表现相对较好，但需要数小时才能完成 400 个 epoch，用于从权重生成合成数据并微调网络。SQuant 采用直接的优化目标，即最小化权重扰动的 CASE，将量化过程推到亚秒级。表 3 给出了使用 SQuant、ZeroQ 和 GDFQ 对这五个模型进行 4 比特量化的时间。高效的算法设计也促成了这一惊人的结果。注意，表 3 中的 SQuant 结果是所有层量化时间之和，如果并行量化各层，还会更快。由于 SQuant 不涉及反向传播和微调等复杂算法，单层平均只需 3 毫秒。这意味着我们可以在智能手机和物联网设备等仅支持推理的设备上实现 SQuant 算法，并即时量化网络。

**表 3：** SQuant、ZeroQ 和 GDFQ 在 GPU A100 上的 4 比特量化时间

| Arch | ResNet18 | ResNet50 | InceptionV3 | SqueezeNext | ShuffleNet |
|---|---|---|---|---|---|
| Layers | 21 | 54 | 95 | 112 | 50 |
| SQuant Time (ms) | 84 | 188 | 298 | 272 | 121 |
| ZeroQ Time (s) | 38 | 92 | 136 | 109 | 38 |
| GDFQ Time (hour) | 1.7 | 3.1 | 5.7 | 4.8 | 1.9 |

### 4.3 消融实验

**SQuant 粒度** 我们解耦了 SQuant-K 和 SQuant-C 的作用，它们优化 CASE 的粒度不同。如表 4 所示，它们的精度都优于 SQuant-E（即取整），而将它们组合起来能让 ResNet18 取得更高的精度。SQuant-E&C 的精度低于 SQuant-E&K，因为 SQuant-C 的近似误差比 SQuant-K 更显著。另一方面，仅用 SQuant-E 并非最优，因为它的粒度较小，忽略了大量 Hessian 信息，正如我们在第 3 节所分析的。该消融实验表明，SQuant-E&K&C 通过利用最多的 Hessian 信息（H-C）取得了最佳精度，并且 SQuant-E&K 借助 H-K 也比借助 H-E 的 SQuant-E 取得更高精度。

**表 4：** ResNet18 上的 SQuant 消融结果。

| Method | W-bit | A-bit | Top-1 |
|---|---|---|---|
| Baseline | 32 | 32 | 71.47 |
| SQuant-E | 3 | 32 | 2.05 |
| SQuant-E&C | 3 | 32 | 40.87 |
| SQuant-E&K | 3 | 32 | 52.07 |
| SQuant-E&K&C | 3 | 32 | 60.78 |
| SQuant-E | 4 | 32 | 48.15 |
| SQuant-E&C | 4 | 32 | 67.14 |
| SQuant-E&K | 4 | 32 | 68.07 |
| SQuant-E&K&C | 4 | 32 | 69.75 |

**与无数据 AdaRound 的比较** AdaRound（Nagel et al., 2020）是一种新颖的数据驱动 PTQ 方法，它同样利用基于 Hessian 的方法，在某种近似假设下对权重决定向上还是向下取整。在无数据前提下，我们把 ZeroQ 和 DSG 生成的合成数据喂给 AdaRound，以此增强 ZeroQ 和 DSG。表 5 的结果表明，SQuant 的精度优于无数据 AdaRound，因为 SQuant 直接优化 CASE 目标，而不是 AdaRound 所采用的输出激活 MSE。DSG+AdaRound 由于优化路径过长且采用基于梯度的方法，很难找到最优解。尽管 AdaRound 试图以逐层方式走一条更短的路径来微调权重，SQuant 在量化时间和精度上仍优于 AdaRound。

**表 5：** SQuant、ZeroQ 和 DSG 配合 AdaRound 的 ResNet18 结果。“No SD”表示无合成数据。

| Method | No BP | No SD | W-bit | A-bit | Top-1 |
|---|---|---|---|---|---|
| Baseline | – | – | 32 | 32 | 71.47 |
| ZeroQ + AdaRound | ✗ | ✗ | 3 | 32 | 49.86 |
| DSG + AdaRound | ✗ | ✗ | 3 | 32 | 56.09 |
| SQuant | ✓ | ✓ | 3 | 32 | 60.78 |
| ZeroQ + AdaRound | ✗ | ✗ | 4 | 32 | 63.86 |
| DSG + AdaRound | ✗ | ✗ | 4 | 32 | 66.87 |
| SQuant | ✓ | ✓ | 4 | 32 | 69.75 |
| ZeroQ + AdaRound | ✗ | ✗ | 5 | 32 | 68.39 |
| DSG + AdaRound | ✗ | ✗ | 5 | 32 | 68.97 |
| SQuant | ✓ | ✓ | 5 | 32 | 71.19 |

## 5 相关工作

压缩是降低 DNN 模型内存与计算开销的有前景的方法。剪枝（Han et al., 2015b;a）是利用 DNN 固有冗余性的有效途径之一。然而，剪枝会导致稀疏、不规则的内存访问，因此需要软件（Gale et al., 2020；Guan et al., 2020；Qiu et al., 2019；Guo et al., 2020a；Guan et al., 2021；Fedus et al., 2021）和硬件（Gondimalla et al., 2019；Guo et al., 2020b；Zhang et al., 2020；Wang et al., 2021）层面的优化来加速。

量化更为实用，因为它可以直接由现有加速器支持。量化感知训练（QAT）（Gupta et al., 2015；Jacob et al., 2018；Wang et al., 2019；Zhuang et al., 2021）是对网络进行重训练、缓解量化引入的精度下降的最有前景的技术之一。然而，其训练过程耗时且代价高昂。因此，训练后量化（PTQ）（Banner et al., 2018；Choukroun et al., 2019；Zhao et al., 2019；Nagel et al., 2020）由于无需任何微调或重训练过程而备受关注，代价是精度。

近来，人们提出了若干在没有原始训练数据集的情况下进行 CNN 量化的方法，这些方法称为无数据量化（DFQ），包括 PTQ（Nagel et al., 2019；Cai et al., 2020；Zhang et al., 2021）和 QAT（Xu et al., 2020；Liu et al., 2021；Qin et al., 2021；Choi et al., 2020）。DFQ（Nagel et al., 2019）和 ACIQ（Nagel et al., 2019）依靠权重均衡或偏置校正，不需要合成数据。其他工作则基于批归一化统计量（Cai et al., 2020）或对抗式知识蒸馏技术（Liu et al., 2021；Choi et al., 2020）合成数据来校准或微调网络。

## 6 结论

本文在无数据前提下，将原始的 Hessian 优化目标近似并组合为权重扰动的 CASE。出人意料的是，CASE 只涉及权重扰动，不需要关于任何数据集或网络结构的知识。基于此，我们提出了即时（on-the-fly）的 SQuant 框架。我们使用渐进式算法直接最小化 CASE，相比其他 DFQ 方法显著提升了精度。SQuant 大幅降低了优化复杂度并加速了无数据量化过程，而此前的工作需要反向传播，消耗大量计算和内存资源。总之，SQuant 在精度上优于其他无数据量化方法，并将量化处理时间推进到亚秒级。

## 致谢

我们感谢匿名审稿人提出的建设性反馈。本工作得到国家重点研发计划（Grant 2021ZD0110104）和国家自然科学基金（NSFC）项目（U21B2017、62072297 和 61832006）的资助。

## 附录

## A 近似与分解

### A.1 用于无数据量化的近似 Hessian 矩阵

整个网络的量化损失函数为

```math
\mathcal{L}(\Delta W) = \Delta W \, \mathbb{E}[\mathbf{H}] \, \Delta W^T. \qquad (13)
```

考虑如下定义的卷积层：

```math
Y_{m,h,w} = \sum_{n,i,j} W_{m,n,i,j} X_{n,h-i,w-j}. \qquad (14)
```

这里， $`Y`$ 有三个维度：输出通道、输出特征图高度和输出特征图宽度，即 $`(M \times OH \times OW)`$ ，以 $`(m,h,w)`$ 为索引； $`W`$ 有四个维度：输出通道、输入通道、卷积核高度和卷积核宽度，即 $`(M \times N \times KH \times KW)`$ ，以 $`(m,n,i,j)`$ 为索引； $`X`$ 有三个维度：输入通道、输入特征图高度和输入特征图宽度，即 $`(N \times IH \times IW)`$ ，以 $`(n, h-i, w-j)`$ 为索引。遵循 Nagel et al. (2020)，忽略层间和输出通道间的相互作用，对于特定的卷积层 $`\ell`$ 和输出通道 $`m`$ ，对应的逐输出通道 Hessian $`\mathbf{H}^{W^\ell_m}`$ 的元素为

```math
\mathbf{H}^{W^\ell_m}_{n,i,j,n',i',j'} = \frac{\partial^2 \mathcal{L}}{\partial W_{m,n,i,j} \, \partial W_{m,n',i',j'}} \qquad (15)
```

```math
= \frac{\partial}{\partial W_{m,n,i,j}} \sum_{h,w} \frac{\partial \mathcal{L}}{\partial Y_{m,h,w}} \frac{\partial Y_{m,h,w}}{\partial W_{m,n,i,j}} \qquad (16)
```

```math
= \frac{\partial}{\partial W_{m,n,i,j}} \sum_{h,w} \frac{\partial \mathcal{L}}{\partial Y_{m,h,w}} X_{n,h-i,w-j} \qquad (17)
```

```math
= \sum_{h,w} \left( \frac{\partial}{\partial Y_{m,h,w}} \frac{\partial \mathcal{L}}{\partial Y_{m,h',w'}} \right) X_{n,h-i,w-j} \qquad (18)
```

```math
= \sum_{h,w} \left( \frac{\partial}{\partial Y_{m,h,w}} \sum_{h',w'} \frac{\partial \mathcal{L}}{\partial Y_{m,h',w'}} X_{n',h'-i',w'-j'} \right) X_{n,h-i,w-j} \qquad (19)
```

```math
= \sum_{h,w} \sum_{h',w'} \frac{\partial^2 \mathcal{L}}{\partial Y_{m,h,w} \, \partial Y_{m,h',w'}} X_{n,h-i,w-j} X_{n',h'-i',w'-j'} \qquad (20)
```

假设 $`\nabla^2_{\mathbf{y}^\ell}\mathcal{L}`$ 为对角矩阵，可得到 (Nagel et al., 2020) 中的式 (30)：

```math
\mathbf{H}^{W^\ell_m}_{n,i,j,n',i',j'} \approx \sum_{h,w} \frac{\partial^2 \mathcal{L}}{\partial Y^2_{m,h,w}} X_{n,h-i,w-j} X_{n,h-i',w-j'}. \qquad (21)
```

为使式 (13) 与训练样本无关，我们假设输入特征图以类似的方式彼此自相关，从而得到

```math
\mathbb{E}\left[\mathbf{H}^{W^\ell_m}_{n,i,j,n',i',j'}\right] = \mathbb{E}\left[\sum_{h,w} \frac{\partial^2 \mathcal{L}}{\partial Y^2_{m,h,w}} X_{n,h-i,w-j} X_{n',h-i',w-j'}\right] \approx c_m \qquad (22)
```

对所有 $`n, i, j, n', i'`$ 和 $`j'`$ 成立，其中 $`c_m`$ 是常数。需要指出，式 (22) 是一个很强的假设。为了得到更精确的近似，我们进一步考察每个输入通道（即 $`n = n'`$ ， $`i \ne i'`$ 且 $`j \ne j'`$ ），发现

```math
\mathbb{E}\left[\mathbf{H}^{W^\ell_{m,n}}_{i,j,i',j'}\right] = \mathbb{E}\left[\sum_{h,w} \frac{\partial^2 \mathcal{L}}{\partial Y^2_{m,h,w}} X_{n,h-i,w-j} X_{n,h-i',w-j'}\right] \approx k_{m,n} \qquad (23)
```

对所有 $`i, j, i'`$ 和 $`j'`$ 成立，其中 $`k_{m,n}`$ 是常数。这通常是成立的，因为卷积核大小通常远小于特征图的大小，所以由不同的 $`i, j, i'`$ 和 $`j'`$ 引入的偏移相对于对整个特征图的求和而言，只是对 $`\mathbb{E}[\mathbf{H}^{W^\ell_{m,n}}_{i,j,i',j'}]`$ 的一个小扰动。最后，我们关注 Hessian 矩阵的每个对角元素（即 $`n = n'`$ ， $`i = i'`$ 且 $`j = j'`$ ），并记

```math
\mathbb{E}\left[\mathbf{H}^{W^\ell_{m,n,i,j}}\right] = \mathbb{E}\left[\sum_{h,w} \frac{\partial^2 \mathcal{L}}{\partial Y^2_{m,h,w}} X^2_{n,h-i,w-j}\right] = e_{m,n,i,j}, \qquad (24)
```

其中 $`e_{m,n,i,j}`$ 是常数。请注意，逐输出通道的期望 Hessian 矩阵 $`\mathbb{E}[\mathbf{H}^{W^\ell_m}_{n,i,j,n',i',j'}]`$ 是 $`\mathbb{E}[\mathbf{H}]`$ 的主子矩阵，因此它必须是半正定的。因此，我们令 $`e_{m,n,i,j} \gt k_{m,n} \gt c_m \gt 0`$ ，以确保对 $`\mathbb{E}[\mathbf{H}^{W^\ell_m}_{n,i,j,n',i',j'}]`$ 的近似也是半正定且非平凡的。同时考虑式 (22)、式 (23) 和式 (24)，我们可以得到式 (5) 所示的期望 Hessian 近似。将讨论推广到全连接层是直接的，故此处省略。

### A.2 分解

本节给出对 $`\mathbf{H}^{W^\ell_m} = l_m \mathbb{E}[\mathbf{x}^\ell \mathbf{x}^{\ell T}]`$ 的分解方法，见算法 3。首先，我们构造三个形状为 $`(NK, NK)`$ 的矩阵： $`\mathbf{C}' = \mathbf{J}_{NK}`$ ，

```math
\mathbf{K}' = \begin{bmatrix} \mathbf{J}_K & & \\ & \ddots & \\ & & \mathbf{J}_K \end{bmatrix}, \quad \mathbf{E}' = \begin{bmatrix} 1 & & \\ & \ddots & \\ & & 1 \end{bmatrix}.
```

这里， $`\mathbf{J}_{NK}`$ 是维度 $`NK = N \times K`$ 的全 1 矩阵， $`\mathbf{J}_K`$ 表示维度为 $`K`$ 的全 1 矩阵。第 $`n`$ 个对角块对应卷积中的第 $`n`$ 个卷积核，并具有相同的常数 $`k_n`$ 。 $`\mathbf{E}`$ 是对角元素均为 1 的对角矩阵。

**算法 3： $`\mathbb{E}[\mathbf{x}^\ell \mathbf{x}^{\ell T}]`$ 的分解**

```text
输入：E[x^l x^lT]，H；
      逐通道矩阵 C'；
      逐卷积核矩阵 K'；
      逐元素矩阵 E'。
输出：矩阵 E、K 和 C。
1   H' = |H|
2   c_m = (1 - ε) · min(H')                         // 逐输出通道
3   C = c_m C'
4   foreach n ∈ [1, ..., N] do                       // 逐卷积核
5       k_n = (1 - ε'_n) · min(H'[n:n+K, n:n+K] - c_m)
6       K[n,:] = k_n K'[n,:]
7       foreach i ∈ [1, ..., K] do                   // 逐元素
8           e[n,i] = H'[n×K+i, n×K+i] - c_m - k_n
9           E[n,i] = e[n,i] E'[n,i]
10  return E, K, C
```

在算法 3 中， $`0 \lt \epsilon, \epsilon' \lt 1`$ ，我们可以得到矩阵 $`\mathbf{E}`$ 、 $`\mathbf{K}`$ 和 $`\mathbf{C}`$ 。显然，对任意 $`\mathbb{E}[\mathbf{x}^\ell \mathbf{x}^{\ell T}] \approx \mathbf{E} + \mathbf{K} + \mathbf{C}`$ ，算法 3 都能使 $`c_m \gt 0`$ 、 $`k_n \gt 0`$ 且 $`e_{n,i} \gt 0`$ 。

### A.3 近似误差分析

为实现无数据优化目标，我们略去式 (6) 中的系数（ $`e_{n,i}`$ 、 $`k_n`$ 和 $`c_m`$ ），得到由我们的快速 SQuant 框架优化的式 (8) 中的近似目标。我们把式 (6) 近似为式 (8)，以实现快速的无数据量化。该近似误差并不显著，正文表 1 和表 2 中的综合结果已经显示出最终量化模型的高精度。该近似背后的直觉是，我们采用迭代过程逐步减小式 (6) 的每一项。由于每一项的系数（ $`e_{n,i}`$ 、 $`k_n`$ 和 $`c_m`$ ）为正，每一项的减小通常会带来精确目标式 (6) 的减小。本节我们对式 (6) 与式 (8) 之间的近似误差给出经验分析。

在该经验实验中，我们使用真实数据集来生成式 (6) 中 $`e_{n,i}`$ 、 $`k_n`$ 和 $`c_m`$ 的精确系数。为量化 SQuant 框架中的近似误差，我们评估一个称为近似精度（approximation precision）的指标，并表明我们达到了接近 95% 的近似精度。由于 SQuant 使用基于翻转的迭代优化框架来最小化式 (8)，我们定义：若一个元素的翻转同时使精确目标式 (6) 和近似目标式 (8) 减小，则称它被正确翻转。近似精度（AP）是基于无数据式 (8) 的正确元素相对于数据驱动式 (6) 的比例，即

```math
\mathrm{AP} = \frac{\text{Number of correct elements}}{\text{Number of flipped elements}}.
```

我们在 ImageNet 上对 ResNet18 在 4 比特仅权重量化（weight-only）下进行上述近似误差分析。我们在推理数据集上评估经 SQuant 的权重，并用 1000 个样本计算系数 $`e_{n,i}`$ 、 $`k_n`$ 和 $`c_m`$ 。表 6 给出了结果，清楚地表明 SQuant-E&K&C 达到了接近 100% 的近似精度。换言之，几乎所有被翻转的元素确实都能减小式 (6) 中的精确目标。基于这一经验研究，我们表明从式 (6) 到式 (8) 的近似对我们的无数据量化是有效的。

**表 6：** ResNet18 在 4 比特仅权重量化下的结果。“Flipped”是 SQuant 优化后被翻转元素的数量。“Correct”是与精确目标优化方向相同的元素数量。AP 为近似精度。

| Layers | SQuant-E&K Flipped | SQuant-E&K Correct | SQuant-E&K AP | SQuant-E&K&C Flipped | SQuant-E&K&C Correct | SQuant-E&K&C AP |
|---|---|---|---|---|---|---|
| 1 | 2346 | 2346 | 100.00 % | 123 | 123 | 100.0 % |
| 2 | 2683 | 2594 | 96.68 % | 97 | 97 | 100.0 % |
| 3 | 2662 | 2653 | 99.66 % | 100 | 100 | 100.0 % |
| 4 | 2698 | 2630 | 97.48 % | 107 | 107 | 100.0 % |
| 5 | - | - | - | 230 | 220 | 95.7 % |
| 6 | 5349 | 5339 | 99.81 % | 223 | 223 | 100.0 % |
| 7 | 10782 | 10676 | 99.02 % | 332 | 332 | 100.0 % |
| 8 | 10777 | 10633 | 98.66 % | 342 | 342 | 100.0 % |
| 9 | 10655 | 10424 | 97.83 % | 348 | 348 | 100.0 % |
| 10 | - | - | - | 649 | 619 | 95.4 % |
| 11 | 21371 | 21173 | 99.07 % | 663 | 663 | 100.0 % |
| 12 | 43116 | 41561 | 96.39 % | 906 | 906 | 100.0 % |
| 13 | 42976 | 41402 | 96.34 % | 932 | 932 | 100.0 % |
| 14 | 43321 | 41315 | 95.37 % | 918 | 918 | 100.0 % |
| 15 | - | - | - | 1988 | 1639 | 82.4 % |
| 16 | 86010 | 83070 | 96.58 % | 1846 | 1846 | 100.0 % |
| 17 | 171344 | 161358 | 94.17 % | 2629 | 2629 | 100.0 % |
| 18 | 172071 | 158066 | 91.86 % | 2602 | 2602 | 100.0 % |
| 19 | 172623 | 154536 | 89.52 % | 2504 | 2504 | 100.0 % |
| Total | 800784 | 749776 | 93.6 % | 17539 | 17150 | 97.8 % |
| Acc. | 68.07 | | | 69.75 | | |

## B SQuant 算法

### B.1 离散优化问题

我们介绍离散优化问题的转换。我们知道，量化就是把缩放后的元素取整到整数网格。每个量化步长有向上和向下两个取整方向，步长为 1。图 2 给出了 $`[0, 1]`$ 区间内的量化示例。

![图 2：翻转方法。元素 0.4 向下取整到 0.0，扰动为 Δw = −0.4，翻转后向上取整到 1.0，扰动为 Δw = 0.6；元素 0.7 向上取整到 1.0，扰动为 Δw = 0.3，翻转后向下取整到 0.0，扰动为 Δw = −0.7。](images/fig2.png)

**图 2：** 翻转方法。

显然，元素 0.7（0.4）可以向上（向下）取整到 1.0（0.0），原始扰动为 $`+0.3`$ （ $`-0.4`$ ），并可通过 $`-1`$ （ $`+1`$ ）的变动被翻转到 0.0（1.0），翻转扰动为 $`-0.7`$ （ $`+0.6`$ ）。每次翻转操作带来 $`\pm 1`$ 的整数变动，并将扰动增大到 $`[0.5, 1.0]`$ 。我们证明，总能找到 $`k = \lfloor |\sum_i \Delta W^\ell_{m,n,i}| \rceil`$ 个元素进行翻转，使得 $`|\sum_i \widehat{\Delta W}^\ell_{m,n,i}| \le 0.5`$ 。

*证明。* 假设第 $`n`$ 个卷积核有 $`K`$ 个元素，其中 $`a`$ 个向上取整的元素（索引集合为 $`\mathbf{f}_a`$ ）具有正扰动， $`b`$ 个向下取整的元素（索引集合为 $`\mathbf{f}_b`$ ）具有负扰动，且 $`K = a + b`$ 。那么我们有

```math
|\sum_i \Delta W^\ell_{m,n,i}| = |\sum_t \Delta W^\ell_{m,n,t} - \sum_j |\Delta W^\ell_{m,n,j}||, \quad t \in \mathbf{f}_a,\ j \in \mathbf{f}_b \qquad (25)
```

```math
\le \max(\sum_t \Delta W^\ell_{m,n,t},\ \sum_j |\Delta W^\ell_{m,n,j}|), \quad t \in \mathbf{f}_a,\ j \in \mathbf{f}_b \qquad (26)
```

不失一般性，令 $`\sum_t \Delta W^\ell_{m,n,t} \gt \sum_j |\Delta W^\ell_{m,n,j}|`$ ，

```math
\max(\sum_t \Delta W^\ell_{m,n,t},\ \sum_j |\Delta W^\ell_{m,n,j}|) = \sum_t \Delta W^\ell_{m,n,t}, \quad t \in \mathbf{f}_a,\ j \in \mathbf{f}_b \qquad (27)
```

```math
\le 0.5 \cdot a. \qquad (28)
```

因此，我们总能在大小为 $`a`$ 的 $`\mathbf{f}_a`$ 中找到 $`k = \lfloor |\sum_i \Delta W^\ell_{m,n,i}| \rceil \le \lfloor 0.5 \cdot a \rceil`$ 个元素进行向下翻转，使得 $`|\sum_i \widehat{\Delta W}^\ell_{m,n,i}| \le 0.5`$ 。例如，若 $`\sum_i \Delta W^\ell_{m,n,i} = 3.2`$ ，我们需要把 3 个具有正扰动的元素（向上取整）翻转为负扰动（向下取整），变动为 $`-3.0`$ 。于是有

```math
\widehat{\Delta W}^\ell_{m,n,:} = \arg\min_{\Delta W^\ell_{m,n,:}} (\sum_i \Delta W^\ell_{m,n,i})^2 \Rightarrow |\sum_i \widehat{\Delta W}^\ell_{m,n,i}| = |k - |\sum_i \Delta W^\ell_{m,n,i}||. \qquad (29)
```

对每个卷积核， $`|\sum_i \Delta W^\ell_{m,n,i}| \ge 0`$ ， $`\sum_i \widehat{\Delta W}^\ell_{m,n,i}`$ 的最小值为 $`|k - |\sum_i \Delta W^\ell_{m,n,i}|| \le 0.5`$ 。这样，式 (10) 的充分性得证：

```math
\widehat{\Delta W}^\ell_{m,:} = \arg\min_{\Delta W^\ell_{m,n,:}} (\sum_i \Delta W^\ell_{m,n,i})^2 \Rightarrow \forall \widehat{\Delta W}^\ell_{m,n,:},\ |\sum_i \widehat{\Delta W}^\ell_{m,n,i}| \le r_k = 0.5 \qquad (30)
```

当 $`a = K`$ ， $`b = 0`$ 且所有扰动均为 0.5 时，原始的 $`\sum_i \Delta W^\ell_{m,n,i}`$ 取得上界 $`0.5 \cdot K`$ 。 $`\square`$

*证明。* 若对第 $`n`$ 个卷积核翻转 $`k-1`$ 或 $`k+1`$ 个元素，则 $`\sum_i \widehat{\Delta W}^\ell_{m,n,i}`$ 可分别减小到 $`|k - 1 - |\sum_i \Delta W^\ell_{m,n,i}||`$ 和 $`|k + 1 - |\sum_i \Delta W^\ell_{m,n,i}||`$ 。显然，

```math
|k - 1 - |\sum_i \Delta W^\ell_{m,n,i}|| = |\lfloor |\sum_i \Delta W^\ell_{m,n,i}| \rceil - 1 - |\sum_i \Delta W^\ell_{m,n,i}|| \gt 0.5, \qquad (31)
```

```math
|k + 1 - |\sum_i \Delta W^\ell_{m,n,i}|| = |\lfloor |\sum_i \Delta W^\ell_{m,n,i}| \rceil + 1 - |\sum_i \Delta W^\ell_{m,n,i}|| \gt 0.5. \qquad (32)
```

对其他不等于 $`k`$ 的数，我们也能得到相同的结论。因此，当 $`r_k \le 0.5`$ 时，只有翻转 $`k`$ 个元素这一个值（即最小值）满足式 (10)。这样，式 (10) 的必要性得证：

```math
\arg\min_{\Delta W^\ell_{m,n,:}} (\sum_i \Delta W^\ell_{m,n,i})^2 \Leftrightarrow \forall \widehat{\Delta W}^\ell_{m,n,:},\ |\sum_i \widehat{\Delta W}^\ell_{m,n,i}| \le r_k = 0.5 \qquad (33)
```

类似地，我们可以把所有结论推广到 SQuant-C。 $`\square`$

对于 SQuant，我们只考虑在一个量化步长内的翻转操作，并选择符号与 $`\sum_i \Delta W^\ell_{m,n,i}`$ 相同的元素，因为跨越更多量化步长的翻转（例如把 0.7 翻转到 $`-1.0`$ ）以及选择扰动符号不同的元素，都会造成更大的扰动，并违背式 (8)。我们将在下一节解释这一点。

### B.2 Top-$`k`$ 扰动算法的证明

*证明。* 我们将证明 SQuant-E&K 会导出 top-$`k`$ 算法。对第 $`n`$ 个卷积核，SQuant-E 与 SQuant-K 组合的优化目标为

```math
\arg\min_{\Delta W^\ell_{m,n,:}} \sum_i (\Delta W^\ell_{m,n,i})^2 + (\sum_i \Delta W^\ell_{m,n,i})^2, \qquad (34)
```

这就是式 (8) 的前两项。不失一般性，假设 $`e = \sum_i \Delta W^\ell_{m,n,i} \gt 0`$ ，则 SQuant 需要翻转 $`k = \lfloor e \rceil`$ 个扰动 $`\gt 0`$ 的元素，将 $`\sum_i \Delta W^\ell_{m,n,i}`$ 变为 $`e - k`$ ，并且无论选择哪 $`k`$ 个元素，它都仍是常数 $`e - k`$ 。因此，这 $`k`$ 个元素仅由式 (34) 的第一项 $`\sum_i (\Delta W^\ell_{m,n,i})^2`$ 决定。我们记 $`f`$ 为被翻转的 $`k`$ 个元素的索引集合，并记第 $`n`$ 个卷积核的原始扰动为 $`O = \Delta W^\ell_{m,n,:}`$ 。于是 $`O_j \gt 0,\ j \in f`$ 。将 $`f`$ 与 $`O`$ 代入式 (34)，得到翻转 $`k`$ 个元素后关于 $`f`$ 的优化目标：

```math
\arg\min_f \sum_t (|O_t|)^2 + \sum_j (1 - |O_j|)^2 + (e - k)^2, \quad t \notin f,\ j \in f,\ O_j \gt 0 \qquad (35)
```

```math
= \arg\min_f \sum_i (|O_i|)^2 - \sum_j (|O_j|)^2 + \sum_j (1 - |O_j|)^2, \quad j \in f,\ O_j \gt 0 \qquad (36)
```

```math
= \arg\min_f \sum_j [(1 - |O_j|)^2 - |O_j|^2], \quad j \in f,\ O_j \gt 0 \qquad (37)
```

```math
= \arg\min_f \sum_j (1 - 2|O_j|), \quad j \in f,\ O_j \gt 0 \qquad (38)
```

```math
= \arg\max_f \sum_j (|O_j|), \quad j \in f,\ O_j \gt 0. \qquad (39)
```

因此，式 (39) 本质上就是 top-$`k`$ 扰动算法。我们可以很容易地把 top-$`k`$ 算法推广到 SQuant-C，并在 B.3 中设计扰动更新算法。

### B.3 扰动更新算法

SQuant-K 把所有已取整的元素初始化为翻转候选。SQuant-K 之后，我们基于 top-$`k`$ 扰动算法（B.2）的洞察，按算法 4 为 SQuant-C 更新翻转候选。

**过度 SQuant（Over SQuant）** 首先，我们把 $`k \gt |e|`$ 的情形定义为“过度 SQuant”（第 6 行）。例如，若某个卷积核的 $`e = +1.6`$ ，我们需要通过翻转 $`k = 2`$ 个元素 $`\lbrace 2.6, 2.7\rbrace`$ 到 $`\lbrace 2, 2\rbrace`$ ，把它 SQuant 到 $`-0.4`$ ，以满足其落在 $`(-0.5, 0.5]`$ 内。显然，当 SQuant-C 需要该卷积核来校准时，最后一个元素 2.7 应当是第一个、也是唯一的候选（第 7、8 行），把它翻转回原先取整的数 3，使 $`e = +0.6`$ ，因为在被翻转的 $`k`$ 个元素中它的元素扰动最大，而翻转回去后其元素扰动最小（ $`|-0.3| \lt 0.5`$ ）。对 $`e \lt 0`$ 则反之。

**不足 SQuant（Under SQuant）** 对于“不足 SQuant”（第 9 行），我们需要把第一个未被翻转的元素作为 SQuant-C 的翻转候选（第 10、11 行），当 SQuant-C 翻转该卷积核的这个元素时，会使该卷积核变为“过度 SQuant”，其卷积核扰动绝对值落在 $`(0.5, 1.0)`$ 内。

最终，每个卷积核只有一个候选翻转元素供 SQuant-C 满足式 (8)。实际中，很容易把扰动更新算法与翻转算法融合，而无额外开销。

**算法 4：扰动更新算法（Perturbation Update Algorithm）**

```text
输入：权重扰动 p；
输出：更新后的权重扰动 p。
1   def UpdatePerturbation(p):
2       e = sum_i p[i]              // 累积扰动（带符号的 CASE）
3       p[e · p < 0] = 0            // 禁用与 e 符号不同的元素/卷积核
4       k = round(|e|)              // 根据 CASE 翻转 k 个元素/卷积核
5       f = TopK(|p|, k).indices    // 扰动最大的 k 个元素的索引
6       if k > |e| then             // 过度 SQuant
7           i = f[k]                // f 中第 k 个（最后一个）元素
8           v = p[i]                // 0.5 <= |v| < 1.0
9       else                        // 不足 SQuant
10          i = TopK(|p|, k+1).indices[k+1]  // p 中第 (k+1) 大的元素
11          v = p[i]                // |v| <= 0.5
12      p = 0                       // 禁用所有元素
13      p[i] = v                    // 该卷积核供 SQuant-C 使用的唯一翻转候选元素
14      return p
```

### B.4 复杂度分析

由式 (4) 描述的原始优化问题是 NP 难的，复杂度为 $`O(M \cdot 2^{NK})`$ 。基于 SQuant 近似，新的优化目标是最小化 CASE，其复杂度为：SQuant-C 为 $`O(M \cdot 2^N)`$ ，SQuant-K 为 $`O(MN \cdot 2^K)`$ ，SQuant-E 为 $`O(MNK)`$ 。SQuant 被优化为 top-$`k`$ 算法，每个子问题的复杂度显著降低到 $`O(n \cdot \log(k))`$ 。我们的实验表明，在 SQuant-K 预优化之后，SQuant-C 只需一个很小的 top-$`k`$ 数（如 $`k = 32`$ ）即可满足所有情形。对于含 9 个元素的 $`3 \times 3`$ 卷积核，SQuant-K 只需 $`k = 4`$ ，因为卷积核 CASE 始终 $`\le 0.5K = 4.5`$ 。最终，它们的复杂度可以降为线性：SQuant-C 为 $`O(M \cdot N \cdot 5)`$ ，SQuant-K 为 $`O(MN \cdot 9 \cdot 2)`$ 。


## 参考文献

- Ron Banner, Yury Nahshan, Elad Hoffer, and Daniel Soudry. Post-training 4-bit quantization of convolution networks for rapid-deployment. arXiv preprint arXiv:1810.05723, 2018.

- Yaohui Cai, Zhewei Yao, Zhen Dong, Amir Gholami, Michael W Mahoney, and Kurt Keutzer. Zeroq: A novel zero shot quantization framework. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 13169–13178, 2020.

- Yoojin Choi, Jihwan Choi, Mostafa El-Khamy, and Jungwon Lee. Data-free network quantization with adversarial knowledge distillation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops, pp. 710–711, 2020.

- Yoni Choukroun, Eli Kravchik, Fan Yang, and Pavel Kisilev. Low-bit quantization of neural networks for efficient inference. In ICCV Workshops, pp. 3009–3018, 2019.

- Xin Dong, Shangyu Chen, and Sinno Jialin Pan. Learning to prune deep neural networks via layer-wise optimal brain surgeon. arXiv preprint arXiv:1705.07565, 2017.

- Zhen Dong, Zhewei Yao, Yaohui Cai, Daiyaan Arfeen, Amir Gholami, Michael W Mahoney, and Kurt Keutzer. Hawq-v2: Hessian aware trace-weighted quantization of neural networks. arXiv preprint arXiv:1911.03852, 2019a.

- Zhen Dong, Zhewei Yao, Amir Gholami, Michael W Mahoney, and Kurt Keutzer. Hawq: Hessian aware quantization of neural networks with mixed-precision. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 293–302, 2019b.

- William Fedus, Barret Zoph, and Noam Shazeer. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. arXiv preprint arXiv:2101.03961, 2021.

- Trevor Gale, Matei Zaharia, Cliff Young, and Erich Elsen. Sparse gpu kernels for deep learning. In SC20: International Conference for High Performance Computing, Networking, Storage and Analysis, pp. 1–14. IEEE, 2020.

- Amir Gholami, Kiseok Kwon, Bichen Wu, Zizheng Tai, Xiangyu Yue, Peter Jin, Sicheng Zhao, and Kurt Keutzer. Squeezenext: Hardware-aware neural network design. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition Workshops, pp. 1638–1647, 2018.

- Ashish Gondimalla, Noah Chesnut, Mithuna Thottethodi, and TN Vijaykumar. Sparten: A sparse tensor accelerator for convolutional neural networks. In Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture, pp. 151–165, 2019.

- Yue Guan, Jingwen Leng, Chao Li, Quan Chen, and Minyi Guo. How far does bert look at: Distance-based clustering and analysis of bert’s attention. In Proceedings of the 28th International Conference on Computational Linguistics, pp. 3853–3860, 2020.

- Yue Guan, Zhengyi Li, Jingwen Leng, Zhouhan Lin, Minyi Guo, and Yuhao Zhu. Block-skim: Efficient question answering for transformer. arXiv preprint arXiv:2112.08560, 2021.

- Cong Guo, Bo Yang Hsueh, Jingwen Leng, Yuxian Qiu, Yue Guan, Zehuan Wang, Xiaoying Jia, Xipeng Li, Minyi Guo, and Yuhao Zhu. Accelerating sparse dnn models without hardware-support via tile-wise sparsity. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis, pp. 1–15, 2020a.

- Cong Guo, Yangjie Zhou, Jingwen Leng, Yuhao Zhu, Zidong Du, Quan Chen, Chao Li, Bin Yao, and Minyi Guo. Balancing efficiency and flexibility for dnn acceleration via temporal gpu-systolic array integration. In 2020 57th ACM/IEEE Design Automation Conference (DAC), pp. 1–6. IEEE, 2020b.

- Suyog Gupta, Ankur Agrawal, Kailash Gopalakrishnan, and Pritish Narayanan. Deep learning with limited numerical precision. In International conference on machine learning, pp. 1737–1746. PMLR, 2015.

- Song Han, Huizi Mao, and William J Dally. Deep compression: Compressing deep neural networks with pruning, trained quantization and huffman coding. arXiv preprint arXiv:1510.00149, 2015a.

- Song Han, Jeff Pool, John Tran, and William J Dally. Learning both weights and connections for efficient neural networks. arXiv preprint arXiv:1506.02626, 2015b.

- Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 770–778, 2016.

- Itay Hubara, Yury Nahshan, Yair Hanani, Ron Banner, and Daniel Soudry. Improving post training neural quantization: Layer-wise calibration and integer programming. arXiv preprint arXiv:2006.10518, 2020.

- Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang, Andrew Howard, Hartwig Adam, and Dmitry Kalenichenko. Quantization and training of neural networks for efficient integer-arithmetic-only inference. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 2704–2713, 2018.

- Alex Krizhevsky, Ilya Sutskever, and Geoffrey E Hinton. Imagenet classification with deep con- volutional neural networks. Advances in neural information processing systems, 25:1097–1105, 2012.

- Yuhang Li, Ruihao Gong, Xu Tan, Yang Yang, Peng Hu, Qi Zhang, Fengwei Yu, Wei Wang, and Shi Gu. Brecq: Pushing the limit of post-training quantization by block reconstruction. arXiv preprint arXiv:2102.05426, 2021.

- Yuang Liu, Wei Zhang, and Jun Wang. Zero-shot adversarial quantization. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 1512–1521, 2021.

- Markus Nagel, Mart van Baalen, Tijmen Blankevoort, and Max Welling. Data-free quantization through weight equalization and bias correction. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 1325–1334, 2019.

- Markus Nagel, Rana Ali Amjad, Mart Van Baalen, Christos Louizos, and Tijmen Blankevoort. Up or down? adaptive rounding for post-training quantization. In International Conference on Machine Learning, pp. 7197–7206. PMLR, 2020.

- Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. Pytorch: An imperative style, high-performance deep learning library. Advances in neural information processing systems, 32: 8026–8037, 2019.

- Xu Qian, Victor Li, and Crews Darren. Channel-wise hessian aware trace-weighted quantization of neural networks. arXiv preprint arXiv:2008.08284, 2020.

- Haotong Qin, Yifu Ding, Xiangguo Zhang, Aoyu Li, Jiakai Wang, Xianglong Liu, and Jiwen Lu. Diverse sample generation: Pushing the limit of data-free quantization. arXiv preprint arXiv:2109.00212, 2021.

- Yuxian Qiu, Jingwen Leng, Cong Guo, Quan Chen, Chao Li, Minyi Guo, and Yuhao Zhu. Adver- sarial defense through network profiling based path extraction. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 4777–4786, 2019.

- Sheng Shen, Zhen Dong, Jiayu Ye, Linjian Ma, Zhewei Yao, Amir Gholami, Michael W Mahoney, and Kurt Keutzer. Q-bert: Hessian based ultra low precision quantization of bert. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, pp. 8815–8821, 2020.

- Christian Szegedy, Vincent Vanhoucke, Sergey Ioffe, Jon Shlens, and Zbigniew Wojna. Rethinking the inception architecture for computer vision. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 2818–2826, 2016.

- Yang Wang, Chen Zhang, Zhiqiang Xie, Cong Guo, Yunxin Liu, and Jingwen Leng. Dual-side sparse tensor core. In Proceedings of the 48th Annual International Symposium on Computer Architecture, ISCA ’21, pp. 1083–1095, 2021.

- Ziwei Wang, Jiwen Lu, Chenxin Tao, Jie Zhou, and Qi Tian. Learning channel-wise interactions for binary convolutional neural networks. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 568–577, 2019.

- Yikai Wu, Xingyu Zhu, Chenwei Wu, Annie Wang, and Rong Ge. Dissecting hessian: Understanding common structure of hessian in neural networks. arXiv preprint arXiv:2010.04261, 2020.

- Shoukai Xu, Haokun Li, Bohan Zhuang, Jing Liu, Jiezhang Cao, Chuangrun Liang, and Mingkui Tan. Generative low-bitwidth data free quantization. In European Conference on Computer Vision, pp. 1–17. Springer, 2020.

- Zhewei Yao, Zhen Dong, Zhangcheng Zheng, Amir Gholami, Jiali Yu, Eric Tan, Leyuan Wang, Qijing Huang, Yida Wang, Michael Mahoney, et al. Hawq-v3: Dyadic neural network quantization. In International Conference on Machine Learning, pp. 11875–11886. PMLR, 2021.

- Shixing Yu, Zhewei Yao, Amir Gholami, Zhen Dong, Michael W Mahoney, and Kurt Keutzer. Hessian-aware pruning and optimal neural implant. arXiv preprint arXiv:2101.08940, 2021.

- Xiangguo Zhang, Haotong Qin, Yifu Ding, Ruihao Gong, Qinghua Yan, Renshuai Tao, Yuhang Li, Fengwei Yu, and Xianglong Liu. Diversifying sample generation for accurate data-free quantization. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 15658–15667, 2021.

- Xiangyu Zhang, Xinyu Zhou, Mengxiao Lin, and Jian Sun. Shufflenet: An extremely efficient convolutional neural network for mobile devices. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 6848–6856, 2018.

- Zhekai Zhang, Hanrui Wang, Song Han, and William J Dally. Sparch: Efficient architecture for sparse matrix multiplication. In 2020 IEEE International Symposium on High Performance Computer Architecture (HPCA), pp. 261–274. IEEE, 2020.

- Ritchie Zhao, Yuwei Hu, Jordan Dotzel, Chris De Sa, and Zhiru Zhang. Improving neural network quantization without retraining using outlier channel splitting. In International conference on machine learning, pp. 7543–7552. PMLR, 2019.

- Bohan Zhuang, Mingkui Tan, Jing Liu, Lingqiao Liu, Ian Reid, and Chunhua Shen. Effective training of convolutional neural networks with low-bitwidth weights and activations. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2021.
