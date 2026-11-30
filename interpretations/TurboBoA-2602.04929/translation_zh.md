> 中文翻译（意译，非逐句直译）：本文是对 arXiv:2602.04929 [TurboBoA: Faster and Exact Attention-aware Quantization without Backpropagation](https://arxiv.org/abs/2602.04929)（ICLR 2026，Samsung Research）的分节中文讲解，用自己的话复述，表格、数字与公式保持原样。原文许可：CC BY-NC-ND 4.0。

# TurboBoA：无需反向传播、更快且精确的注意力感知量化

作者：Junhan Kim, Yeo Jeong Park, Seungwoo Son, Chungman Lee, Ho-young Kim, Joonyoung Kim, Yongkweon Jeon（通讯作者）。单位：Samsung Research, Seoul。

## 摘要

LLM 越来越大，训练后量化（PTQ）对降低显存与计算开销越来越重要。GPTQ 因为高效而广受关注，几个 GPU 小时就能量化十亿级模型。但它假设各层相互独立，在低比特（如 INT2）下精度掉得很厉害。BoA 的改进是把注意力模块内部跨层的依赖带进了 Hessian，精度因此明显提升，可是它必须沿 out-channel 逐个顺序量化，速度远不如 GPTQ。

TurboBoA 是一个同样不需要反向传播的 PTQ 算法，目标是保住 BoA 的精度优势、同时大幅提速，包含三点创新：

1. 一次联合量化多个 out-channel，并给出闭式的误差补偿规则，减少串行步数，获得三倍以上的加速；
2. 对前面已量化层传递过来的误差做修正；
3. 自适应地计算量化网格，并用坐标下降（CD）做精修，使网格与迭代更新后的权重保持对齐。

实验表明 TurboBoA 在明显快于 BoA 的同时精度还更好；与离群值抑制方法（旋转、缩放）结合后，在仅权重量化和权重+激活量化两种设置下都达到 SOTA。代码计划发布在 https://github.com/SamsungLabs/TurboBoA 。

## 1 引言

LLM 规模快速膨胀，部署在资源受限硬件上很困难，PTQ（只用少量校准数据降低权重和激活精度）因此很受重视。LLM 的 PTQ 流程一般分两步：先通过缩放（如 SmoothQuant）或旋转（如 QuaRot）压制权重/激活中的离群值，使模型对量化更鲁棒；再在给定位宽下量化变换后的模型。对权重量化，基于 Hessian 引导误差补偿、不用梯度训练的方法（GPTQ、GPTAQ 等）用得最广。

GPTQ 是其中的代表，但它假设层间独立，INT2 这类低比特下精度严重下降。BoA 在 Hessian 近似里用注意力重建误差来弥补这一点，捕获了注意力内部的跨层依赖，较 GPTQ 提升显著。代价是：为了让每个 out-channel 的量化误差都能被补偿，BoA 必须逐 out-channel 顺序量化（见图 1），这个串行过程很慢，效率远低于 GPTQ。

本文的目标是在不牺牲精度、最好还能再提升精度的前提下加速 BoA。贡献如下：

- 提出 TurboBoA，同时量化多个 out-channel 以减少串行步数，并把它们之间的依赖显式放进误差补偿（命题 3.1，第 3.1 节）。计时结果显示相对 BoA 有三倍以上加速（表 2）。
- 加入两个提升性能的特性（第 3.2、3.3 节）：其一，补偿从前面已量化层传来的误差，缓解随深度累积的误差（命题 3.2）；其二，自适应地在每次量化前确定网格以匹配被更新过的权重，并进一步精修网格以降低注意力重建误差（命题 3.3）。
- 大量实验显示 TurboBoA 比 BoA 明显更快且更准（表 3）；与离群值抑制技术结合，在仅权重和权重+激活量化上都是 SOTA（表 4、表 5）。

符号约定：小写字母为向量，大写为矩阵； $`\mathbf{W}_{i,:}`$ 是第 $`i`$ 行（即第 $`i`$ 个 out-channel）， $`\mathbf{W}_{:,j}`$ 是第 $`j`$ 列； $`\mathbf{W}_{\mathcal{B},:}`$ 表示取下标集合 $`\mathcal{B}`$ 对应的行子矩阵， $`\mathbf{W}_{:,\mathcal{B}}`$ 表示列子矩阵； $`\mathbf{e}_i`$ 是第 $`i`$ 维为 1 的单位向量， $`\mathbf{I}`$ 是单位阵， $`\mathbf{0}_{d_1\times d_2}`$ 、 $`\mathbf{1}_{d_1\times d_2}`$ 分别是全 0、全 1 矩阵。

## 2 相关工作

### 2.1 LLM 量化

PTQ 的目标是尽量减小量化对任务损失的影响，通常松弛成逐层重建问题：

```math
\min_{\mathbf{Q}\in\mathcal{Q}} \|(\mathbf{Q}-\mathbf{W})\mathbf{X}\|_F^2 \quad (1)
```

其中 $`\mathbf{W}\in\mathbb{R}^{d_{out}\times d_{in}}`$ 是某层权重， $`\mathbf{X}\in\mathbb{R}^{d_{in}\times L}`$ 是长度为 $`L`$ 的输入， $`\mathcal{Q}`$ 是离散量化权重集合。采用逐通道量化时：

```math
\mathcal{Q} = \lbrace \text{diag}(\mathbf{s})\mathbf{W}_{int} \rbrace,\quad \mathbf{W}_{int}\in\lbrace 0,\ldots,2^b-1\rbrace^{d_{out}\times d_{in}} \quad (2)
```

$`\mathbf{s}\in\mathbb{R}^{d_{out}}`$ 为缩放向量， $`b`$ 为目标位宽。

早期 PTQ 把离散取整问题改写成连续优化，用梯度训练来学量化权重：AdaRound 提出可微的取整近似，BRECQ 把它推广到块级重建以考虑跨层依赖。这些方法在 ResNet 这类小模型上有效，但依赖耗时的梯度训练，对十亿参数的 LLM 不现实。

因此近期研究转向低成本方案，可分成两类互相正交的路线：一类是不用反向传播、靠 Hessian 引导误差补偿的方法（GPTQ、BoA）；另一类是基于变换的方法，通过缩放或旋转压制离群值，让 LLM 更适合量化（SmoothQuant、QuaRot）。本文属于第一类，目的是同时提升 BoA 的效率与精度；与 GPTQ、BoA 一样，也能与变换类方法有效组合，两类方法互补性很强。

### 2.2 无反向传播的权重量化

这类算法通过迭代地"量化一个、补偿其余"来快速量化 LLM，补偿公式为（GPTQ）：

```math
\Delta \mathbf{w} = -\frac{w_p - q_p}{\mathbf{U}_{p,p}}\mathbf{U}_{p,:},\quad \mathbf{U}=\text{Chol}(\mathbf{H}^{-1})^T \quad (3)
```

$`q_p`$ 是权重 $`w_p`$ 的量化值， $`\mathbf{H}`$ 为 Hessian， $`\text{Chol}(\cdot)`$ 为 Cholesky 分解， $`\mathbf{U}`$ 是上三角矩阵且 $`\mathbf{H}^{-1}=\mathbf{U}^T\mathbf{U}`$ 。

首个把这一原理扩展到 LLM 的是 GPTQ，但它基于逐层重建误差近似 Hessian，没有考虑层间依赖，在 INT2 等低比特下次优。BoA 则用注意力重建误差来近似 Hessian，所得 Hessian 显式建模了 out-channel 之间的依赖（见表 1 的 $`\mathbf{H}_{out}`$ ），使得可以为每个 out-channel 做误差补偿，相对 GPTQ 精度提升明显。但这样的 Hessian 使跨 out-channel 的串行处理无法避免：第二个 out-channel 要等第一个的量化误差补偿完才能量化，而 GPTQ 是所有 out-channel 同时量化的（见图 1）。BoA 的缓解办法是假设各注意力头相互独立，在不同头之间并行（例如所有头的第一个 out-channel 同时量化），有一定加速，但仍明显慢于 GPTQ，体现了精度与效率的折中。

表 1：GPTQ 与 BoA 中用于近似 Hessian 的损失及对应的 Hessian（ $`h`$ 为注意力头下标）

| 方法 | 层 | 损失 ($`\|\mathbf{G}\Delta\mathbf{W}\mathbf{X}\|_F^2`$) | $`\mathbf{H}=\mathbf{H}_{in}\otimes\mathbf{H}_{out}`$ |
|---|---|---|---|
| GPTQ | $`\mathbf{W}_{\lbrace Q,K,V\rbrace}`$ | $`\|\Delta\mathbf{W}\mathbf{X}\|_F^2`$ | $`\mathbf{X}\mathbf{X}^T\otimes\mathbf{I}`$ |
| BoA | $`\mathbf{W}_{Q,h}`$ | $`\|\mathbf{K}_h\Delta\mathbf{W}_{Q,h}\mathbf{X}\|_F^2`$ | $`\mathbf{X}\mathbf{X}^T\otimes\mathbf{K}_h^T\mathbf{K}_h`$ |
| BoA | $`\mathbf{W}_{K,h}`$ | $`\|\mathbf{Q}_h\Delta\mathbf{W}_{K,h}\mathbf{X}\|_F^2`$ | $`\mathbf{X}\mathbf{X}^T\otimes\mathbf{Q}_h^T\mathbf{Q}_h`$ |
| BoA | $`\mathbf{W}_{V,h}`$ | $`\|\mathbf{W}_{out,h}\Delta\mathbf{W}_{V,h}\mathbf{X}\mathbf{A}_h^T\|_F^2`$ | $`\mathbf{X}\mathbf{A}_h^T\mathbf{A}_h\mathbf{X}^T\otimes\mathbf{W}_{out,h}^T\mathbf{W}_{out,h}`$ |

## 3 TurboBoA

TurboBoA 的三项创新分别对应下面三个小节。

### 3.1 同时量化多个 out-channel

BoA 逐个量化 out-channel。例如 Llama3-8B 里 Q、K、V 投影权重（单个头）有 128 个 out-channel，BoA 就需要 128 次串行操作，而 GPTQ 是全部并行的，所以 BoA 慢得多。

![图 1：GPTQ、BoA 与 TurboBoA 的量化顺序。(a) GPTQ 联合量化所有 out-channel，但没有误差补偿；(b) BoA 有误差补偿，但 out-channel 间必须完全串行；(c) TurboBoA 一次联合量化 N 个 out-channel，在减少串行步数的同时仍保留误差补偿。](images/fig1_quant_order.png)

TurboBoA 一次同时量化 $`N`$ 个 out-channel，从而减少串行次数（图 1）。上例中取 $`N=16`$ ，串行次数从 128 降到 8。注意这 $`N`$ 个 out-channel 虽然像 GPTQ 那样被当成互相独立地同时量化，但它们之间的依赖会被显式放进误差补偿步骤里：不是简单地为每个通道各自累加补偿，而是把对多个 out-channel 误差的补偿写成一个约束优化问题：

```math
\min_{\Delta\mathbf{W}} \|\mathbf{G}\Delta\mathbf{W}\mathbf{X}\|_F^2, \quad \text{s.t. } \mathbf{e}_i^T\Delta\mathbf{W}=\mathbf{Q}_{i,:}-\mathbf{W}_{i,:}\ (0\le i\lt N) \quad (4)
```

其中 $`\mathbf{Q}_{i,:}`$ 是 $`\mathbf{W}_{i,:}`$ 的量化结果， $`\|\mathbf{G}\Delta\mathbf{W}\mathbf{X}\|_F^2`$ 是对表 1 中各种注意力重建误差的统一记号（例如对 query 投影 $`\mathbf{W}_{Q,h}`$ 有 $`\mathbf{G}=\mathbf{K}_h`$ ）。

**命题 3.1** 设 $`\mathbf{W}`$ 的 Hessian 为 $`\mathbf{H}=\mathbf{H}_{in}\otimes\mathbf{H}_{out}`$ 。假设 $`\mathbf{W}`$ 的前 $`N`$ 个 out-channel 已被同时量化，其余 out-channel 被更新以最小化 (4) 中的注意力重建误差，则更新量满足

```math
[\Delta\mathbf{W}]_{N:,:} = -[\mathbf{U}_{out}^T]_{N:,\mathcal{B}}[\mathbf{U}_{out}^T]_{\mathcal{B},\mathcal{B}}^{-1}(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:}) \quad (5)
```

其中 $`\mathcal{B}=\lbrace 0,\ldots,N-1\rbrace`$ ， $`\mathbf{U}_{out}=\text{Chol}(\mathbf{H}_{out}^{-1})^T`$ 。证明见附录 C。

一个自然的疑问：联合量化会不会必然带来精度损失？在原始 BoA 里，第一个 out-channel 的误差可由后面所有 out-channel 来补偿（上例中 127 个通道参与补偿）；而 TurboBoA 一次量化多个，可用于补偿的通道数变少（ $`N=16`$ 时 127→112）。作者在 4.2 节用实验说明，补偿自由度减少带来的退化可以忽略，即便在低比特下也是如此（表 2）。

### 3.2 对已量化层的误差补偿

BoA 的另一个局限是没有考虑前面已量化层传递过来的量化误差。量化时，一层产生的误差会扰动后续层的输入分布，并随深度累积（GPTAQ 也有此观察）。

设 $`\widetilde{\mathbf{X}}`$ 为原始全精度（FP）输入，输入偏差 $`\Delta\mathbf{X}:=\mathbf{X}-\widetilde{\mathbf{X}}`$ 会给注意力输出带来额外失真：

```math
\mathbf{G}\mathbf{Q}\mathbf{X}-\mathbf{G}\mathbf{W}\widetilde{\mathbf{X}} = \mathbf{G}(\mathbf{Q}-\mathbf{W})\mathbf{X}+\mathbf{G}\mathbf{W}(\mathbf{X}-\widetilde{\mathbf{X}}) = \mathbf{G}\Delta\mathbf{W}\mathbf{X}+\mathbf{G}\mathbf{W}\Delta\mathbf{X} \quad (6)
```

其中 $`\mathbf{G}\Delta\mathbf{W}\mathbf{X}`$ 是当前层量化引入的误差， $`\mathbf{G}\mathbf{W}\Delta\mathbf{X}`$ 是输入被扰动造成的输出偏差。作者把后一项也显式纳入误差补偿：量化 $`N`$ 个 out-channel $`\mathbf{W}_{\mathcal{B},:}`$ 后，既补偿权重扰动带来的误差（ $`\mathbf{G}_{:,\mathcal{B}}\Delta\mathbf{W}_{\mathcal{B},:}\mathbf{X}`$ ），也补偿输入偏差带来的误差（ $`\mathbf{G}_{:,\mathcal{B}}\mathbf{W}_{\mathcal{B},:}\Delta\mathbf{X}`$ ），问题 (4) 随之改写为：

```math
\min_{\Delta\mathbf{W}} \|\mathbf{G}\Delta\mathbf{W}\mathbf{X}+\mathbf{G}_{:,\mathcal{B}}\mathbf{W}_{\mathcal{B},:}\Delta\mathbf{X}\|_F^2, \quad \text{s.t. } \mathbf{e}_i^T\Delta\mathbf{W}=\mathbf{Q}_{i,:}-\mathbf{W}_{i,:}\ (0\le i\lt N) \quad (7)
```

**命题 3.2** 设 $`\mathbf{W}`$ 的 Hessian 为 $`\mathbf{H}=\mathbf{H}_{in}\otimes\mathbf{H}_{out}`$ 。假设前 $`N`$ 个 out-channel 已被同时量化，且输入 $`\mathbf{X}`$ 因更早层的量化误差偏离了 FP 表示 $`\widetilde{\mathbf{X}}`$ ，则使 (7) 的注意力重建误差最小的其余 out-channel 更新量为

```math
[\Delta\mathbf{W}]_{N:,:} = -[\mathbf{U}_{out}^T]_{N:,\mathcal{B}}[\mathbf{U}_{out}^T]_{\mathcal{B},\mathcal{B}}^{-1}\left((\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:})-\mathbf{W}_{\mathcal{B},:}\mathbf{R}\mathbf{H}_{in}^{-1}\right) \quad (8)
```

其中 $`\mathcal{B}=\lbrace 0,\ldots,N-1\rbrace`$ ， $`\mathbf{U}_{out}=\text{Chol}(\mathbf{H}_{out}^{-1})^T`$ ， $`\mathbf{R}=\Delta\mathbf{X}\mathbf{X}^T`$ 。证明见附录 D。

和第一层的更新规则 (5) 相比，(8) 多了一项与输入偏差 $`\Delta\mathbf{X}`$ 相关的项，显式补偿跨已量化层传递的误差，使量化模型在各层都更忠实地复现 FP 模型的行为。

这个思路受 GPTAQ 的误差补偿框架启发，关键区别在于 $`\mathbf{H}_{out}`$ 的结构：GPTAQ 假设 $`\mathbf{H}_{out}=\mathbf{I}`$ ，out-channel 之间解耦，优化退化为一组互相独立的向量方程；而本文处理的是一般（可能稠密的） $`\mathbf{H}_{out}`$ ，要把 out-channel 之间的依赖考虑进来，从逐向量的可分离优化变成了耦合的矩阵形式，推导更复杂（见附录 D）。

### 3.3 自适应网格选择与注意力级精修

BoA 的网格计算还有两处不足。第一，网格一经初始化便在整个迭代过程中固定不变；但 out-channel 会因误差补偿持续被更新，初始网格就与更新后的权重错位。低比特下尤其严重，因为大的权重扰动 $`(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:})`$ 会引起大的更新 $`[\Delta\mathbf{W}]_{N:,:}`$ （见 (5)）。第二，BoA 计算网格时最小化的是逐层重建损失，这与最小化注意力重建误差的目标并不一致。

对此，TurboBoA 在每个（组）out-channel 量化之前才确定网格（算法 1 第 9 行），保证每一步量化用的网格与先前已更新的权重对齐；为减少开销，只对当前这一步要量化的 out-channel 计算网格。此外还加了一步网格精修（算法 1 第 12 行）：冻结迭代过程（算法 1 第 7-11 行）里得到的整数权重 $`\mathbf{W}_{int}\in\lbrace 0,1,\ldots,2^b-1\rbrace^{d_{out}\times d_{in}}`$ ，只精修缩放向量 $`\mathbf{s}\in\mathbb{R}^{d_{out}}`$ ，进一步降低 (6) 中的注意力重建误差：

```math
\min_{\mathbf{s}} \|\mathbf{G}(\text{diag}(\mathbf{s})\mathbf{W}_{int}-\mathbf{W})\mathbf{X}+\mathbf{G}\mathbf{W}\Delta\mathbf{X}\|_F^2 \quad (9)
```

求解采用坐标下降（CD）：每次只更新一个缩放、固定其余。命题 3.3 给出每个 CD 步的闭式更新，免去昂贵的数值优化。

**命题 3.3** 设 $`\mathbf{W}`$ 的 Hessian 为 $`\mathbf{H}=\mathbf{H}_{in}\otimes\mathbf{H}_{out}`$ ，已量化为 $`\mathbf{Q}=\text{diag}(\mathbf{s})\mathbf{W}_{int}`$ ，其中 $`\mathbf{s}`$ 是缩放向量、 $`\mathbf{W}_{int}`$ 为固定的整数权重。通过 CD 精修缩放以最小化 (9) 的注意力重建误差，则每个 CD 步的更新规则为

```math
s_j^* = s_j + \frac{[\mathbf{W}_{int}(\mathbf{H}_{in}(\mathbf{W}-\mathbf{Q})^T-\mathbf{R}^T\mathbf{W}^T)\mathbf{H}_{out}]_{j,j}}{[\mathbf{W}_{int}\mathbf{H}_{in}\mathbf{W}_{int}^T]_{j,j}[\mathbf{H}_{out}]_{j,j}}
```

其中 $`\mathbf{R}=\Delta\mathbf{X}\mathbf{X}^T`$ 。证明见附录 E。

精修缩放之后再更新量化权重（算法 1 第 13 行），得到 TurboBoA 的最终输出。

### 算法 1 的流程梳理

输入：Q/K/V 权重 $`\mathbf{W}_{\lbrace Q,K,V\rbrace}\in\mathbb{R}^{H\times d_h\times d}`$ 、目标位宽 $`b`$ 、输入 $`\mathbf{X}`$ 及其 FP 版本 $`\widetilde{\mathbf{X}}`$ 、联合量化的通道数 $`N`$ 、稳定系数 $`\alpha`$ 。对 $`\mathbf{W}_Q`$ 、 $`\mathbf{W}_K`$ 、 $`\mathbf{W}_V`$ 逐一处理：

1. 初始化量化输出 $`\mathbf{Q}_h`$ 、整数权重 $`\mathbf{W}_{int,h}`$ 为 0，通道缩放 $`\mathbf{s}_h`$ 为 1；
2. 计算注意力感知的 Hessian $`\mathbf{H}_{in,h}`$ 、 $`\mathbf{H}_{out,h}`$ ，再算 $`\mathbf{U}_{in,h}=\text{Chol}(\mathbf{H}_{in,h}^{-1})^T`$ 、 $`\mathbf{U}_{out,h}=\text{Chol}(\mathbf{H}_{out,h}^{-1})^T`$ 以及 $`\mathbf{R}=\alpha(\mathbf{X}-\widetilde{\mathbf{X}})\widetilde{\mathbf{X}}^T`$ （原文如此， $`\alpha`$ 即稳定系数）；
3. 初始化更新后的权重 $`\widetilde{\mathbf{W}}\leftarrow\mathbf{W}`$ ；
4. 对 $`i=0,N,2N,\ldots`$ 循环：取 $`\mathcal{B}=\lbrace i,\ldots,i+N-1\rbrace`$ 对应的 $`N`$ 个 out-channel $`\mathbf{W}^{(i)}`$ ；先设定它们的缩放 $`[\mathbf{s}_h]_{\mathcal{B}}\leftarrow\min_s \text{tr}(\Delta\mathbf{W}^{(i)}\mathbf{H}_{in,h}(\Delta\mathbf{W}^{(i)})^T)`$ ；再调用 GPTAQ（算法 3）在输入维度上量化 $`\mathbf{W}^{(i)}`$ ，得到 $`[\mathbf{Q}_h]_{\mathcal{B},:}`$ 与 $`[\mathbf{W}_{int,h}]_{\mathcal{B},:}`$ ；然后用命题 3.2 的规则更新其余 out-channel：

```math
[\widetilde{\mathbf{W}}_h]_{i+N:,:} \leftarrow [\widetilde{\mathbf{W}}_h]_{i+N:,:} - [\mathbf{U}_{out,h}^T]_{i+N:,\mathcal{B}}[\mathbf{U}_{out,h}^T]_{\mathcal{B},\mathcal{B}}^{-1}([\widetilde{\mathbf{W}}_h]_{\mathcal{B},:}-[\mathbf{Q}_h]_{\mathcal{B},:}) + [\mathbf{U}_{out,h}^T]_{i+N:,\mathcal{B}}[\mathbf{U}_{out,h}^T]_{\mathcal{B},\mathcal{B}}^{-1}[\widetilde{\mathbf{W}}_h]_{\mathcal{B},:}\mathbf{R}\mathbf{H}_{in,h}^{-1}
```

5. 循环结束后精修缩放： $`\mathbf{s}_h\leftarrow\min_s\|\mathbf{G}_h(\text{diag}(\mathbf{s})\mathbf{W}_{int,h}-\mathbf{W}_h)\mathbf{X}+\mathbf{G}_h\mathbf{W}_h\Delta\mathbf{X}\|_F^2`$ （算法 2）；
6. 更新量化权重 $`\mathbf{Q}_h\leftarrow\text{diag}(\mathbf{s}_h)\mathbf{W}_{int,h}`$ 。

## 4 实验

### 4.1 实验设置

模型为 Llama 系列。沿用前人做法，校准数据取 WikiText-2（Wiki2）中随机采样的 128 条、长度 2048 的序列。评测指标是 Wiki2 与 C4 测试集上的困惑度（PPL），以及 8 个零样本常识推理任务的平均准确率（ARC-challenge/easy、BoolQ、HellaSwag、LAMBADA、OpenbookQA、PIQA、WinoGrande）。所有实验在 NVIDIA H100（80GB）上完成，大部分模型单卡即可，70B 模型用两张卡。

**Hessian**：直接采用 BoA 推出的 Hessian（表 1），因为它们是目前文献里最精确的闭式 Hessian。但作者强调命题 3.1-3.3 并不依赖 BoA 的 Hessian，可用于任何 Kronecker 结构的 Hessian $`\mathbf{H}=\mathbf{H}_{in}\otimes\mathbf{H}_{out}`$ ，将来出现更好的 Hessian 可直接套用。

**联合量化超参 $`N`$**：消融显示 $`N`$ 到 16 为止加速都很明显，再增大（32、64）收益有限。为稳妥，所有主实验保守地取 $`N=16`$ ，详见 4.2。

**基于 CD 的缩放精修**：CD 迭代次数取 1（算法 2 中 $`n_{iter}=1`$ ），更多迭代只带来很小改进，消融见附录 F.4。

**稳定系数 $`\alpha`$**：沿用 GPTAQ 实现，引入 $`\alpha`$ 调节前面层量化误差造成的输入偏差 $`\Delta\mathbf{X}`$ 的影响（算法 1 第 5 行）。它起正则作用，防止补偿项对累积失真过度调整而引发数值不稳定。实验中在 $`\alpha\in\lbrace 0.05, 0.125, 0.25\rbrace`$ 里为每个模型选最好的结果报告。

### 4.2 消融实验

**加速**：先看特性 F1（联合量化 $`N`$ 个 out-channel）的作用，在 $`N\in\lbrace 4,8,16,32,64\rbrace`$ 下测量耗时。处理时间随 $`N`$ 增大显著下降（表 2）， $`N=16`$ 时已超过三倍加速；对 70B 模型，绝对时间节省 9~12 小时，模型越大收益越可观。

直觉上 $`N`$ 变大会减少可用于补偿的自由度，但实测直到 $`N=64`$ 性能退化都可忽略，说明剩余通道的补偿能力足够，且更新规则 (5) 有效刻画了通道间相关性。误差界随 $`N`$ 的理论刻画留作开放问题。尽管大 $`N`$ 允许激进并行，但 $`N=16`$ 之后加速收益递减，所以其余实验保守取 $`N=16`$ ，保留更大的补偿余地。

表 2：多行（多 out-channel）处理消融（INT2 量化）。方法一栏中 $`N=1`$ 为 BoA， $`N\ge4`$ 为 BoA + F1。

| 方法 | $`N`$ | Llama3.2-1B 时间(min) | Wiki2 (↓) | Llama3.2-3B 时间(min) | Wiki2 (↓) | Llama3-8B 时间(min) | Wiki2 (↓) | Llama3.1-70B 时间(hr) | Wiki2 (↓) |
|---|---|---|---|---|---|---|---|---|---|
| BoA | 1 | 13.32 | 40.40 | 59.94 | 32.26 | 94.75 | 15.20 | 16.99 | 7.726 |
| BoA + F1 | 4 | 6.255 | 41.09 | 22.68 | 32.21 | 39.46 | 15.27 | 7.683 | 7.721 |
| BoA + F1 | 8 | 5.002 | 41.53 | 16.01 | 31.66 | 30.55 | 15.30 | 6.274 | 7.714 |
| BoA + F1 | 16 | 4.363 | 41.85 | 12.70 | 31.99 | 25.30 | 15.41 | 5.636 | 7.758 |
| BoA + F1 | 32 | 3.985 | 41.75 | 11.01 | 32.15 | 22.95 | 15.22 | 5.060 | 7.746 |
| BoA + F1 | 64 | - | - | 10.29 | 32.31 | 21.56 | 15.44 | 4.885 | 7.774 |

注：与 BoA 一样，量化权重之前先应用了 QuaRot。TurboBoA 在 Llama3.2-1B 取 $`N=64`$ 、其他模型取 $`N=128`$ 时退化为 GPTQ。

**性能提升**：再看另外两个特性的效果：对已量化层的误差补偿（F2）与自适应网格加 CD 精修（F3）。如表 3 所示，单独加入任一特性都有稳定提升。例如在 Llama3.2-1B 上，F2 把 Wiki2 PPL 从 41.85 降到 37.15、C4 PPL 从 108.1 降到 92.58，说明缓解跨层深度的误差累积确实有用；F3 让网格更贴合更新后的权重分布，把 Wiki2 与 C4 PPL 分别降到 39.45 和 107.3。二者组合效果最好，说明互补；Llama3.2-1B 上 TurboBoA 达到 Wiki2 33.33、C4 85.55，相对 BoA 基线大幅下降，更大的模型上趋势一致。

表 3：提升性能的特性消融（INT2 量化）。第二行（无 F2、F3）即 BoA + F1（ $`N=16`$ ），时间单位为分钟，量化前已应用 QuaRot。

| 方法 | F2 | F3 | 1B Wiki2 (↓) | 1B C4 (↓) | 1B Time | 3B Wiki2 (↓) | 3B C4 (↓) | 3B Time | 8B Wiki2 (↓) | 8B C4 (↓) | 8B Time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BoA | | | 40.40 | 104.9 | 13.32 | 32.26 | 79.17 | 59.94 | 15.20 | 36.95 | 94.75 |
| TurboBoA ($`N=16`$) | | | 41.85 | 108.1 | 4.363 | 31.99 | 80.09 | 12.70 | 15.41 | 38.96 | 25.30 |
| TurboBoA ($`N=16`$) | ✓ | | 37.15 | 92.58 | 6.253 | 25.92 | 63.48 | 17.51 | 14.21 | 34.67 | 40.16 |
| TurboBoA ($`N=16`$) | | ✓ | 39.45 | 107.3 | 4.426 | 31.12 | 73.57 | 12.84 | 15.01 | 36.40 | 25.39 |
| TurboBoA ($`N=16`$) | ✓ | ✓ | 33.33 | 85.55 | 6.263 | 24.10 | 54.20 | 17.71 | 13.54 | 32.99 | 40.20 |

最后看这些特性的运行时开销：F3 只增加很少（Llama3-8B 上约一分钟）；F2 的开销更明显，因为需要额外对 FP 模型做一次前向来计算输入偏差 $`\Delta\mathbf{X}`$ 。不过这是一次性的固定成本，FP 激活 $`\widetilde{\mathbf{X}}`$ 与量化过程无关。即使如此，TurboBoA 整个量化流程仍明显快于 BoA，F1 减少串行操作带来的收益超过了为提升精度而增加的计算。

### 4.3 与已有方法比较

比较对象包括主基线 BoA，以及通过缩放/旋转压制离群值的变换类方法：OmniQuant、DuQuant、QuaRot、SpinQuant、OSTQuant（各方法细节见附录 B）。

**仅权重量化**：与 BoA 一致，TurboBoA 与无需训练、无额外推理开销的 QuaRot 结合。与 SpinQuant、OSTQuant 等其他变换的互补性放在权重+激活设置里考察（表 5）。不做任何变换的结果见附录 F.1，展示了所提误差修正与网格选择自身的有效性；附录 F.2 与 GPTAQ 直接比较，说明低比特下纳入 out-channel 间依赖的重要性。

表 4：变换后的 Llama2 与 Llama3 模型上的仅权重量化性能（† 表示官方代码不支持使用分组查询注意力的模型）

(a) PPL (↓)

| 精度 | 变换 | 量化器 | Llama3.2-1B Wiki2 | C4 | Llama3.2-3B Wiki2 | C4 | Llama3-8B Wiki2 | C4 | Llama2-7B Wiki2 | C4 | Llama2-13B Wiki2 | C4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | Baseline | | 13.16 | 21.31 | 11.05 | 16.49 | 6.139 | 9.444 | 5.473 | 7.266 | 4.885 | 6.730 |
| INT3 | OmniQuant† | RTN | - | - | - | - | - | - | 6.640 | 9.383 | 5.593 | 7.989 |
| INT3 | DuQuant | RTN | 2.7e4 | 1.8e4 | 15.18 | 22.31 | 10.78 | 17.90 | 6.226 | 8.645 | 5.414 | 7.598 |
| INT3 | SpinQuant | RTN | 18.04 | 31.06 | 12.29 | 21.79 | 8.352 | 14.55 | 6.456 | 10.11 | 5.576 | 8.595 |
| INT3 | SpinQuant | GPTQ | 16.21 | 27.60 | 12.87 | 20.47 | 7.438 | 12.75 | 6.001 | 8.619 | 5.299 | 7.682 |
| INT3 | QuaRot | RTN | 98.24 | 139.0 | 89.54 | 101.1 | 38.64 | 51.43 | 129.2 | 111.9 | 48.06 | 48.79 |
| INT3 | QuaRot | GPTQ | 16.56 | 27.28 | 13.58 | 20.48 | 7.490 | 12.92 | 6.122 | 8.688 | 5.382 | 7.706 |
| INT3 | QuaRot | BoA | 15.73 | 26.15 | 12.97 | 19.96 | 7.145 | 12.25 | 5.874 | 8.268 | 5.202 | 7.436 |
| INT3 | QuaRot | TurboBoA | 15.49 | 26.09 | 12.54 | 19.43 | 7.116 | 12.23 | 5.850 | 8.248 | 5.185 | 7.422 |
| INT2 | OmniQuant† | RTN | - | - | - | - | - | - | 21.85 | 39.34 | 12.92 | 19.99 |
| INT2 | DuQuant | RTN | 9.3e3 | 1.6e4 | 770.9 | 905.7 | 2.6e4 | 1.8e5 | 46.27 | 69.02 | 10.40 | 15.35 |
| INT2 | SpinQuant | RTN | 68.80 | 144.1 | 33.91 | 73.09 | 21.52 | 44.30 | 16.95 | 29.21 | 9.742 | 16.25 |
| INT2 | SpinQuant | GPTQ | 48.64 | 127.1 | 34.65 | 92.42 | 15.86 | 39.11 | 15.43 | 30.30 | 9.652 | 19.35 |
| INT2 | QuaRot | RTN | 2.6e5 | 2.5e5 | 2.3e4 | 1.1e4 | 3.5e5 | 3.6e5 | 1.1e4 | 1.1e4 | 7.9e3 | 6.2e3 |
| INT2 | QuaRot | GPTQ | 54.28 | 118.6 | 52.18 | 128.8 | 18.28 | 48.31 | 22.05 | 41.92 | 9.593 | 19.47 |
| INT2 | QuaRot | BoA | 40.86 | 107.9 | 33.40 | 79.21 | 15.24 | 36.82 | 10.42 | 19.17 | 8.237 | 14.66 |
| INT2 | QuaRot | TurboBoA | 33.33 | 85.55 | 24.10 | 54.20 | 13.54 | 32.99 | 9.108 | 16.64 | 7.337 | 13.04 |

(b) 零样本准确率 (↑)

| 精度 | 变换 | 量化器 | Llama3.2-1B | Llama3.2-3B | Llama3-8B | Llama2-7B | Llama2-13B |
|---|---|---|---|---|---|---|---|
| FP16 | Baseline | | 56.82 | 63.01 | 70.34 | 67.28 | 69.83 |
| INT3 | OmniQuant† | RTN | - | - | - | 60.25 | 65.44 |
| INT3 | DuQuant | RTN | 31.12 | 54.59 | 52.42 | 63.24 | 67.04 |
| INT3 | SpinQuant | RTN | 48.65 | 56.69 | 64.32 | 60.40 | 65.32 |
| INT3 | SpinQuant | GPTQ | 51.33 | 59.39 | 67.05 | 64.34 | 67.62 |
| INT3 | QuaRot | RTN | 38.05 | 35.99 | 42.80 | 31.71 | 36.86 |
| INT3 | QuaRot | GPTQ | 51.13 | 57.89 | 66.67 | 63.72 | 67.79 |
| INT3 | QuaRot | BoA | 52.46 | 60.31 | 68.09 | 64.44 | 68.55 |
| INT3 | QuaRot | TurboBoA | 53.32 | 61.26 | 68.57 | 65.21 | 69.07 |
| INT2 | OmniQuant† | RTN | - | - | - | 37.92 | 44.14 |
| INT2 | DuQuant | RTN | 30.42 | 30.56 | 30.69 | 32.30 | 45.85 |
| INT2 | SpinQuant | RTN | 35.97 | 37.94 | 42.25 | 38.95 | 47.41 |
| INT2 | SpinQuant | GPTQ | 36.50 | 39.71 | 46.78 | 43.03 | 49.50 |
| INT2 | QuaRot | RTN | 31.04 | 31.85 | 30.71 | 30.27 | 29.91 |
| INT2 | QuaRot | GPTQ | 36.43 | 39.17 | 45.02 | 38.98 | 49.51 |
| INT2 | QuaRot | BoA | 38.67 | 43.86 | 50.29 | 51.00 | 56.92 |
| INT2 | QuaRot | TurboBoA | 40.31 | 45.85 | 52.59 | 53.27 | 59.69 |

结果解读：BoA 与 TurboBoA 优于其他方法，原因是二者在权重量化时显式考虑了注意力模块内的跨层依赖；而 OmniQuant、SpinQuant-RTN、SpinQuant-GPTQ 只在学习变换矩阵时考虑跨层依赖，量化权重时仍用朴素的就近取整或逐层目标的 GPTQ，没能捕获这种依赖。TurboBoA 始终最好，例如 Llama3.2-1B 的 2 比特量化，Wiki2 PPL 从 BoA 的 40.86 降到 33.33。零样本上，各模型规模下 TurboBoA 比其他方法至少高 2 个百分点。3 比特下 TurboBoA 几乎保住了 FP 性能，如 Llama2-13B 上达到 69.07%，接近 FP 基线的 69.83%。

**权重+激活量化**：沿用前人设置，对所有线性层的输入激活与 KV cache 用 Min-Max 量化器，量化参数按 token 动态计算。离群值抑制方面，把 GPTQ、BoA、TurboBoA 分别与 SpinQuant 或 OSTQuant 结合。与依赖固定 Hadamard 矩阵的 QuaRot 不同，SpinQuant、OSTQuant 在训练中显式考虑激活量化的影响来优化旋转矩阵。

表 5：变换后的 Llama2 与 Llama3 模型上的权重+激活量化性能

(a) PPL (↓)

| 精度 | 变换 | 量化器 | Llama3.2-1B Wiki2 | C4 | Llama3.2-3B Wiki2 | C4 | Llama3-8B Wiki2 | C4 | Llama2-7B Wiki2 | C4 | Llama2-13B Wiki2 | C4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | Baseline | | 13.16 | 21.31 | 11.05 | 16.49 | 6.139 | 9.444 | 5.473 | 7.266 | 4.885 | 6.730 |
| W2A4KV16 | OmniQuant† | RTN | - | - | - | - | - | - | 2.3e3 | 3.2e3 | 2.8e3 | 4.4e3 |
| W2A4KV16 | DuQuant | RTN | 1.0e4 | 1.5e4 | 1.2e3 | 1.6e3 | 4.4e4 | 2.5e5 | 375.0 | 514.3 | 13.25 | 20.12 |
| W2A4KV16 | SpinQuant | GPTQ | 104.4 | 235.3 | 68.74 | 173.7 | 26.35 | 76.71 | 24.19 | 49.21 | 13.61 | 28.30 |
| W2A4KV16 | SpinQuant | BoA | 59.95 | 136.5 | 34.24 | 110.0 | 17.31 | 48.04 | 11.27 | 19.86 | 8.652 | 15.33 |
| W2A4KV16 | SpinQuant | TurboBoA | 49.74 | 132.0 | 27.01 | 92.01 | 15.43 | 37.68 | 9.905 | 17.52 | 7.862 | 13.64 |
| W2A4KV16 | OSTQuant | GPTQ | 71.49 | 154.6 | 51.60 | 145.6 | 21.73 | 60.39 | 23.55 | 47.79 | 10.73 | 22.21 |
| W2A4KV16 | OSTQuant | BoA | 44.90 | 107.7 | 29.90 | 74.04 | 15.16 | 37.49 | 10.07 | 18.22 | 7.894 | 13.96 |
| W2A4KV16 | OSTQuant | TurboBoA | 36.43 | 87.93 | 22.68 | 63.75 | 13.98 | 35.61 | 9.040 | 15.77 | 7.316 | 12.78 |
| W2A4KV4 | OmniQuant† | RTN | - | - | - | - | - | - | 1.0e5 | 1.9e5 | 3.8e3 | 5.4e3 |
| W2A4KV4 | DuQuant | RTN | 8.5e3 | 1.5e4 | 1.7e3 | 2.5e3 | 4.1e4 | 2.5e5 | 465.9 | 753.3 | 16.35 | 24.83 |
| W2A4KV4 | SpinQuant | GPTQ | 143.8 | 330.0 | 65.09 | 194.6 | 29.57 | 83.07 | 24.29 | 49.45 | 15.54 | 38.13 |
| W2A4KV4 | SpinQuant | BoA | 77.05 | 167.0 | 37.12 | 120.0 | 18.23 | 48.52 | 11.80 | 20.97 | 8.974 | 15.96 |
| W2A4KV4 | SpinQuant | TurboBoA | 63.07 | 142.1 | 28.18 | 92.58 | 16.43 | 41.71 | 10.43 | 18.95 | 8.195 | 14.51 |
| W2A4KV4 | OSTQuant | GPTQ | 80.61 | 206.1 | 60.37 | 214.6 | 23.87 | 68.52 | 21.53 | 42.89 | 11.32 | 22.47 |
| W2A4KV4 | OSTQuant | BoA | 57.27 | 141.3 | 31.74 | 84.68 | 16.05 | 39.93 | 10.19 | 18.37 | 8.073 | 14.51 |
| W2A4KV4 | OSTQuant | TurboBoA | 46.10 | 111.7 | 24.53 | 72.72 | 14.51 | 38.12 | 9.142 | 16.59 | 7.508 | 13.25 |

(b) 零样本准确率 (↑)

| 精度 | 变换 | 量化器 | Llama3.2-1B | Llama3.2-3B | Llama3-8B | Llama2-7B | Llama2-13B |
|---|---|---|---|---|---|---|---|
| FP16 | Baseline | | 56.82 | 63.01 | 70.34 | 67.28 | 69.83 |
| W2A4KV16 | OmniQuant† | RTN | - | - | - | 30.63 | 30.19 |
| W2A4KV16 | DuQuant | RTN | 30.58 | 30.47 | 30.77 | 30.45 | 41.72 |
| W2A4KV16 | SpinQuant | GPTQ | 34.03 | 33.59 | 39.29 | 36.83 | 42.91 |
| W2A4KV16 | SpinQuant | BoA | 36.56 | 39.56 | 44.53 | 48.25 | 54.35 |
| W2A4KV16 | SpinQuant | TurboBoA | 38.28 | 42.52 | 49.22 | 50.54 | 56.84 |
| W2A4KV16 | OSTQuant | GPTQ | 35.28 | 35.42 | 40.92 | 38.59 | 45.08 |
| W2A4KV16 | OSTQuant | BoA | 37.87 | 42.71 | 47.79 | 50.16 | 55.40 |
| W2A4KV16 | OSTQuant | TurboBoA | 39.47 | 45.80 | 50.49 | 52.14 | 58.77 |
| W2A4KV4 | OmniQuant† | RTN | - | - | - | 30.29 | 29.78 |
| W2A4KV4 | DuQuant | RTN | 31.00 | 30.63 | 30.16 | 30.61 | 39.55 |
| W2A4KV4 | SpinQuant | GPTQ | 33.59 | 33.31 | 37.26 | 37.54 | 40.02 |
| W2A4KV4 | SpinQuant | BoA | 36.13 | 39.53 | 45.02 | 47.14 | 52.50 |
| W2A4KV4 | SpinQuant | TurboBoA | 37.28 | 42.44 | 47.75 | 49.89 | 55.86 |
| W2A4KV4 | OSTQuant | GPTQ | 33.90 | 35.32 | 41.70 | 36.82 | 46.54 |
| W2A4KV4 | OSTQuant | BoA | 36.82 | 41.87 | 46.04 | 49.22 | 55.78 |
| W2A4KV4 | OSTQuant | TurboBoA | 39.35 | 44.08 | 49.78 | 51.44 | 58.23 |

结果解读：在 W2A4KV4 与 W2A4KV16 两种配置、所有模型规模上，TurboBoA 都稳定优于 BoA 和其他基线。例如 SpinQuant + W2A4KV4 在 Llama3.2-1B 上，TurboBoA 把 Wiki2 PPL 从 BoA 的 77.05 降到 63.07；OSTQuant + W2A4KV16 在 Llama3.2-3B 上，C4 PPL 从 74.04 降到 63.75，而 GPTQ 与 DuQuant 的 PPL 高得多。Llama3-8B、Llama2-13B 等更大模型上同样有收益，体现了可扩展性。零样本上，Llama3-8B 在 W2A4KV16 下 TurboBoA + SpinQuant 达到 49.22%，比 BoA 高 5 个百分点；Llama2-13B 在 W2A4KV4 下 TurboBoA + SpinQuant 为 55.86%，较 BoA 绝对提升超过 3 个百分点，较 GPTQ 超过 15 个百分点。这表明 TurboBoA 不仅加速量化，在权重+激活量化上也达到 SOTA。

## 5 结论

TurboBoA 是一个无需反向传播的 PTQ 算法，针对 BoA 在效率和精度上的关键瓶颈：同时量化多个 out-channel 显著减少串行操作，量化过程加速三倍以上；把误差补偿扩展到前面已量化层的误差，并自适应确定量化网格、再用 CD 精修，有效缓解了误差累积和网格错位，这在低比特下可能至关重要。实验表明 TurboBoA 在明显快于 BoA 的同时精度更优，与基于变换的离群值抑制方法结合后，在仅权重和权重+激活量化上都刷新了 SOTA。作者认为它为 LLM 在资源受限硬件上更广泛的部署提供了计算效率与模型保真度之间的实用平衡。

## 参考文献

原文第 11-12 页列出参考文献（QuaRot、SpinQuant、OSTQuant、DuQuant、OmniQuant、GPTQ/OPTQ、GPTAQ、BoA、BRECQ、AdaRound 以及各评测数据集等），此处不再复述。

## 附录 A　LLM 的使用声明

作者说明，LLM 只用于辅助论文写作（改语法、润色措辞、提高可读性），没有用于研究想法、方法设计、实验、结果分析或结论。

## 附录 B　基于变换的 PTQ 方法

变换类方法通过缩放、旋转、置换等变换压制权重或激活中的离群值，常在量化前用来提升模型的量化鲁棒性。记变换矩阵为 $`\mathbf{T}`$ ，一层中的变换可写成：

```math
\mathbf{W}\mathbf{X}=(\mathbf{W}\mathbf{T})(\mathbf{T}^{-1}\mathbf{X}) \quad (10)
```

这类方法的核心是构造一个"好"的 $`\mathbf{T}`$ ，使 $`\mathbf{W}\mathbf{T}`$ 与 $`\mathbf{T}^{-1}\mathbf{X}`$ 更易量化。各方法构造 $`\mathbf{T}`$ 的策略不同，有的用轻量的确定性变换，有的借助校准数据通过优化来学。下面概括实验里用到的几种：

- **OmniQuant**：使用对角变换 $`\mathbf{T}=\text{diag}(\mathbf{c})`$ ，处理在所有 token 上都固定出现在少数通道的激活离群值。缩放因子 $`\mathbf{c}`$ 与每层的量化参数（scale、zero-point）一起用梯度训练联合优化，学到的缩放可并入归一化层等已有组件，没有额外推理开销。测试时同时开启了可学习等价变换（LET）和可学习权重裁剪（LWC）。
- **QuaRot / SpinQuant**：使用正交（旋转）矩阵 $`\mathbf{R}`$ （ $`\mathbf{R}\mathbf{R}^T=\mathbf{R}^T\mathbf{R}=\mathbf{I}`$ ），把只出现在少数 token 上的极大激活离群值重新分散。QuaRot 用 Hadamard 矩阵，不需要训练；SpinQuant 借助校准数据学习 $`\mathbf{R}`$ 。两者在不同 Transformer 层共用同一个正交矩阵，可无缝并入已有组件，没有推理开销。
- **DuQuant**：把缩放 $`\text{diag}(\mathbf{c})`$ 、两个旋转 $`\mathbf{R}_1`$ 、 $`\mathbf{R}_2`$ 和置换 $`\mathbf{P}`$ 合成单一变换 $`\mathbf{T}=\text{diag}(\mathbf{c})\mathbf{R}_1\mathbf{P}\mathbf{R}_2`$ ，并提供无需反向传播的高效算法为每层计算参数 $`\mathbf{c},\mathbf{R}_1,\mathbf{R}_2,\mathbf{P}`$ 。与 QuaRot、SpinQuant 不同，它为不同变换块学习不同参数，会带来额外推理开销，但原作者的实测表明开销可接受。测试时开启 LWC 选项，效果更好。
- **OSTQuant**：把缩放与旋转结合， $`\mathbf{T}=\text{diag}(\mathbf{c})\mathbf{R}`$ 。另外提出"量化空间利用率"（QSUR）指标来衡量变换后数据的可量化性，并从理论上说明缩放与旋转联合使用能提高 QSUR。缩放因子与旋转矩阵通过梯度训练学得，然后融合进原推理图。

## 附录 C　多 out-channel 误差补偿的更新规则（命题 3.1 的证明）

用拉格朗日函数求解 (4) 的约束优化：

```math
\mathcal{L}(\Delta\mathbf{W},\lambda_0,\ldots,\lambda_{N-1}) = \|\mathbf{G}\Delta\mathbf{W}\mathbf{X}\|_F^2+\sum_{i=0}^{N-1}(\mathbf{e}_i^T\Delta\mathbf{W}-(\mathbf{Q}_{i,:}-\mathbf{W}_{i,:}))\lambda_i
```

```math
= \text{tr}(\mathbf{H}_{out}\Delta\mathbf{W}\mathbf{H}_{in}\Delta\mathbf{W}^T)+\sum_{i=0}^{N-1}(\mathbf{e}_i^T\Delta\mathbf{W}+\mathbf{W}_{i,:}-\mathbf{Q}_{i,:})\lambda_i
```

其中 $`\lambda_0,\ldots,\lambda_{N-1}\in\mathbb{R}^{d_{in}\times 1}`$ 是拉格朗日乘子。对 $`\mathcal{L}`$ 求导并令其为零：

```math
\frac{\partial\mathcal{L}}{\partial\Delta\mathbf{W}} = 2\mathbf{H}_{out}\Delta\mathbf{W}\mathbf{H}_{in}+\sum_{i=0}^{N-1}\mathbf{e}_i\lambda_j^T = \mathbf{0}_{d_{out}\times d_{in}} \quad (11a)
```

```math
\begin{pmatrix}(\partial\mathcal{L}/\partial\lambda_0)^T\\ \vdots\\ (\partial\mathcal{L}/\partial\lambda_{N-1})^T\end{pmatrix} = \begin{pmatrix}\mathbf{e}_0^T\Delta\mathbf{W}+\mathbf{W}_{0,:}-\mathbf{Q}_{0,:}\\ \vdots\\ \mathbf{e}_{N-1}^T\Delta\mathbf{W}+\mathbf{W}_{N-1,:}-\mathbf{Q}_{N-1,:}\end{pmatrix} = [\Delta\mathbf{W}]_{\mathcal{B},:}+(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:}) = \mathbf{0}_{N\times d_{in}} \quad (11b)
```

于是最优解满足：

```math
\Delta\mathbf{W} = -\frac{1}{2}[\mathbf{H}_{out}^{-1}]_{:,\mathcal{B}}\begin{pmatrix}\lambda_0^T\\ \vdots\\ \lambda_{N-1}^T\end{pmatrix}\mathbf{H}_{in}^{-1} \quad (12a)
```

```math
[\Delta\mathbf{W}]_{\mathcal{B},:} = -(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:}) \quad (12b)
```

两式联立得到乘子：

```math
\begin{pmatrix}\lambda_0^T\\ \vdots\\ \lambda_{N-1}^T\end{pmatrix} = 2[\mathbf{H}_{out}^{-1}]_{\mathcal{B},\mathcal{B}}^{-1}(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:})\mathbf{H}_{in} \quad (13)
```

最后把 (12a) 与 (13) 合并，就得到 (5) 的更新规则：

```math
[\Delta\mathbf{W}]_{N:,:} = -[\mathbf{H}_{out}^{-1}]_{N:,\mathcal{B}}[\mathbf{H}_{out}^{-1}]_{\mathcal{B},\mathcal{B}}^{-1}(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:})
```

```math
\overset{(a)}{=} -[\mathbf{U}_{out}^T\mathbf{U}_{out}]_{N:,\mathcal{B}}[\mathbf{U}_{out}^T\mathbf{U}_{out}]_{\mathcal{B},\mathcal{B}}^{-1}(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:})
```

```math
\overset{(b)}{=} -[\mathbf{U}_{out}^T]_{N:,\mathcal{B}}[\mathbf{U}_{out}]_{\mathcal{B},\mathcal{B}}\left([\mathbf{U}_{out}^T]_{\mathcal{B},\mathcal{B}}[\mathbf{U}_{out}]_{\mathcal{B},\mathcal{B}}\right)^{-1}(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:})
```

```math
= -[\mathbf{U}_{out}^T]_{N:,\mathcal{B}}[\mathbf{U}_{out}^T]_{\mathcal{B},\mathcal{B}}^{-1}(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:}) \quad (14)
```

其中 (a) 因为 $`\mathbf{U}_{out}=\text{Chol}(\mathbf{H}_{out}^{-1})^T`$ ，(b) 因为 $`\mathbf{U}_{out}`$ 是上三角矩阵。

## 附录 D　纳入更早 Transformer 块量化误差的更新规则（命题 3.2 的证明）

目标函数 (7) 可展开为：

```math
\|\mathbf{G}\Delta\mathbf{W}\mathbf{X}+\mathbf{G}_{:,\mathcal{B}}\mathbf{W}_{\mathcal{B},:}\Delta\mathbf{X}\|_F^2 = \|\mathbf{G}\Delta\mathbf{W}\mathbf{X}\|_F^2+2\text{tr}(\mathbf{G}_{:,\mathcal{B}}\mathbf{W}_{\mathcal{B},:}\Delta\mathbf{X}\mathbf{X}^T\Delta\mathbf{W}^T\mathbf{G}^T)+c
```

```math
= \|\mathbf{G}\Delta\mathbf{W}\mathbf{X}\|_F^2+2\text{tr}(\mathbf{G}^T\mathbf{G}_{:,\mathcal{B}}\mathbf{W}_{\mathcal{B},:}\Delta\mathbf{X}\mathbf{X}^T\Delta\mathbf{W}^T)+c
```

```math
= \|\mathbf{G}\Delta\mathbf{W}\mathbf{X}\|_F^2+2\text{tr}([\mathbf{H}_{out}]_{:,\mathcal{B}}\mathbf{W}_{\mathcal{B},:}\mathbf{R}\Delta\mathbf{W}^T)+c
```

其中 $`c=\|\mathbf{G}_{:,\mathcal{B}}\mathbf{W}_{\mathcal{B},:}\Delta\mathbf{X}\|_F^2`$ 相对 $`\Delta\mathbf{W}`$ 是常数，最后一个等号用到 $`\mathbf{H}_{out}=\mathbf{G}^T\mathbf{G}`$ 与 $`\mathbf{R}=\Delta\mathbf{X}\mathbf{X}^T`$ 。因此 (7) 等价于：

```math
\min_{\Delta\mathbf{W}} \|\mathbf{G}\Delta\mathbf{W}\mathbf{X}\|_F^2+2\text{tr}([\mathbf{H}_{out}]_{:,\mathcal{B}}\mathbf{W}_{\mathcal{B},:}\mathbf{R}\Delta\mathbf{W}^T), \quad \text{s.t. } \mathbf{e}_i^T\Delta\mathbf{W}=\mathbf{Q}_{i,:}-\mathbf{W}_{i,:}\ (i\in\mathcal{B}) \quad (15)
```

与第一层的问题 (4) 相比，目标中多了一项，其导数为：

```math
\frac{\partial}{\partial\Delta\mathbf{W}}2\text{tr}([\mathbf{H}_{out}]_{:,\mathcal{B}}\mathbf{W}_{\mathcal{B},:}\mathbf{R}\Delta\mathbf{W}^T) = 2[\mathbf{H}_{out}]_{:,\mathcal{B}}\mathbf{W}_{\mathcal{B},:}\mathbf{R} \quad (16)
```

结合 (11a)，最优解满足：

```math
\frac{\partial\mathcal{L}}{\partial\Delta\mathbf{W}} = 2\mathbf{H}_{out}\Delta\mathbf{W}\mathbf{H}_{in}+\sum_{i=0}^{N-1}\mathbf{e}_i\lambda_j^T+2[\mathbf{H}_{out}]_{:,\mathcal{B}}\mathbf{W}_{\mathcal{B},:}\mathbf{R} = \mathbf{0}_{d_{out}\times d_{in}}
```

等价于：

```math
\Delta\mathbf{W} = -\frac{1}{2}[\mathbf{H}_{out}^{-1}]_{:,\mathcal{B}}\begin{pmatrix}\lambda_0^T\\ \vdots\\ \lambda_{N-1}^T\end{pmatrix}\mathbf{H}_{in}^{-1}-\mathbf{I}_{:,\mathcal{B}}\mathbf{W}_{\mathcal{B},:}\mathbf{R}\mathbf{H}_{in}^{-1} \quad (17)
```

与 (12b) 联立：

```math
[\Delta\mathbf{W}]_{\mathcal{B},:} = -\frac{1}{2}[\mathbf{H}_{out}^{-1}]_{\mathcal{B},\mathcal{B}}\begin{pmatrix}\lambda_0^T\\ \vdots\\ \lambda_{N-1}^T\end{pmatrix}\mathbf{H}_{in}^{-1}-\mathbf{W}_{\mathcal{B},:}\mathbf{R}\mathbf{H}_{in}^{-1} = -(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:})
```

由此得到乘子：

```math
\begin{pmatrix}\lambda_0^T\\ \vdots\\ \lambda_{N-1}^T\end{pmatrix} = 2[\mathbf{H}_{out}^{-1}]_{\mathcal{B},\mathcal{B}}^{-1}(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:})\mathbf{H}_{in}-2[\mathbf{H}_{out}^{-1}]_{\mathcal{B},\mathcal{B}}^{-1}\mathbf{W}_{\mathcal{B},:}\mathbf{R} \quad (18)
```

最后合并 (17) 与 (18)，得到 (8) 的更新规则：

```math
[\Delta\mathbf{W}]_{N:,:} = -[\mathbf{H}_{out}^{-1}]_{N:,\mathcal{B}}[\mathbf{H}_{out}^{-1}]_{\mathcal{B},\mathcal{B}}^{-1}(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:})-(\mathbf{I}_{N:,\mathcal{B}}-[\mathbf{H}_{out}^{-1}]_{N:,\mathcal{B}}[\mathbf{H}_{out}^{-1}]_{\mathcal{B},\mathcal{B}}^{-1})\mathbf{W}_{\mathcal{B},:}\mathbf{R}\mathbf{H}_{in}^{-1}
```

```math
= -[\mathbf{H}_{out}^{-1}]_{N:,\mathcal{B}}[\mathbf{H}_{out}^{-1}]_{\mathcal{B},\mathcal{B}}^{-1}(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:})+[\mathbf{H}_{out}^{-1}]_{N:,\mathcal{B}}[\mathbf{H}_{out}^{-1}]_{\mathcal{B},\mathcal{B}}^{-1}\mathbf{W}_{\mathcal{B},:}\mathbf{R}\mathbf{H}_{in}^{-1}
```

```math
= -[\mathbf{U}_{out}^T]_{N:,\mathcal{B}}[\mathbf{U}_{out}^T]_{\mathcal{B},\mathcal{B}}^{-1}(\mathbf{W}_{\mathcal{B},:}-\mathbf{Q}_{\mathcal{B},:})+[\mathbf{U}_{out}^T]_{N:,\mathcal{B}}[\mathbf{U}_{out}^T]_{\mathcal{B},\mathcal{B}}^{-1}\mathbf{W}_{\mathcal{B},:}\mathbf{R}\mathbf{H}_{in}^{-1}
```

第二行去掉了 $`\mathbf{I}_{N:,\mathcal{B}}`$ （该块为零，因为 $`N:`$ 行与 $`\mathcal{B}`$ 列不相交），最后一个等号成立是由于 $`\mathbf{U}_{out}=\text{Chol}(\mathbf{H}_{out}^{-1})^T`$ （见附录 C 的 (a)(b)）。

## 附录 E　基于 CD 的注意力感知缩放精修（命题 3.3 的证明）

记 $`\mathbf{G}=[\mathbf{g}_0\ \cdots\ \mathbf{g}_{d_{out}-1}]`$ ， $`\mathbf{W}_{int}=[\mathbf{w}_{int,0}\ \cdots\ \mathbf{w}_{int,d_{out}-1}]^T`$ ，则 (9) 中的注意力重建误差可展开为：

```math
\mathcal{L}(\mathbf{s}) = \|\mathbf{G}\text{diag}(\mathbf{s})\mathbf{W}_{int}\mathbf{X}\|_F^2-2\langle\mathbf{G}\text{diag}(\mathbf{s})\mathbf{W}_{int}\mathbf{X},\mathbf{G}\mathbf{W}\widetilde{\mathbf{X}}\rangle_F+c
```

```math
= \left\|\sum_{j=0}^{d_{out}-1}s_j\mathbf{g}_j\mathbf{w}_{int,j}^T\mathbf{X}\right\|_F^2-2\sum_{j=0}^{d_{out}-1}\langle s_j\mathbf{g}_j\mathbf{w}_{int,j}^T\mathbf{X},\mathbf{G}\mathbf{W}\widetilde{\mathbf{X}}\rangle_F+c
```

```math
= \sum_{j,k=0}^{d_{out}-1}\text{tr}(\mathbf{g}_j\mathbf{w}_{int,j}^T\mathbf{X}\mathbf{X}^T\mathbf{w}_{int,k}\mathbf{g}_k^T)s_js_k-2\sum_{j=0}^{d_{out}-1}\text{tr}(\mathbf{g}_j\mathbf{w}_{int,j}^T\mathbf{X}\widetilde{\mathbf{X}}^T\mathbf{W}^T\mathbf{G}^T)s_j+c
```

其中 $`\langle\cdot,\cdot\rangle_F`$ 为 Frobenius 内积（ $`\langle\mathbf{A},\mathbf{B}\rangle_F=\text{tr}(\mathbf{A}\mathbf{B}^T)`$ ）， $`c`$ 相对缩放 $`\mathbf{s}`$ 为常数。利用 $`\mathbf{H}_{in}=\mathbf{X}\mathbf{X}^T`$ 与 $`\mathbf{X}\widetilde{\mathbf{X}}^T=\mathbf{X}(\mathbf{X}-\Delta\mathbf{X})^T=(\mathbf{H}_{in}-\mathbf{R})^T`$ ，得：

```math
\mathcal{L}(\mathbf{s}) = \sum_{j,k=0}^{d_{out}-1}\text{tr}(\mathbf{g}_j\mathbf{w}_{int,j}^T\mathbf{H}_{in}\mathbf{w}_{int,k}\mathbf{g}_k^T)s_js_k-2\sum_{j=0}^{d_{out}-1}\text{tr}(\mathbf{g}_j\mathbf{w}_{int,j}^T(\mathbf{H}_{in}-\mathbf{R})^T\mathbf{W}^T\mathbf{G}^T)s_j+c
```

```math
= \sum_{j,k=0}^{d_{out}-1}(\mathbf{w}_{int,j}^T\mathbf{H}_{in}\mathbf{w}_{int,k}\mathbf{g}_k^T\mathbf{g}_j)s_js_k-2\sum_{j=0}^{d_{out}-1}(\mathbf{w}_{int,j}^T(\mathbf{H}_{in}-\mathbf{R})^T\mathbf{W}^T\mathbf{G}^T\mathbf{g}_j)s_j+c
```

```math
= \sum_{j,k=0}^{d_{out}-1}[\mathbf{W}_{int}\mathbf{H}_{in}\mathbf{W}_{int}^T]_{j,k}[\mathbf{H}_{out}]_{k,j}\cdot s_js_k-2\sum_{j=0}^{d_{out}-1}[\mathbf{W}_{int}(\mathbf{H}_{in}-\mathbf{R})^T\mathbf{W}^T\mathbf{H}_{out}]_{j,j}\cdot s_j+c
```

最后一个等号利用 $`\mathbf{H}_{out}=\mathbf{G}^T\mathbf{G}`$ 。最小化 $`\mathcal{L}(\mathbf{s})`$ 采用 CD：每次更新一个缩放、固定其余。损失关于 $`s_j`$ 是二次的，令 $`\partial\mathcal{L}/\partial s_j=0`$ 得到更新公式：

```math
s_j^* = \frac{[\mathbf{W}_{int}(\mathbf{H}_{in}-\mathbf{R})^T\mathbf{W}^T\mathbf{H}_{out}]_{j,j}-\sum_{k\ne j}[\mathbf{W}_{int}\mathbf{H}_{in}\mathbf{W}_{int}^T]_{j,k}[\mathbf{H}_{out}]_{k,j}s_k}{[\mathbf{W}_{int}\mathbf{H}_{in}\mathbf{W}_{int}^T]_{j,j}[\mathbf{H}_{out}]_{j,j}}
```

```math
= s_j+\frac{[\mathbf{W}_{int}(\mathbf{H}_{in}-\mathbf{R})^T\mathbf{W}^T\mathbf{H}_{out}]_{j,j}-\sum_k[\mathbf{W}_{int}\mathbf{H}_{in}\mathbf{W}_{int}^T]_{j,k}[\mathbf{H}_{out}]_{k,j}s_k}{[\mathbf{W}_{int}\mathbf{H}_{in}\mathbf{W}_{int}^T]_{j,j}[\mathbf{H}_{out}]_{j,j}}
```

```math
= s_j+\frac{[\mathbf{W}_{int}(\mathbf{H}_{in}-\mathbf{R})^T\mathbf{W}^T\mathbf{H}_{out}]_{j,j}-[\mathbf{W}_{int}\mathbf{H}_{in}\mathbf{Q}^T\mathbf{H}_{out}]_{j,j}}{[\mathbf{W}_{int}\mathbf{H}_{in}\mathbf{W}_{int}^T]_{j,j}[\mathbf{H}_{out}]_{j,j}}
```

```math
= s_j+\frac{[\mathbf{W}_{int}(\mathbf{H}_{in}(\mathbf{W}-\mathbf{Q})^T-\mathbf{R}^T\mathbf{W}^T)\mathbf{H}_{out}]_{j,j}}{[\mathbf{W}_{int}\mathbf{H}_{in}\mathbf{W}_{int}^T]_{j,j}[\mathbf{H}_{out}]_{j,j}}
```

证毕。算法 2 给出 CD 缩放精修的伪代码：

**算法 2　基于坐标下降的缩放精修**。输入：FP 权重 $`\mathbf{W}`$ 、整数权重 $`\mathbf{W}_{int}`$ 、初始缩放 $`\mathbf{s}`$ 、Hessian $`\mathbf{H}_{out}`$ 与 $`\mathbf{H}_{in}`$ 、偏差相关矩阵 $`\mathbf{R}=\Delta\mathbf{X}\mathbf{X}^T`$ 。输出：精修后的缩放 $`\mathbf{s}`$ 。

1. 初始化量化权重 $`\mathbf{Q}\leftarrow\text{diag}(\mathbf{s})\mathbf{W}_{int}`$ ；
2. 对 $`\ell=0,\ldots,n_{iter}-1`$ ：对 $`j=0,\ldots,d_{out}-1`$ ，更新第 $`j`$ 个 out-channel 的缩放

```math
s_j\leftarrow s_j+\frac{[\mathbf{W}_{int}(\mathbf{H}_{in}(\mathbf{W}-\mathbf{Q})^T-\mathbf{R}^T\mathbf{W}^T)\mathbf{H}_{out}]_{j,j}}{[\mathbf{W}_{int}\mathbf{H}_{in}\mathbf{W}_{int}^T]_{j,j}[\mathbf{H}_{out}]_{j,j}}
```

3. 然后更新量化权重 $`\mathbf{Q}\leftarrow\text{diag}(\mathbf{s})\mathbf{W}_{int}`$ 。

## 附录 F　补充实验结果

这里给出因篇幅放不进正文的补充结果：(i) 不做任何变换（缩放、旋转）的仅权重量化；(ii) 与 GPTAQ 的直接对比；(iii) 更高权重位宽下的权重+激活量化；(iv) CD 迭代次数的消融。

### F.1 不做变换的仅权重量化

表 6 给出 GPTQ、BoA、TurboBoA 在不加额外变换时的仅权重量化性能。2 比特和 3 比特下 TurboBoA 都稳定优于 GPTQ 与 BoA。例如 Llama3.2-1B（INT2）上，TurboBoA 把 Wiki2 PPL 从 GPTQ 的 538.9、BoA 的 312.2 大幅降到 111.3，同时零样本准确率提高 2.5 个百分点。即使 INT3 下，TurboBoA 相对 BoA 也有明显改进，说明所提改进在没有变换类离群值抑制时依然有效。

表 6：Llama2 与 Llama3 模型上的仅权重量化性能

(a) Wiki2 PPL (↓)

| 精度 | 方法 | Llama3.2-1B | Llama3.2-3B | Llama3-8B | Llama2-7B | Llama2-13B |
|---|---|---|---|---|---|---|
| FP16 | Baseline | 13.16 | 11.05 | 6.139 | 5.473 | 4.885 |
| INT3 | RTN | 1.9e3 | 882.6 | 129.1 | 342.4 | 227.2 |
| INT3 | GPTQ | 112.0 | 46.14 | 8.226 | 6.719 | 9.790 |
| INT3 | BoA | 26.43 | 13.64 | 7.782 | 6.007 | 5.833 |
| INT3 | TurboBoA | 19.73 | 13.12 | 7.523 | 5.958 | 5.288 |
| INT2 | RTN | 6.3e4 | 2.0e4 | 6.6e4 | 7.7e3 | 5.7e3 |
| INT2 | GPTQ | 538.9 | 98.19 | 24.54 | 30.85 | 35.08 |
| INT2 | BoA | 312.2 | 54.64 | 21.70 | 12.76 | 18.33 |
| INT2 | TurboBoA | 111.3 | 33.42 | 17.83 | 9.781 | 13.09 |

(b) C4 PPL (↓)

| 精度 | 方法 | Llama3.2-1B | Llama3.2-3B | Llama3-8B | Llama2-7B | Llama2-13B |
|---|---|---|---|---|---|---|
| FP16 | Baseline | 21.31 | 16.49 | 9.444 | 7.266 | 6.730 |
| INT3 | RTN | 1.6e3 | 736.1 | 119.8 | 2.7e3 | 245.0 |
| INT3 | GPTQ | 201.2 | 150.8 | 20.05 | 92.15 | 20.17 |
| INT3 | BoA | 37.98 | 24.05 | 14.10 | 8.686 | 7.634 |
| INT3 | TurboBoA | 36.43 | 23.79 | 13.59 | 8.554 | 7.587 |
| INT2 | RTN | 4.6e4 | 1.1e4 | 8.2e4 | 8.2e3 | 4.8e3 |
| INT2 | GPTQ | 1.2e3 | 413.8 | 214.3 | 321.1 | 97.52 |
| INT2 | BoA | 571.9 | 214.0 | 92.69 | 26.42 | 28.36 |
| INT2 | TurboBoA | 313.8 | 166.6 | 81.24 | 17.66 | 19.89 |

(c) 零样本准确率 (↑)

| 精度 | 方法 | Llama3.2-1B | Llama3.2-3B | Llama3-8B | Llama2-7B | Llama2-13B |
|---|---|---|---|---|---|---|
| FP16 | Baseline | 56.82 | 63.01 | 70.34 | 67.28 | 69.83 |
| INT3 | RTN | 33.19 | 33.37 | 36.01 | 33.18 | 32.92 |
| INT3 | GPTQ | 37.44 | 39.19 | 61.72 | 58.38 | 54.84 |
| INT3 | BoA | 47.05 | 59.38 | 65.37 | 63.70 | 63.35 |
| INT3 | TurboBoA | 47.46 | 59.67 | 67.07 | 64.17 | 67.24 |
| INT2 | RTN | 31.08 | 30.99 | 32.79 | 30.19 | 30.12 |
| INT2 | GPTQ | 30.48 | 34.39 | 36.01 | 42.50 | 39.08 |
| INT2 | BoA | 31.33 | 38.53 | 42.16 | 45.81 | 45.06 |
| INT2 | TurboBoA | 33.91 | 42.03 | 44.87 | 51.41 | 47.35 |

### F.2 与 GPTAQ 的比较

为验证纳入 out-channel 间依赖的重要性，这里把 GPTAQ 与 TurboBoA 直接比较。两者都补偿来自前面层的量化误差，但对 out-channel 方向 Hessian $`\mathbf{H}_{out}`$ 的处理根本不同：GPTAQ 假设 $`\mathbf{H}_{out}=\mathbf{I}`$ ，忽略了 out-channel 间的相关；TurboBoA 则显式使用注意力感知的 $`\mathbf{H}_{out}`$ （表 1）来刻画这些依赖。

表 7 是 Llama3 模型在不加变换的 2 比特仅权重量化下的结果：所有规模上 TurboBoA 在 PPL 和零样本准确率上都稳定超过 GPTAQ，Llama-3.2-3B 上准确率高 7.7 个百分点，Llama-3-8B 上高 10.5 个百分点。说明在极低比特下，考虑通道间依赖对缓解精度下降至关重要。

表 7：Llama3 模型上的评测（INT2 量化）

| 方法 | Llama3.2-1b Wiki2 (↓) | 0-shot (↑) | Llama3.2-3b Wiki2 (↓) | 0-shot (↑) | Llama3-8b Wiki2 (↓) | 0-shot (↑) |
|---|---|---|---|---|---|---|
| GPTAQ | 200.5 | 31.73 | 47.90 | 34.31 | 19.29 | 34.36 |
| TurboBoA | 111.3 | 33.91 | 33.42 | 42.03 | 17.83 | 44.87 |

### F.3 更高位宽下的权重+激活量化

表 8 给出更高权重位宽下的权重+激活量化结果（因官方实现不支持分组查询注意力，表中不含 OmniQuant）。预期之内，在这一档位上各算法的差距缩小，因为 4 比特量化已保住大部分原始 FP 精度；尽管如此，TurboBoA 在几乎所有情形下仍带来稳定改进，说明量化没那么困难时方法依然有效。

表 8：变换后的 Llama3 模型上的权重+激活量化性能

(a) PPL (↓)

| 精度 | 变换 | 量化器 | Llama3.2-1B Wiki2 | C4 | Llama3.2-3B Wiki2 | C4 | Llama3-8B Wiki2 | C4 |
|---|---|---|---|---|---|---|---|---|
| FP16 | Baseline | | 13.16 | 21.31 | 11.05 | 16.49 | 6.139 | 9.444 |
| W4A4KV16 | DuQuant | RTN | 1.9e4 | 1.8e4 | 13.32 | 19.49 | 8.066 | 13.24 |
| W4A4KV16 | SpinQuant | GPTQ | 16.68 | 26.87 | 11.87 | 19.47 | 7.636 | 12.59 |
| W4A4KV16 | SpinQuant | BoA | 16.25 | 26.29 | 11.57 | 19.04 | 7.496 | 12.35 |
| W4A4KV16 | SpinQuant | TurboBoA | 16.09 | 26.12 | 11.55 | 19.11 | 7.474 | 12.32 |
| W4A4KV16 | OSTQuant | GPTQ | 16.02 | 25.26 | 11.88 | 18.60 | 7.349 | 12.04 |
| W4A4KV16 | OSTQuant | BoA | 15.60 | 24.81 | 11.74 | 18.45 | 7.224 | 11.82 |
| W4A4KV16 | OSTQuant | TurboBoA | 15.53 | 24.68 | 11.69 | 18.31 | 7.213 | 11.78 |
| W4A4KV4 | DuQuant | RTN | 1.7e4 | 1.4e4 | 13.84 | 20.52 | 8.402 | 13.59 |
| W4A4KV4 | SpinQuant | GPTQ | 18.31 | 29.46 | 12.24 | 20.21 | 7.869 | 12.99 |
| W4A4KV4 | SpinQuant | BoA | 17.83 | 28.65 | 11.98 | 19.84 | 7.705 | 12.75 |
| W4A4KV4 | SpinQuant | TurboBoA | 17.77 | 28.56 | 11.88 | 19.73 | 7.680 | 12.70 |
| W4A4KV4 | OSTQuant | GPTQ | 17.29 | 28.19 | 12.64 | 20.00 | 7.540 | 12.42 |
| W4A4KV4 | OSTQuant | BoA | 16.89 | 27.30 | 12.43 | 19.58 | 7.428 | 12.22 |
| W4A4KV4 | OSTQuant | TurboBoA | 16.86 | 27.10 | 12.39 | 19.45 | 7.416 | 12.20 |

(b) 零样本准确率 (↑)

| 精度 | 变换 | 量化器 | Llama3.2-1B | Llama3.2-3B | Llama3-8B |
|---|---|---|---|---|---|
| FP16 | Baseline | | 56.82 | 63.01 | 70.34 |
| W4A4KV16 | DuQuant | RTN | 30.33 | 57.93 | 63.15 |
| W4A4KV16 | SpinQuant | GPTQ | 50.89 | 58.71 | 64.79 |
| W4A4KV16 | SpinQuant | BoA | 51.76 | 59.17 | 65.31 |
| W4A4KV16 | SpinQuant | TurboBoA | 52.32 | 59.42 | 66.15 |
| W4A4KV16 | OSTQuant | GPTQ | 52.48 | 60.16 | 66.66 |
| W4A4KV16 | OSTQuant | BoA | 53.24 | 60.94 | 67.43 |
| W4A4KV16 | OSTQuant | TurboBoA | 53.67 | 61.65 | 67.88 |
| W4A4KV4 | DuQuant | RTN | 30.71 | 56.53 | 62.76 |
| W4A4KV4 | SpinQuant | GPTQ | 48.86 | 57.54 | 64.05 |
| W4A4KV4 | SpinQuant | BoA | 50.41 | 58.90 | 65.03 |
| W4A4KV4 | SpinQuant | TurboBoA | 50.73 | 58.77 | 65.64 |
| W4A4KV4 | OSTQuant | GPTQ | 50.44 | 59.34 | 65.25 |
| W4A4KV4 | OSTQuant | BoA | 50.94 | 59.66 | 66.47 |
| W4A4KV4 | OSTQuant | TurboBoA | 51.54 | 59.86 | 66.73 |

### F.4 CD 迭代次数的消融

这里考察 CD 迭代次数 $`n_{iter}`$ （算法 2）对量化质量的影响。为避免前面块的干扰，只看第一个 Transformer 块上测得的注意力重建损失 $`\|\mathbf{G}\Delta\mathbf{W}\mathbf{X}\|_F^2`$ 。表 9 表明第一次 CD 迭代几乎贡献了全部的损失下降，之后的迭代收益递减，因此端到端 PPL 在 1 次与 2 次迭代之间基本不变。为保证计算效率，所有主实验都取 1 次迭代。

表 9：CD 迭代次数消融

| 模型 | $`n_{iter}`$ | Loss (Query) | Loss (Key) | Wiki2 (↓) | C4 (↓) |
|---|---|---|---|---|---|
| Llama3.2-1B | 0 | 317.6 | 66.97 | 37.15 | 92.58 |
| Llama3.2-1B | 1 | 315.9 | 66.68 | 33.33 | 85.55 |
| Llama3.2-1B | 2 | 315.8 | 66.67 | 32.28 | 88.03 |
| Llama3.2-3B | 0 | 170.1 | 70.72 | 25.92 | 63.48 |
| Llama3.2-3B | 1 | 168.9 | 70.25 | 24.10 | 54.20 |
| Llama3.2-3B | 2 | 168.7 | 70.16 | 24.07 | 54.53 |
| Llama3-8B | 0 | 126.1 | 43.36 | 14.21 | 34.67 |
| Llama3-8B | 1 | 125.6 | 43.20 | 13.54 | 32.99 |
| Llama3-8B | 2 | 125.5 | 43.17 | 13.46 | 33.23 |

## 附录 G　GPTAQ 的伪代码

为补足正文没有篇幅放下的内容，这里给出传统 GPTAQ 的伪代码（算法 3），即 TurboBoA 在输入维度上做量化时调用的子过程。

**算法 3　GPTAQ**。输入：权重 $`\mathbf{W}`$ 、Hessian 信息 $`\mathbf{U}_{in}`$ 、偏差相关矩阵 $`\mathbf{R}=\Delta\mathbf{X}\mathbf{X}^T`$ 、缩放 $`\mathbf{s}`$ 。

1. 初始化量化权重 $`\mathbf{Q}`$ 与整数权重 $`\mathbf{W}_{int}`$ 为 $`\mathbf{0}_{d_{out}\times d_{in}}`$ ；
2. 计算 $`\mathbf{P}=\mathbf{R}\mathbf{U}_{in}^T\odot\mathbf{M}_U`$ （ $`\mathbf{M}_U`$ 为严格上三角掩码，对角线以上为 1）；
3. 对 $`j=0,\ldots,d_{in}-1`$ （逐输入通道）：
   - 量化第 $`j`$ 个输入通道： $`[\mathbf{W}_{int}]_{:,j}\leftarrow\text{clamp}(\text{diag}(\mathbf{s})^{-1}\mathbf{W}_{:,j},0,2^b-1)`$ ， $`\mathbf{Q}_{:,j}\leftarrow\text{diag}(\mathbf{s})[\mathbf{W}_{int}]_{:,j}`$ ；
   - 估计量化误差： $`\mathbf{E}_{:,j}\leftarrow(\mathbf{W}_{:,j}-\mathbf{Q}_{:,j})/[\mathbf{U}_{in}]_{j,j}`$ ；
   - 更新剩余输入通道：

```math
\mathbf{W}_{:,j:}\leftarrow\mathbf{W}_{:,j:}-\frac{\mathbf{W}_{:,j}-\mathbf{Q}_{:,j}}{[\mathbf{U}_{in}]_{j,j}}[\mathbf{U}_{in}]_{j,j:}-\mathbf{W}_{:,j}\mathbf{P}_{j,j:}
```

输出：量化权重 $`\mathbf{Q}`$ 、整数权重 $`\mathbf{W}_{int}`$ 。

