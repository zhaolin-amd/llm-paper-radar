中文翻译：NariQ: Sub-3-Bit Quantization for Long-Horizon Agentic Tasks（NariQ：面向长程智能体任务的 3 比特以下量化）

> 作者：Doyeob (Toby) Kim（Nari Labs）。原文：arXiv:2611.26157v1 [cs.LG]，2026 年 11 月 19 日，<https://arxiv.org/abs/2611.26157>。原文采用 CC BY 4.0 许可，本文为其中文翻译，版权归原作者所有。

## 摘要

长程智能体任务要求模型在 100K token 以上的上下文中跨越多步调用工具，然而许多低比特量化方法是在短网页文本上校准、并以困惑度（perplexity）来评判的。这种错位代价高昂：Qwen3.8-27B 的现有 3 bit/权重及以下量化在 AIME 等较短任务上与 BF16 持平，但在已发表的结果中，它们在长程智能体基准 DeepSWE 上最多只能解决 BF16 所解决任务数的 72%。我们提出 NariQ，一种基于网格编码（trellis-coded）的训练后量化方法，它使用 BF16 模型在智能体会话中生成的 token 进行校准。在 Qwen3.8-27B 上，NariQ 在 3.0 和 2.5 bit/权重下，于两个长程智能体基准 DeepSWE 和 Terminal Bench 以及 AIME 和 RealWorldQA 上均与 BF16 持平。我们 2.0 bit/权重的检查点则落后于这一表现。据我们所知，这是首批在长程智能体任务上与其全精度版本持平的 3 bit/权重及以下量化。我们将文件发布为 Qwen3.8-27B-NariQ-GGUF，并通过我们的 llama.cpp 分支提供推理支持：https://github.com/nari-labs/nari-llama.cpp。

## 1 引言

语言模型越来越多地被用作处理长程任务的智能体。例如，在流行的软件工程基准 DeepSWE [8] 中，单个任务平均让智能体进行约 150 次工具调用、耗时约 50 分钟，上下文中位数为 92K token。

在约 4 bit/权重附近，量化已经能够保持这类智能体性能。NVIDIA 的 Qwen3.8-27B NVFP4 版本 [16] 在 Terminal Bench [13] 上与 BF16 的差距在 1.6 分以内，并且解决的 DeepSWE 任务数不少于 BF16 [9]。

在 4 bit 以下，现有量化模型在短任务上仍然表现良好，但在长程任务上则不然。例如，Qwen3.8-27B 的 3 bit GSQ-RCO 量化 [10] 在 AIME 上与 BF16 相差不到一分（96.9% 对 97.7%）。然而在 Unsloth 报告的结果中，它完全解决的 DeepSWE 任务数仅为 BF16 的 63%（表 1）。

因此我们提出的问题是：能否把模型量化到 3 bit/权重或更少，而不丧失其长程智能体能力？答案决定了有能力的智能体能否运行在消费级 GPU 上，那里权重必须放进 8–32 GB。

仅靠更好的权重格式不太可能弥合这一差距。随机旋转使权重接近高斯分布 [1, 21]，而在高斯分布上，网格码在 2 bit 时已经处于率失真界的约 10% 以内（均方误差 0.069 对 0.063）[22]。我们转而追问：量化后的智能体必须把哪些 token 做对。许多低比特方法在短的网页文本块上校准 [5]，并以困惑度和短基准来评判，这些对智能体而言几乎说明不了什么。它们对每个校准 token 一视同仁，而智能体的质量取决于它自己写出的 token。

我们提出 NariQ，一种面向 2.0、2.5 和 3.0 bit/权重长程智能体使用的训练后量化方案。NariQ 保留标准的网格码，改变的是损失统计哪些 token、各模块分配多大位宽，以及缩放因子在什么数据上调优。它依据每个模块自身损失的估计来设定该模块的位宽，这一估计对网格码依然有信息量。它按模型预测每个 token 的可能性，把输出层分成若干带（band）分别编码，并让每个带至少保持 2 bit，以保护稀有 token。

我们评估了智能体任务、数学、视觉理解和多语言任务。NariQ 在 3.0 和 2.5 bpw 下，在我们运行的所有基准上于噪声范围内与 BF16 持平；在 2.0 bpw 下则落后于 BF16。

## 2 方法

$`B`$ bpw 的文件对每个文本模型参数使用 $`B`$ 比特，包括编码、缩放因子、标签、嵌入和输出层。为构造一个下一 token 分布与 BF16 保持接近的文件 $`\hat{\theta}`$ ，我们：(1) 以若干整数位宽量化各模块，(2) 利用梯度估计其损失，(3) 在预算内分配位宽，(4) 调优缩放因子。

我们对每个旋转后的矩阵进行网格量化 [22]，并像 YAQA [23] 那样利用输入侧和输出侧的统计量来补偿舍入误差。除非双侧舍入使留出集上经曲率加权的误差至少降低 5%，否则我们保留仅输入侧的舍入；几乎所有模块都使用双侧。NariQ 增加了四项改动；图 1 展示了它们在 3.0 bpw 下的开发序列。

第一，端到端损失只计入模型自己写出的 token。智能体轨迹包含冗长的工具输出和文件内容，它们可能在全 token 损失中占据主导。对于一条校准轨迹 $`x`$ （第 3.1 节），令 $`\mathcal{M}`$ 为 BF16 所生成 token 的下标集合。我们的目标函数为

```math
\mathcal{L}=\frac{1}{|\mathcal{M}|}\sum_{t\in\mathcal{M}}\mathrm{KL}\left(p_{\text{BF16}}(\cdot\mid x_{\lt t})\,\|\,p_{\hat{\theta}}(\cdot\mid x_{\lt t})\right).
```

（1）

两个模型接收相同的前缀 $`x_{\lt t}`$ ，包括工具输出。掩码选择的是预测目标，并不移除上下文 token。

第二，位宽按每个模块自身的损失项来分配。由于 KL 在 BF16 处取最小值，我们在其权重附近做二阶展开，并忽略各模块误差之间的相互作用，于是总损失是各模块损失项之和。取一个模块并把其权重展平为向量：BF16 下为 $`W`$ ，位宽 $`k`$ 下为 $`W_{k}=W+E_{k}`$ 。令 $`H`$ 为该模块在 BF16 处的 Hessian 块，则其在位宽 $`k`$ 下的损失项为 $`\ell_{k}=\frac{1}{2}\langle E_{k},HE_{k}\rangle`$ 。我们在一个各模块均处于某一位宽的文件上对 $`\mathcal{L}`$ 求梯度。令 $`c`$ 为该模块在此文件中的位宽， $`G`$ 为其权重梯度；在该近似下， $`G\approx HE_{c}`$ 。RCO [7] 用一阶变化来为转向另一位宽 $`k\neq c`$ 打分：

```math
\langle G,W_{k}-W_{c}\rangle\approx\langle E_{c},HE_{k}\rangle-\langle E_{c},HE_{c}\rangle.
```

（2）

第一项度量两个位宽下误差的对齐程度。它们几乎不对齐：在四个探测矩阵的留出曲率估计中，3 bit 误差与 2、4、5 bit 误差之间经曲率加权的余弦分别为 0.035、0.009 和 0.004。因此我们忽略该项。此时对任意 $`k\neq c`$ ，得分约为 $`-2\ell_{c}`$ ，而二次损失变化为 $`\ell_{k}-\ell_{c}`$ ，所以该得分漏掉了目标位宽处的损失。

NariQ 转而用该得分来估计当前损失：对 $`k\neq c`$ 取 $`\frac{1}{2}\langle G,W_{c}-W_{k}\rangle`$ 的平均，即得到 $`\ell_{c}`$ 的估计。梯度只能估计当前位宽处的 $`\ell_{c}`$ 。为预测其他位宽，我们假设模块的损失与编码误差成比例：令 $`r_{k}`$ 为网格码在位宽 $`k`$ 下实测的均方误差（每增加一比特约下降 $`4\times`$ ），则预测 $`\ell_{k}\approx\ell_{c}\,r_{k}/r_{c}`$ 。例如，某模块在 2 bit 下的损失被预测为其在 3 bit 下损失的约 3.9 倍。

把带噪声的梯度估计缩放到较远的位宽会放大其噪声。我们综合来自若干位宽分配的估计，将其缩放到共同位宽并按逆方差加权。我们取均值加两倍标准误，并施加一个很小的正下限。

令 $`\hat{\ell}_{m,k}`$ 为由此得到的模块 $`m`$ 在位宽 $`k`$ 下的预测损失。分配目标为

```math
\min_{k_{m}\in\mathcal{K}_{m}}\sum_{m}\hat{\ell}_{m,k_{m}}\quad\text{subject to}\quad C_{\mathrm{fixed}}+\sum_{m}n_{m}k_{m}\leq BN,
```

（3）

其中 $`n_{m}`$ 为模块的参数量， $`\mathcal{K}_{m}`$ 为其允许的位宽集合， $`N`$ 为文本模型的总参数量， $`C_{\mathrm{fixed}}`$ 为与位宽无关的比特数，用于缩放因子、标签以及分配之外的张量。

为每个模块选择一个位宽使其成为一个多选背包问题。我们在离散化的预算上使用动态规划，倾向于最满的可行分配。一次精确成本检查保证存储上限，但不保证全局最优。该损失估计在 1 bit 处失效：在 2.0 bpw 下，把分配器置于 1 bit 的 12 个模块提升到 2 bit，仅增加 0.021 bpw，就使 KL 降低了 7.2%，远超预测。因此每个线性层都保持在 2 bit 及以上。

第三，输出层为可能出现的 token 分配更多比特。在其 248,320 个 token 中，只有约 13% 在我们的校准轨迹中作为生成 token 出现，尽管每一行都参与 softmax。对于 BF16 概率为 $`p`$ 的 token，KL 对其 logit 的曲率为 $`p(1-p)`$ ，除最可能的那些 token 外，它都接近 $`p`$ 。因此我们按各行的平均预测概率排序，把它作为敏感度的代理，并将其分成 16 个带，每带约 15,500 行。我们对每个带以其自己的位宽编码，在分配中作为单独的模块。稀有 token 仍然需要一定精度：在我们的测试中，1 bit 的带在多数轨迹上降低了 KL，但在使用稀有 token 的轨迹（如多语言文本）上反而使其升高，所以每个带至少保持 2 bit。在 3.0 bpw 下，这些带使每次试验的平均 KL 降低 12.1%。在 2.0 bpw 下，输入嵌入也进行分带。它没有预测概率，因此其行按各 token 在输入中出现的频率排序，并且与输出带不同，其稀有 token 带可以使用 1 bit。

第四，缩放因子的调优既使用通用数据，也使用编码轨迹。在编码和位宽固定之后，我们调优每个已编码矩阵的缩放因子和每个归一化权重，以最小化 $`\mathcal{L}`$ ，数据为编码智能体轨迹和 BF16 对通用提示（数学、科学、对话、代码和长文档）的回复，权重比为 70:30。此前一个仅在编码轨迹上调优的 2.0 bpw 文件在 AIME 上得分为 77.3%，而 BF16 为 97.7%；加入通用数据后提升到 86.0%。

![图 1：开发序列，3.0 bpw](images/fig1_development_sequence.png)

图 1：3.0 bpw 下的开发序列，终点为一个较早的检查点。网格编码的智能体 KL 比 GPTQ+GSQ 低 $`3.2\times`$ ，其中标量搜索的概率在网格成本下重新舍入。后续改动使 KL 再降低 $`2.7\times`$ 。模型 token 这一步同时加入了两倍标准误的余量，因此并未单独隔离出掩码本身的作用。虚线：GSQ-RCO IQ3_XXS。

（图中数值，Agent KL from BF16 at 3.0 bpw：Scalar GPTQ+GSQ, RCO widths 0.0592；Trellis, re-rounded widths 0.0186；Sensitivity allocation, feed-weighted loss 0.0193；Model-token loss + 2-s.e. margin 0.0110；Second allocation round 0.0095；Two-sided rounding 0.0077；lm_head bands, 2-bit floor 0.0070；Scale and norm tune 0.0068。）

**格式。** 我们将文件发布为 NariQ GGUF [6]。该格式用大小为 2 的幂的随机 Hadamard 分块 [21] 旋转每个矩阵。在注意力层和 DeltaNet 层中，大多数矩阵的一侧会先经过一个带种子的置换打乱。由于每个分块的大小都是 2 的幂，该格式不需要与特定模型绑定的 Hadamard 尺寸。码本如 EXL3 [24] 那样由网格状态计算得出，因此内核在矩阵乘法内部解码编码。

## 3 在智能体任务上评估低比特文件

表 1：智能体基准，包括我们自己的评测框架，以及 Unsloth 用其自有框架报告的结果（第 3.2 节）。Solved：完全解决的 DeepSWE 任务数（共 113 个）。Score：Terminal Bench 平均测试奖励。% BF16：相对于同一框架下 BF16 的比例。粗体：各框架中最佳的量化文件。

| 文件 | bpw | DeepSWE v1.1 Solved | DeepSWE v1.1 % BF16 | Terminal Bench 2.1 Score | Terminal Bench 2.1 % BF16 |
|---|---|---|---|---|---|
| **Our harness（我们的框架）** | | | | | |
| BF16 | 16 | 44 | 100 | 62.6 | 100 |
| Ours 3.0 | 3.00 | 47 | 107 | 63.8 | 102 |
| Ours 2.5 | 2.50 | 46 | 105 | 60.2 | 96 |
| Ours 2.0 | 2.00 | 33 | 75 | 52.4 | 84 |
| **Unsloth's harness (reported)（Unsloth 的框架，已报告）** | | | | | |
| BF16 | 16 | 45.7 | 100 | 59.15 | 100 |
| Unsloth UD-IQ4_XS | 4.16 | 41.0 | 90 | 55.7 | 94 |
| Unsloth UD-Q3_K_XL | 3.80 | 42.5 | 93 | 56.7 | 96 |
| EXL3 3.00 bpw | 3.77 | 35.3 | 77 | 55.3 | 93 |
| GSQ-RCO IQ3_S | 3.50 | 40.4 | 88 | 54.9 | 93 |
| Unsloth UD-IQ3_S | 3.47 | 39.0 | 85 | 59.8 | 101 |
| GSQ-RCO IQ3_XXS | 3.00 | 29.0 | 63 | 51.2 | 87 |
| EXL3 2.20 bpw | 2.91 | 11.0 | 24 | 43.1 | 73 |
| Unsloth UD-Q2_K_XL | 2.85 | 33.0 | 72 | 53.0 | 90 |
| GSQ-RCO IQ2_S | 2.75 | 28.0 | 61 | 42.7 | 72 |
| Unsloth UD-IQ2_S | 2.50 | 24.5 | 54 | 44.6 | 75 |
| GSQ-RCO IQ2_XS | 2.50 | 19.0 | 42 | 37.8 | 64 |
| Unsloth UD-IQ2_XS | 2.27 | 14.5 | 32 | 41.0 | 69 |

（注：原文 HTML 版本中粗体标记未保留，表中未标注粗体。）

### 3.1 数据与基准

**校准与开发轨迹。** BF16 模型在开源软件任务上的智能体会话，按代码仓库划分为校准集、开发集和保留集，并移除了所有与 DeepSWE 共享的仓库。

**离线 KL 集合。** 在模型生成的 token 处，相对 BF16 的 KL，数据为留出的智能体轨迹（智能体 KL）、一个从未用于选择的保留集，以及通用和数学回复（附录 A）。

**DeepSWE v1.1** [8]，任务仓库提交 0b9fabb。一个软件工程基准，含来自 5 种语言 91 个仓库的 113 个任务。由 Claude Code 驱动模型，模型由 SGLang [31] 提供服务。智能体在开启思考、最大强度下运行，每个请求最多 65,536 个输出 token，每个任务限时 3 小时。每个任务只有一次尝试；智能体失败计为零，不重跑任何任务。我们报告 DeepSWE 得分（一个任务的新测试通过的平均比例）、解决的任务数（所有新增和已有测试均通过），以及带标准误的配对差异。

**Terminal Bench 2.1** [20]。命令行任务，每个任务有各自的测试和时间限制。我们运行 Unsloth 报告的 82 个任务，每个 3 次尝试，使用与 DeepSWE 相同的智能体和设置，以及每个任务自己的时间限制和联网权限。我们报告所有尝试上的平均测试奖励；未得到评分的试验计为零。

**AIME 2025+2026** [12]、**RealWorldQA** [27] 和 **MGSM** [17]。数学、视觉理解和多语言任务，用于衡量文件在编码之外保留了什么。思考开启，采用聊天模板的默认强度，AIME 最多 131,072 个输出 token，其余最多 32,768；在上限处被截断的回复计为错误。参照 simple-evals [15]，我们对每道 AIME 题采样 8 个回复（avg@8），每个 RealWorldQA 问题 3 个，每个 MGSM 问题 1 个。

**所有基准共用的设置。** 每个文件（包括 BF16）都使用相同的设置：262,144 token 的上下文窗口，模型卡规定的思考模式采样（温度 1.0，top-p 0.95，top-k 20），不重试。

### 3.2 基线

**智能体基准（表 1）。** 我们在自己的框架中运行 BF16 和我们的文件。对于其他量化文件，我们使用 Unsloth 为该模型发布的 DeepSWE 和 Terminal Bench 2.1 结果 [25]：其 Dynamic V3.1 GGUF、GSQ-RCO 的 GGUF [10] 以及 EXL3 文件 [24]。Unsloth 使用 mini-swe-agent [19]，且每个 DeepSWE 任务至少三次通过 [26]；我们使用 Claude Code 和一次尝试。表 1 报告每个文件相对于其自身框架下 BF16 的数值，但这种归一化并不能消除框架差异。Unsloth 的解决数为其报告的比率乘以 113，从其图表中读取，精度约为 $`\pm 0.5`$ 个任务。

**离线 KL（附录 A）。** 我们对该模型在我们预算附近发布的每个文件进行解码，来源包括 GSQ-RCO、DASLab [3]、Unsloth 和 EXL3，精确还原到 BF16，并用我们的代码打分。

## 4 结果

### 4.1 智能体基准

在 3.0 和 2.5 bpw 下，我们的文件在 DeepSWE 上与 BF16 持平（表 1）。它们解决 47 和 46 个任务，而 BF16 为 44，其 DeepSWE 得分为 84.9% 和 84.5%，BF16 为 83.0%（按任务配对， $`+1.9`$ 和 $`+1.5`$ 分，标准误 3.2 和 3.6）。在 2.0 bpw 下，我们的文件解决 33 个任务，得分 75.7%，比 BF16 低 7.3 分（标准误 3.3）。在 Unsloth 报告的结果中，每个 3.0 bpw 及以下的文件解决的任务数最多只有其 BF16 的 72%。

在 Terminal Bench 2.1 上，我们 3.0 和 2.5 bpw 的文件得分分别为我们 BF16 的 102% 和 96%，在噪声范围内与其持平（按任务配对， $`+1.2`$ 和 $`-2.4`$ 分，标准误 3.5 和 3.2），而我们 2.0 bpw 的文件得分为 84%，低 10.2 分（标准误 3.5）。已报告的 3.0 bpw 及以下文件得分为 Unsloth BF16 的 64–90%。

### 4.2 编码之外

表 2：编码之外的基准（%）。

| 文件 | AIME | RealWorldQA | MGSM |
|---|---|---|---|
| BF16 | 97.7 | 82.4 | 94.0 |
| Ours 3.0 | 98.3 | 82.4 | 93.1 |
| Ours 2.5 | 96.5 | 81.3 | 91.8 |
| Ours 2.0 | 86.0 | 80.9 | 90.6 |

通用能力得以保持（表 2）：在 AIME、RealWorldQA 和 MGSM 上，我们 3.0 bpw 的文件与 BF16 相差不到一分，2.5 bpw 的文件在 2.2 分以内。在 2.0 bpw 下，最大的下降出现在 AIME 上，为 11.7 分。

### 4.3 大小与速度

NariQ 的纯文本 GGUF（含嵌入和输出层）在 3.0、2.5 和 2.0 bpw 下分别占用 10.1、8.4 和 6.8 GB。视觉部分增加一个共享的 0.9 GB BF16 投影器；原始 55.6 GB 的 BF16 检查点包含视觉和 MTP。在这三个预算下，我们的 llama.cpp 分支在单张 RTX PRO 6000 上，对单个会话在 4K token 上下文时分别生成 89、99 和 112 token/s，在 64K 时为 71、77 和 85。

## 5 相关工作

**编码与舍入。** 低比特格式包括标量和分组编码 [5, 11]，以及向量和网格编码 [21, 4, 22]，通常在随机旋转之后应用 [1, 21]。EXL3 [24] 提供了面向本地推理的网格编码系列。GPTQ [5] 和 LDLQ [1] 利用输入 Hessian 进行舍入，YAQA [23] 加入了输出侧。我们使用 QTIP 的 bitshift 网格及计算得到的码本。

**位宽分配与恢复。** 基于敏感度的混合精度分配已有成熟做法 [29]，EvoPress [18] 和 RCO [7] 等搜索方法针对端到端损失优化位宽；GSQ-RCO [10] 发布了以此方式构建的该模型文件。可变位宽量化 [14] 学习每组的位宽，在输出层上低至约 1 bit。量化之后对缩放因子和其他连续参数进行微调是常见做法 [22, 2]。我们的分配器的不同之处在于，将端到端梯度读作每个模块自身的损失项，这对于不同位宽下误差互不相关的编码仍然有信息量。

**生成式校准数据。** FAQ [28] 用同一家族的更大模型重新生成校准数据。OnQ [30] 通过在量化学生模型自己的轨迹上蒸馏来恢复低比特推理。NariQ 则使用固定的、由 BF16 生成的工具使用轨迹，把损失限制在模型写出的位置上，并针对该目标分配比特。我们在长程智能体任务上评估所得到的文件。

## 6 局限与未来工作

虽然我们 3.0 和 2.5 bpw 的文件在我们运行的所有基准上与 BF16 持平，但在更多模型、更多智能体框架和更多智能体基准上的评估仍是未来工作。在 2.0 bpw 下，我们的文件在 DeepSWE 上落后 BF16 7.3 分，在 AIME 上落后 11.7 分，我们推测，超出缩放因子和归一化范围的训练可以将其恢复。

多 token 预测模块尚未量化，且我们的 llama.cpp 分支针对某一代 GPU（SM120）调优；其他 GPU 运行较慢，早于 Ampere 的 GPU 会回退到 CPU。我们还计划量化 KV 缓存和激活，使长上下文能放入 16 GB 的消费级 GPU，并将研究扩展到更多模型以及 3 bit 及以下的更多预算。

## 7 结论

NariQ 围绕智能体会话中模型写出的 token 来校准并分配比特。在 Qwen3.8-27B 上，其 3.0 和 2.5 bpw 的文件在长程智能体基准上与 BF16 持平。我们将文件发布为 Qwen3.8-27B-NariQ-GGUF，并通过我们的 llama.cpp 分支提供推理支持：https://github.com/nari-labs/nari-llama.cpp。

## 致谢

AI 工具协助了写作、文献检索、实现和研究分析。

## 参考文献（保留英文）

[1] J. Chee, Y. Cai, V. Kuleshov, C. De Sa. QuIP: 2-bit quantization of large language models with guarantees. NeurIPS 2023.
[2] M. Chen et al. EfficientQAT: Efficient quantization-aware training for large language models. ACL 2025, pp. 10081–10100.
[3] A. Dadgarnia, S. Tabesh, M. Nikdan, M. Helcig, E. Kurtic, M. Kleinegger, D. Alistarh. GSQ: Highly-accurate low-precision scalar quantization for LLMs via Gumbel-softmax sampling. NeurIPS 2026.
[4] V. Egiazarian et al. Extreme compression of large language models via additive quantization. ICML 2024.
[5] E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. GPTQ: Accurate post-training quantization for generative pre-trained transformers. ICLR 2023.
[6] ggml-org. llama.cpp. https://github.com/ggml-org/llama.cpp, 2026.
[7] M. Helcig, D. Alistarh. Model compression with exact budget constraints via Riemannian manifolds, 2026.
[8] W. Huang, C. Lee, L. Tng, S. Ge. DeepSWE: Measuring frontier coding agents on original, long-horizon engineering tasks, 2026. v1.1, https://github.com/datacurve-ai/deep-swe.
[9] imec aistack. Lost in optimization: Does quantization hurt coding agents? https://aistack.imec-int.com/blog/quantization, 2026.
[10] IST Austria Distributed Algorithms and Systems Lab. Qwen3.8-27B GSQ-RCO GGUFs. https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF, 2026.
[11] J. Lin et al. AWQ: Activation-aware weight quantization for LLM compression and acceleration. MLSys 2024.
[12] Mathematical Association of America. American Invitational Mathematics Examination (AIME I and II, 2025 and 2026). https://maa.org/maa-invitational-competitions/
[13] NVIDIA. Qwen3.8-27B-NVFP4. https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4, 2026.
[14] H. Ogilvy. Variable bit-width quantization: Learning per-group precision for "bigger-but-smaller" language models, 2026.
[15] OpenAI. simple-evals. https://github.com/openai/simple-evals, 2024.
[16] Qwen Team. Qwen3.8-27B. https://huggingface.co/Qwen/Qwen3.8-27B, 2026.
[17] F. Shi et al. Language models are multilingual chain-of-thought reasoners. ICLR 2023.
[18] O. Sieberling, D. Kuznedelev, E. Kurtic, D. Alistarh. EvoPress: Accurate dynamic model compression via evolutionary search. ICML 2025.
[19] SWE-agent Team. mini-swe-agent. https://github.com/SWE-agent/mini-swe-agent, 2025.
[20] The Terminal-Bench Team. Terminal-bench. https://www.tbench.ai, 2026.
[21] A. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa. QuIP#: Even better LLM quantization with Hadamard incoherence and lattice codebooks. ICML 2024a.
[22] A. Tseng, Q. Sun, D. Hou, C. De Sa. QTIP: Quantization with trellises and incoherence processing. NeurIPS 2024b.
[23] A. Tseng, Z. Sun, C. De Sa. Model-preserving adaptive rounding. ICML 2026.
[24] turboderp. ExLlamaV3. https://github.com/turboderp-org/exllamav3, 2025.
[25] Unsloth AI. Qwen3.8: How to run locally (Unsloth dynamic V3.1 GGUFs). https://unsloth.ai/docs/models/qwen3.8, 2026a.
[26] Unsloth AI. Dynamic 3.1 GGUFs. https://unsloth.ai/docs/basics/dynamic-3.0-ggufs/dynamic-3.1-ggufs, 2026b.
[27] xAI. Grok-1.5 Vision Preview. https://x.ai/news/grok-1.5v, 2024.
[28] H. Xiao et al. FAQ: Mitigating quantization error via regenerating calibration data with family-aware quantization. Findings of ACL 2026, pp. 21441–21460.
[29] Z. Yao et al. HAWQ-V3: Dyadic neural network quantization. ICML 2021.
[30] B. Zheng et al. Right on Q: Recovering reasoning under quantization via self-generated trajectories, 2026.
[31] L. Zheng et al. SGLang: Efficient execution of structured language model programs. NeurIPS 2024.

## 附录 A 相对公开发布版本的离线 KL

在表 3 中，在 2.5 和 3.0 bpw 下，每个预算组中最佳的已发布文件，在使用相同或更多比特的情况下，其 KL 在每个集合上都是我们的 $`1.7`$ – $`4.9\times`$ 。在 2.0 bpw 下，多出 0.27 bpw 的 Unsloth UD-IQ2_XS 在数学集上略微领先（0.0819 对 0.0829）；我们在其余集合上领先，其中智能体 KL 上领先 $`2.1\times`$ 。

表 3：模型写出的 token 处相对 BF16 的 KL（越低越好）。Agent 和 Reserve：留出的编码智能体会话（Reserve 从未用于任何选择）。General：数学、科学、对话、代码和长文档回复。Math：留出的数学回复。每类最佳为粗体。

| 文件 | bpw | Agent | Reserve | General | Math |
|---|---|---|---|---|---|
| Ours 2.0 | 2.00 | 0.0284 | 0.0270 | 0.0841 | 0.0829 |
| Unsloth UD-IQ1_M | 2.00 | 0.1823 | 0.2071 | 0.2931 | 0.3105 |
| Unsloth UD-IQ2_XXS | 2.14 | 0.0732 | 0.0851 | 0.1115 | 0.1024 |
| EXL3 SC_1.40 | 2.18 | 0.3135 | 0.3614 | 0.5536 | 0.5809 |
| Unsloth UD-IQ2_XS | 2.27 | 0.0593 | 0.0686 | 0.0899 | 0.0819 |
| EXL3 SC_1.60 | 2.36 | 0.2415 | 0.2813 | 0.4181 | 0.4310 |
| Ours 2.5 | 2.50 | 0.0117 | 0.0109 | 0.0360 | 0.0314 |
| GSQ-RCO IQ2_XS | 2.50 | 0.0623 | 0.0763 | 0.0928 | 0.0742 |
| Unsloth UD-IQ2_S | 2.50 | 0.0453 | 0.0527 | 0.0680 | 0.0618 |
| EXL3 SC_1.80 | 2.55 | 0.1611 | 0.1893 | 0.2830 | 0.2873 |
| EXL3 SC_2.00 | 2.73 | 0.0573 | 0.0660 | 0.1060 | 0.1012 |
| GSQ-RCO IQ2_S | 2.75 | 0.0435 | 0.0530 | 0.0613 | 0.0523 |
| Unsloth UD-Q2_K_XL (V3.1) | 2.85 | 0.0275 | 0.0318 | 0.0407 | 0.0364 |
| EXL3 SC_2.20 | 2.91 | 0.0484 | 0.0562 | 0.0836 | 0.0823 |
| Ours 3.0 | 3.00 | 0.0063 | 0.0060 | 0.0173 | 0.0148 |
| GSQ-RCO IQ3_XXS | 3.00 | 0.0276 | 0.0333 | 0.0376 | 0.0308 |
| Unsloth UD-IQ3_XXS | 3.14 | 0.0239 | 0.0279 | 0.0390 | 0.0384 |
| DASLab GSQ 3-bit | 3.24 | 0.0362 | 0.0436 | 0.0391 | 0.0283 |
