# OSCAR 中文翻译

> 中文翻译（全文，依 CC BY 4.0 许可翻译 arXiv v2；原文 https://arxiv.org/abs/2605.17757v2）

# OSCAR：面向 2-bit KV Cache 量化的离线谱协方差感知旋转

Zhongzhu Zhou\*,1,2　Donglin Zhuang\*,1,2　Jisen Li1,3　Ziyan Chen2　Shuaiwen Leon Song1　Ben Athiwaratkun1　Xiaoxia Wu†,1

1 Together AI　2 悉尼大学（University of Sydney）　3 伊利诺伊大学厄巴纳-香槟分校（UIUC）

（\*共同第一作者；†通讯作者。）

arXiv:2605.17757v2 [cs.LG]，2026 年 11 月 10 日；第 40 届神经信息处理系统大会（NeurIPS 2026）。

## 摘要

INT2 KV cache 量化对长上下文 LLM 服务很有吸引力，但要同时做到精确且实用仍然很有挑战。Hadamard 变换等与数据无关（data-oblivious）的 rotation 可以抹平通道（channel）离群值，但在 INT2 下仍会急剧退化，因为它们没有考虑下游 attention 是如何查询 cache 的。我们提出 OSCAR，一种超低比特 KV cache 量化方法：它离线估计 attention 感知的协方差目标（covariance target），并据此导出固定的 per-layer rotation 与 clipping 阈值。通过让量化基底与 attention 所消费的二阶矩结构对齐，OSCAR 在 2-bit 精度下保持了 attention 保真度。除了在 frozen-error surrogate 下的理论分析之外，我们还构建了可直接用于服务的 OSCAR 系统，其融合的（fused）Triton 写入与解码 kernel 保留了 paged KV cache 布局与 prefix caching，可集成到 SGLang 和 vLLM 等现代服务引擎中。

我们在推理与代码类 benchmark 上评估 OSCAR，覆盖五个任务、生成 trace 最长 32K token。在 Qwen3-4B-Thinking-2507 和 Qwen3-8B 上，Hadamard-only INT2 已经崩溃，而 OSCAR 将与 BF16 的精度差距分别缩小到 3.78 和 1.21 个点；在 Qwen3-32B 和 GLM-4.7（358B 参数）上，OSCAR 在多次运行的波动范围内与 BF16 持平。在最长 128K token 的 RULER-NIAH 上，OSCAR 在各上下文长度下均显著优于 QuaRot 风格的 INT2。系统层面，OSCAR 将 KV cache 内存压缩近 8×，在相同内存预算下于大 batch size 时把多请求吞吐量最多提升 7.8×，并通过削减 KV 内存流量，将 batch size 为 1 的解码相对 BF16 最多加速 3.1×。

（原文此处有 Code / Website / RotationZoo 三个链接。）

## 1 引言

长上下文推理使 key–value（KV）cache 成为大语言模型服务的主要瓶颈之一。在自回归解码过程中，cache 随上下文长度、batch size 和模型深度线性增长，并且每生成一个 token 都必须从 GPU 显存中读取已缓存的 key 和 value。因此，压缩 KV cache 是支持更大 batch size、降低内存带宽流量的直接途径 [1–8]。在各种设计点中，token-wise 的 INT2 量化提供了很有吸引力的系统权衡：它带来很大的内存缩减，同时保留规整的定宽布局，可以干净地映射到 paged attention kernel 上。

把 KV cache 激进地压缩到超低精度（例如 INT2）仍然很困难，因为 KV 激活存在严重的 channel-wise 离群值：少数通道携带很大的幅值，而其余多数通道幅值较小 [4]。在 2-bit 量化下，这些离群值会拉大量化 scale，使正常数值坍缩到一两个量化级上，从而损害 attention 质量。基于 rotation 的量化通过施加固定的正交变换（例如 Hadamard rotation）把极端值分散到各通道，得到动态范围更均匀的分布，从而缓解这一问题 [9–12]。由于正交 rotation 保持张量形状，也不需要 per-channel 路由或不规则的稀疏元数据，它天然兼容 paged KV cache 布局 [13] 与 FlashAttention 风格的 fused 解码 kernel [14–17]：每个 KV 向量在量化前被旋转到条件更好的基底，并在 attention 计算时旋转回来 [12]。

然而，与数据无关的 rotation 只是把各通道的幅值拉平，并不考虑哪些特征方向对 attention 重要。在 INT2 下只有四个量化级，这一区别至关重要：沿着被 $`Q`$ 重度查询的特征向量方向的量化误差，对 attention logit 的扰动远大于沿着很少被查询的方向的误差。由于 attention 是通过 query 内积来消费 key、通过按分数加权求和来消费 value，而不是通过原始的欧氏重构，所以 rotation 基底应当由 attention 统计量本身导出。基于这一观察，我们提出 OSCAR，一种 INT2 KV 量化器：它通过一次轻量的离线校准（calibration）估计 attention 感知的协方差目标，并用它为 key 和 value 分别构造 rotation，同时配以 per-token clipping 阈值。图 1（左）说明，Hadamard rotation 只能部分抹平原始通道尖峰，而将 attention 感知的协方差对齐与 Hadamard 混合结合起来，可以为 2-bit 量化得到平滑得多的激活分布。

![图 1：OSCAR 流水线概览。离线阶段，OSCAR 估计 attention 感知的 key/value 协方差 rotation，并展示所得 rotation 如何使 KV 激活更均匀：Hadamard 混合抹平原始尖峰，而 OSCAR rotation 则把对 attention 重要程度不同的方向分离开。在线阶段，服务路径将 sink 和 recent token 保持为 BF16，同时在 SGLang paged cache 内对历史 KV token 应用固定的 rotate–clip–INT2 路径。右侧面板总结：OSCAR 在各模型上保持了精度，同时吞吐量接近 QuaRot(INT2) 服务路径，并高于 BF16。](images/fig1.png)

本文的贡献总结如下：

- **我们指出了基于 rotation 的 INT2 KV 量化中缺失的目标。** 与数据无关的 rotation 可以抹平原始激活离群值，但 INT2 的生成质量取决于能否保住 attention logit 与按分数加权的 value 输出；因此，rotation 基底应当由下游 attention 统计量导出，而不是由原始 cache 重构误差导出。
- **我们提出 OSCAR，一个面向 2-bit KV cache 的 attention 感知校准框架。** 仅需一次离线校准，OSCAR 即可为 key 和 value 估计 query 感知与 score 感知的二阶矩目标，并将它们的特征基与 Hadamard 混合以及 bit-reversal 分组组合起来。我们在 frozen-error surrogate 目标下分析这些目标，并在 4B 到 358B 参数的模型上评估 OSCAR，在每个 KV 元素 2.28 bit 下保持了接近 BF16 的推理与代码精度。
- **我们构建了可直接用于服务的 INT2 KV cache 系统。** OSCAR 以统一的 rotated INT2 paged 布局存储历史 KV token，同时把 attention sink 和滑动的 recent 窗口保持为 BF16 [18–21]。OSCAR 集成到 SGLang 与 vLLM [22, 23] 中，自定义的 fused Triton 写入与解码 kernel 保留了 prefix caching [24]，在 100K 上下文长度下可带来最高 7.8× 的作业吞吐量提升和 3.1× 的 batch-1 解码加速。

受篇幅限制，我们在附录 C 和 D 中给出了关于本文设计如何建立在先前工作之上、又与之有何不同的完整讨论。

## 2 预备知识与动机

**Attention 与 KV cache。** 全文使用行向量记号。为简单起见，将单头 attention [25] 定义如下。给定由 $`T`$ 个隐藏状态组成的序列 $`\lbrace x_t \rbrace_{t=1}^{T}`$ ，其中 $`x_t \in \mathbb{R}^{1\times d}`$ ，以及投影权重 $`W_Q, W_K, W_V \in \mathbb{R}^{d\times d}`$ ，则 query、key、value 矩阵为 $`Q=[q_1;\dots;q_T]\in\mathbb{R}^{T\times d}`$ ， $`K=[k_1;\dots;k_T]\in\mathbb{R}^{T\times d}`$ ， $`V=[v_1;\dots;v_T]\in\mathbb{R}^{T\times d}`$ ，其中 $`d`$ 为 head 维度， $`q_t = x_t W_Q \in \mathbb{R}^{1\times d}`$ ， $`k_t = x_t W_K\in\mathbb{R}^{1\times d}`$ ， $`v_t = x_t W_V\in\mathbb{R}^{1\times d}`$ 。attention 分数矩阵为 $`S=\mathrm{softmax}_{\mathrm{row}}(QK^\top/\sqrt{d})\in\mathbb{R}^{T\times T}`$ ，attention 输出为 $`O=SV\in\mathbb{R}^{T\times d}`$ ，或等价地 $`o_i=\sum_{t=1}^{T} S_{i,t}v_t`$ 。在自回归推理中， $`K_{1:t}=[k_1;\dots;k_t]`$ 与 $`V_{1:t}=[v_1;\dots;v_t]`$ 会跨步缓存，即 KV cache。分组查询 attention（GQA）[26]、协方差推导和服务流程详见附录 A 和 B。

**量化记号。** 一个 $`b`$-bit 量化器由量化映射 $`Q^{+}:\mathbb{R}\to\mathcal{C}_b`$ 和反量化映射 $`Q^{-}:\mathcal{C}_b\to\mathbb{R}`$ 组成，其中 $`\mathcal{C}_b`$ 是含 $`2^b`$ 个可表示码字的离散集合。二者的复合给出量化–反量化映射 $`Q(x)=Q^{-}(Q^{+}(x))`$ 。对称均匀映射可写为 $`Q(x)=s\cdot\mathrm{clip}(\lfloor x/s\rceil,-\tau,\tau)`$ ，其中 $`s \gt 0`$ 为量化 scale， $`\tau`$ 为 clipping 上限。对由行向量组成的矩阵 $`X`$ ，我们逐行（row-wise）应用量化。¹ 给定正交 rotation 矩阵 $`R`$ [9]，重构的 cache 为 $`\hat K=Q(KR)R^\top`$ 与 $`\hat V=Q(VR)R^\top`$ 。

> ¹ 行方向量化用于我们的理论 surrogate；在实现中，非对称仿射 INT2 量化是对大小为 128、64 或 32 的连续通道分组，按 token 进行的（附录 A.5）。

**为什么仅做原始 cache 重构还不够。** Rotation 对 KV cache 量化之所以有效，是因为它把较大的通道值分散到动态范围更均匀的基底中 [9]。但是，Hadamard 或随机正交变换这类与数据无关的简单 rotation 往往不够：它们会平滑被缓存的张量，却无法识别哪些方向对下游 attention 最重要。标准的张量重构视角最小化 $`\|K-Q(K)\|_F^2`$ 与 $`\|V-Q(V)\|_F^2`$ ，然而 attention 并不是通过它们的欧氏重构误差来消费 $`K`$ 和 $`V`$ 的。key 通过 logit 被使用，value 通过按 attention 加权的聚合被使用。对 key $`K`$ ，下游 logit 失真为

```math
\|QK^\top - Q\hat K^\top\|_F^2 = \mathrm{tr}\left((K-\hat K)\,Q^\top Q\,(K-\hat K)^\top\right), \qquad (1)
```

它由 query 协方差 $`Q^\top Q`$ 而非单独的 $`K^\top K`$ 控制。对量化后的 value $`\hat V=Q(V)`$ ，下游输出失真为

```math
\|SV - S\hat V\|_F^2 = \mathrm{tr}\left((V-\hat V)^\top S^\top S\,(V-\hat V)\right), \qquad (2)
```

它取决于 attention 分数如何对 value 各行加权。因此，如果目标是降低经验 attention 失真而不是原始 cache 重构误差，那么 rotation 应当根据 attention 计算本身所诱导的目标协方差来估计。

图 2 展示了 Qwen3-4B-Thinking-2507 全部 36 层上的这一差距。Naive INT2、Hadamard-only rotation 以及单独的 clipping 仍然会留下相当大的 attention-score KL 散度与 block-output MSE。相比之下，在量化前根据 attention 诱导的目标协方差校准 rotation，可在全部四个阶段上持续降低失真。附录 A.4 给出了每个 rotation 因子的具体数值演示。

## 3 算法设计：离线校准与理论依据

该方法分为两个阶段：离线校准阶段，估计目标协方差、构造 per-layer rotation 矩阵并设定 per-token clipping 阈值；在线服务阶段，在混合精度的 paged cache 布局内应用这些固定变换。所有目标协方差与 rotation 都是仅一次地，从一小批校准集的 post-RoPE 激活中离线估计得到的。

![图 2：量化误差。OSCAR 在每个阶段都限制了误差（Qwen3-4B-Thinking-2507，AIME）。(a) 量化后 K 和 V cache 的 MSE（key 为实线，value 为虚线）。(b) FP16 与量化后 attention 分数分布之间的 $`\mathrm{KL}(p_{\mathrm{FP16}}\,\|\,p_q)`$ 。(c) attention block 输出（post-$`W_O`$ ）处的 MSE。(d) 跨层传播的隐藏状态 MSE。各曲线比较了 naive INT2、Hadamard-only 预处理、clip-only 离群值控制以及完整的 OSCAR。](images/fig2.png)

**Query 感知的 key 目标协方差。** 对 query 行 $`q`$ ，attention 感知的 key 目标协方差为式 (1) 中引入的 $`Q^\top Q`$ ，其经验估计量为 $`C_Q=\frac{1}{N}\sum_{n=1}^{N} q_n^\top q_n`$ ；我们按附录 A.2 做特征分解 $`C_Q=U_Q\Lambda_Q U_Q^\top`$ ，并定义 rotation 为 $`R_k:=U_Q`$ 。

**Score 感知的 value 目标协方差。** 对 attention 矩阵 $`S=\mathrm{softmax}_{\mathrm{row}}(QK^\top/\sqrt{d})`$ ，我们启发式地依据式 (2) 定义目标协方差： $`C_S=\frac{1}{N}V^\top S^\top S V`$ 。然后按附录 A.2 计算特征分解 $`C_S=U_S\Lambda_S U_S^\top`$ ，并定义原始 rotation 为 $`R_v:=U_S`$ 。

**OSCAR rotation。** 遵循基于 rotation 的低比特量化方法 [9, 27]，我们将基础 rotation 与 Hadamard 变换 $`H_{\mathrm{Had}}`$ （附录 A.1）和 bit-reversal 置换 $`P_{\mathrm{br}}`$ 组合，形成 key 和 value 的最终 rotation：

```math
R_K = U_Q H_{\mathrm{Had}} P_{\mathrm{br}}, \qquad R_V = U_S H_{\mathrm{Had}} P_{\mathrm{br}}. \qquad (3)
```

这里 $`R_k`$ 与 $`R_v`$ 是协方差特征基， $`H_{\mathrm{Had}}`$ 把通道离群值能量重新分配到各坐标上， $`P_{\mathrm{br}}`$ [28, 29] 对通道施加确定性的 bit-reversal 置换，以平衡各量化分组（直观演示见附录 A.4，置换消融见附录 E.4）。

**Scale 确定与 per-token clipping。** 我们的量化后端遵循标准的训练后量化（PTQ）实践。对 key 和 value 都使用带 scale 与 zero point 的仿射非对称 INT2 量化，并配合基于百分位的 clipping 来控制离群值。这些机制在低比特激活与 KV cache 量化流水线中很常见 [20, 4, 30, 31]，技术细节见附录 A.5。

**在 frozen 对角残差 surrogate 下目标的最优性。** 下面我们证明，在 frozen 对角残差 surrogate 下，目标协方差 $`C_Q=\frac{1}{N}\sum_{n=1}^{N} q_n^\top q_n`$ 与 $`C_S=\frac{1}{N}V^\top S^\top S V`$ 能最小化 surrogate attention 失真。证明、用于长校准序列上 $`C_S`$ 的流式 score 加权估计量，以及验证实际部署的量化残差在真实激活上强对角占优的经验检查（key 的对角能量占 98.4%，value 的占 95.5%），见附录 A.6–A.8。

**定理 1（frozen 对角残差 surrogate 下的最优基础 rotation）。** 考虑 key 与 value 基础 rotation 的 frozen-error surrogate 目标：

```math
\tilde{\mathcal{L}}_K(R_k)=\mathrm{tr}(R_k^\top C_Q R_k E_K),\quad R_k^\top R_k=I_d
```

与

```math
\tilde{\mathcal{L}}_V(R_v)=\mathrm{tr}(R_v^\top C_S R_v E_V),\quad R_v^\top R_v=I_d,
```

其中 $`C_Q=U_Q\Lambda_Q U_Q^\top`$ 与 $`C_S=U_S\Lambda_S U_S^\top`$ 的特征值按非递增顺序排列，frozen 残差二阶矩为固定的对角矩阵 $`E_K=\mathrm{diag}(\mu_1,\dots,\mu_d)`$ （ $`\mu_1\le\cdots\le\mu_d`$ ）与 $`E_V=\mathrm{diag}(\eta_1,\dots,\eta_d)`$ （ $`\eta_1\le\cdots\le\eta_d`$ ）。则 $`R_k=U_Q`$ 与 $`R_v=U_S`$ 分别在所有正交 rotation 上最小化 $`\tilde{\mathcal{L}}_K(R_k)`$ 与 $`\tilde{\mathcal{L}}_V(R_v)`$ 。

## 4 系统设计：2-bit KV Cache 的在线服务

**KV cache 布局。** 我们将 OSCAR 集成到 SGLang [24] 服务栈中，作为一种 INT2 KV cache 模式，并与 paged-attention [13] 完全兼容。实现中保留了两个较短的高精度窗口：前 $`S_0`$ 个 token（其行为类似 attention sink）以及当前位置之前最近的 $`W`$ 个 token。中间的其余上下文在固定的 OSCAR rotation 之后以 INT2 存储。因此，在解码位置 $`t`$ ，逻辑 cache 由以下三段组成：

```math
\underbrace{[1,S_0]}_{\text{bf16 sink}} \;\Vert\; \underbrace{[S_0+1,\,t-W]}_{\text{int2 history}} \;\Vert\; \underbrace{[t-W+1,\,t]}_{\text{bf16 recent}}
```

**KV cache 更新。** 在 prefill 期间，运行时通过一个完全 fused 的 Triton kernel [32] 写入 cache 行。对于 BF16 行为 $`k_t, v_t`$ 、per-token clipping 阈值为 $`\tau_t^{(K)}, \tau_t^{(V)}`$ 的 token，存储的 INT2 码为

```math
k_t^{+} = Q_2^{+}\left(\mathrm{clip}(k_t R_K,\ \tau_t^{(K)})\right), \qquad v_t^{+} = Q_2^{+}\left(\mathrm{clip}(v_t R_V,\ \tau_t^{(V)})\right),
```

每个字节打包四个 2-bit 值。

新的解码 token 先以 $`k_t R_K`$ 与 $`v_t R_V`$ 的形式写入 recent 窗口。随着解码推进，最旧的 recent token 通过一个应用相同 clip–quantize 操作的 fused Triton kernel 被降级到 INT2 中间区域。OSCAR 还通过离线将 $`R_V`$ 与 $`R_V^\top`$ 折叠进投影权重 $`W_V`$ 和 $`W_O`$ ，消除了运行时的 value rotation 开销。

**解码 attention kernel。** 解码时，OSCAR 在 GPU 上把每个请求的 cache 索引划分为 BF16（sink + recent）与 INT2 两段。INT2 kernel 解包字节，应用存储的 scale/zero 参数，并以浮点累加。现有的解码 attention kernel 通常由两次 kernel launch 组成 [33]：第一次沿序列维度对 KV cache 分段做并行处理；第二次用 online softmax [14] 合并各段的部分 attention 结果。OSCAR 为 BF16 KV cache attention 额外引入了一个 kernel，然后复用第二个合并 kernel，顺带完成高精度部分结果的合并。由于 BF16（sink + recent）段的元素数量比 INT2 段少几个数量级，这一开销可以忽略。

## 5 实验

### 5.1 实验设置

**模型与 benchmark。** 我们在四种模型配置上评估 OSCAR：Qwen3-4B-Thinking-2507、Qwen3-8B、Qwen3-32B 和 GLM-4.7-FP8 [34, 35]。这些模型涵盖了一个紧凑的推理模型、中等规模稠密模型以及一个 358B 的 MoE 模型，从而在不同规模和 INT2 敏感度区间上测试 OSCAR。我们在五个推理与代码 benchmark 上评估精度：AIME25 [36]、GPQA-Diamond [37]、HumanEval [38]、LiveCodeBench v6 [39] 和 MATH500 [40, 41]。我们还使用 RULER [42] 评估长上下文检索，以测试长序列鲁棒性。其中 RULER-NIAH 是最干净的压力测试：答案显式出现在 prompt 中，主要问题在于量化后的历史 token 能否在长上下文中被 attend 到。

表 1：32K 生成长度下的 AIME25。

| 方法 | BPE | Qwen3-8B | Qwen3-32B |
|---|---|---|---|
| Original BF16 | 16.00 | 66.00±7.33 | 72.59±7.41 |
| KIVI-KV2 [20] | 2.25 | 52.33±9.00 | 57.41±9.26 |
| KIVI-KV2\* [20] | 2.26 | 57.67±9.00 | 59.05±12.38 |
| Kitty [6] | 2.39 | 59.67±10.33 | 69.26±9.26 |
| OSCAR | 2.38 | 66.67±3.33 | 74.00±5.48 |

> 译注：表 1 中 OSCAR 的 BPE 为 2.38，而表 2 及正文其他位置为 2.28（Qwen3-8B 用 G=64 时脚注 2 称为 2.53）；表 1 的 BF16 AIME25（Qwen3-8B 66.00、Qwen3-32B 72.59）也与表 2 的 BF16（70.00、68.67）不一致，原文未说明原因（可能是 Group A 方法沿用了各自论文报告的数值）。

**硬件与框架。** Qwen3-4B-Thinking 与 Qwen3-8B 部署在单张 NVIDIA H100（80 GB）上；Qwen3-32B 与 GLM-4.7-FP8 分别部署在 2×H100 与 8×H100 上，使用 tensor parallelism。所有系统级实验均使用我们的 SGLang [24] 实现。

**生成协议与校准。** 对 Qwen3 系列（GLM-4.7），我们使用 temperature $`T=0.6`$ （ $`T=1.0`$ ）、top-p=0.95、top-k=20，并在推理 benchmark 上开启 thinking 模式。除非另有说明，每个 Qwen 配置运行 5 个独立 seed，GLM-4.7-FP8 运行 3 次；报告均值 ± 标准差。所有精度评估的最大生成长度均为 32768 个 token，并在 SGLang 内端到端运行，与我们的系统测量使用相同的执行路径。OSCAR 的全部参数都从一小批 MMLU/GPQA 风格的校准集中一次性估计得到。对每个模型，我们运行一次校准，导出 per-layer 的 Q、K、V 激活（8878 个 token × 层数），据此计算 key/value rotation 以及由校准得出的 clipping 比例，然后在所有 benchmark 上复用同一组参数。不使用任何针对特定任务的校准。

表 2：四种模型配置、五个 benchmark 上的 INT2 KV cache 量化方法对比。各项为 5 个 seed 上的 $`\mu \pm \sigma`$ ，GLM-4.7-FP8 为 3 次运行\*。BPE 表示 128K 上下文长度下每个 KV 元素的有效比特数；"no MP" 表示关闭混合精度；"Drop" 为平均列相对 BF16 上界的差距，越小越好。

| 模型 | 方法 | BPE | GPQA | HumanE | LCB v6 | AIME25 | MATH500 | Mean | Drop |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B-Thinking-2507 | BF16 | 16.00 | 67.27±1.80 | 94.05±0.54 | 48.66±2.20 | 74.67±1.83 | 93.55±0.33 | 75.64 | – |
| | Saw-INT4 [12] | 4.25 | 66.37±2.19 | 89.78±0.80 | 46.20±1.94 | 70.00±4.08 | 93.19±0.51 | 73.11 | -2.53 |
| | TurboQuant (no MP) [44] | 3.25 | 41.41 | 31.83 | 0.58 | 16.67 | 68.20 | 31.74 | -43.90 |
| | QuaRot-INT2 [9] | 2.25 | 0.34±0.48 | 0.98±0.10 | 0.00±0.00 | 0.00±0.00 | 5.67±0.19 | 1.40 | -74.24 |
| | Naive INT2 | 2.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -75.64 |
| | OSCAR (ours) | 2.28 | 64.95±1.16 | 92.24±1.02 | 45.38±1.97 | 64.00±3.65 | 92.75±0.39 | 71.86 | -3.78 |
| Qwen3-8B | BF16 | 16.00 | 56.67±2.30 | 85.95±1.01 | 49.01±2.13 | 70.00±3.33 | 92.59±0.62 | 70.84 | – |
| | Saw-INT4 [12] | 4.25 | 54.85±3.17 | 86.44±0.42 | 47.95±2.15 | 68.00±2.98 | 92.63±0.27 | 69.97 | -0.87 |
| | TurboQuant (no MP) [44] | 3.25 | 55.05 | 74.63 | 21.05 | 46.67 | 87.00 | 56.88 | -13.96 |
| | QuaRot-INT2 [9] | 2.25 | 14.98±0.63 | 9.80±0.76 | 0.58±0.58 | 2.22±1.57 | 23.13±1.88 | 10.14 | -60.70 |
| | Naive INT2 | 2.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -70.84 |
| | OSCAR (ours) | 2.28 | 55.05±1.47 | 87.88±0.44 | 46.32±1.91 | 66.67±3.33 | 92.22±0.83 | 69.63 | -1.21 |
| Qwen3-32B | BF16 | 16.00 | 58.49±1.21 | 91.19±1.11 | 59.06±1.80 | 68.67±5.58 | 93.55±0.41 | 74.19 | – |
| | Saw-INT4 [12] | 4.25 | 59.29±0.76 | 90.85±0.47 | 56.02±2.41 | 72.67±4.90 | 93.31±0.10 | 74.43 | +0.24 |
| | TurboQuant (no MP) [44] | 3.25 | 58.69 | 88.41 | 55.56 | 66.67 | 90.60 | 71.99 | -2.20 |
| | QuaRot-INT2 [9] | 2.25 | 19.70±1.09 | 1.83±0.33 | 0.39±0.55 | 0.00±0.00 | 17.60±1.66 | 7.90 | -66.29 |
| | Naive INT2 | 2.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -74.19 |
| | OSCAR (ours) | 2.28 | 60.40±3.47 | 90.12±0.71 | 53.57±0.67 | 74.00±5.48 | 92.75±0.46 | 74.17 | -0.02 |
| GLM-4.7-FP8, 358B | BF16 | 16.00 | 73.23±1.33 | 91.46±0.65 | 49.12±0.59 | 80.00±3.33 | 95.66±0.61 | 77.89 | – |
| | Saw-INT4 [12] | 4.25 | 73.74±1.01 | 91.30±0.92 | 50.49±1.47 | 78.89±1.92 | 95.32±0.12 | 77.95 | +0.06 |
| | TurboQuant (no MP) [44] | 3.25 | 66.67 | 90.24 | 58.48 | 80.00 | 95.39 | 78.15 | +0.26 |
| | QuaRot-INT2 [9] | 2.25 | 68.01±3.79 | 89.87±1.78 | 48.54±4.79 | 78.89±1.92 | 90.40±0.35 | 75.14 | -2.75 |
| | Naive INT2 | 2.25 | 54.55±3.54 | 86.50±1.43 | 37.03±6.41 | 37.78±1.92 | 86.60±0.80 | 60.49 | -17.40 |
| | OSCAR (ours) | 2.28 | 73.57±0.58 | 91.06±0.25 | 52.63±1.01 | 78.89±1.92 | 94.66±0.76 | 78.16 | +0.27 |

\*TurboQuant 的各项均为单次运行结果，因为其 vLLM 路径太慢，在我们的时间预算内无法重复进行 32K 评估。

> 译注：表 2 中 Qwen3-8B 的 OSCAR 行 BPE 标为 2.28，而脚注 2 说明 Qwen3-8B 与 Qwen3-32B 使用 G=64，对应 2.53 BPE；表中三个 Qwen3 行的 BPE 是否都应为 2.53，原文未统一。

**Baseline。** 我们使用两组 baseline。（1）A 组是 KIVI、Kitty 等 channel-wise KV 方法。这些方法需要 residual buffer、channel-wise scale、被提升（promoted）的通道或自定义 page 布局，我们没有适用于 32K 生成长度的 paged/fused kernel。对于唯一共有的 32K 精度设定，我们在表 1 中给出了所报告的 Qwen3-8B 与 Qwen3-32B 的 AIME25 结果；BPE 值包括 INT 负载、group size 为 128 的 BF16 scale/zero 元数据，以及适用时的 BF16 初始 token；Kitty 一行为提升 12.5% key 通道的变体。（2）B 组是基于 rotation 的方法：FP16/BF16、naive INT2/INT4、QuaRot 风格的 Hadamard rotation、块对角 Hadamard（Saw-INT4）[12] 以及 TurboQuant [43]。对于 TurboQuant，我们使用 PR #38479 [43] 中的官方 vLLM 实现，并运行相同的 32K 生成评估；为公平起见，我们关闭其混合精度设置，对所有层都做量化。

对于 OSCAR，我们始终将 rotation 与 sink（ $`S=64`$ ）和 recent 窗口（ $`R=256`$ ）的 BF16 保护、由校准得出的 clip 比例（ $`c_K=0.96`$ 与 $`c_V=0.92`$ ，见上文校准段落）以及 per-token 分组非对称 INT2 量化搭配使用。表 2 中，BPE 统计 INT 负载加上块大小为 128 的 BF16 scale/zero 元数据。对于 OSCAR，我们报告 128K 上下文长度下的有效 BPE，包含 BF16 的 sink/recent token（ $`S=64`$ ， $`R=256`$ ）。² LiveCodeBench v6 与其他任务一样使用 32K 生成上限进行评估；这会截断一些较长的代码生成输出，因此报告的 LCB 数值低于在 128K 生成预算下应得的数值。

> ² Qwen3-4B-Thinking-2507 与 GLM-4.7-FP8 使用 group size $`G=128`$ （128K 上下文下为 2.28 BPE）；Qwen3-8B 与 Qwen3-32B 使用 $`G=64`$ （考虑更细粒度的 BF16 scale/zero 元数据后，128K 下为 2.53 BPE）；完整的 $`G \in \lbrace 128, 64, 32 \rbrace`$ 运行结果见附录 E.2。

### 5.2 主要结果

表 2 给出了 Qwen3-4B-Thinking-2507、Qwen3-8B、Qwen3-32B 与 GLM-4.7-FP8 上的主要精度对比。对于 OSCAR，我们使用由第 5.3 节消融研究选出的配置：sink=64、recent=256、由校准得出的 clip 阈值、attention 感知的 key/value 协方差，以及非对称 INT2 量化。关键观察是：OSCAR 是唯一一个在 32K 生成评估下仍保持接近 BF16 精度前沿的近 2-bit 方法。在 Qwen3-4B-Thinking-2507 和 Qwen3-8B 上，OSCAR 将与 BF16 的差距分别缩小到 3.78 和 1.21 个点，而 TurboQuant 分别下降 43.90 和 13.96 个点，仅做 rotation 的 INT2 baseline 则基本崩溃。在 Qwen3-32B 和 GLM-4.7-FP8 上，OSCAR 在 2.28 BPE 下与 BF16 基本持平，而 Saw-INT4 使用 4.25 BPE；任一方向上每个任务 1–2 个点的小差异，反映的是固定 32K 上限下的采样与推理长度变化 [45]（更多模型、工具使用与 baseline 对比见附录 E）。

**长上下文鲁棒性。** 表 3 报告了在主精度对比所用的同一组兼容服务的 baseline 上，4k 到 128k token 的 RULER-NIAH 精度。预期的模式很简单：短上下文应当保持接近 BF16，而较长上下文会暴露累积的 attention logit 误差。OSCAR 的退化应当比仅做 rotation 的 INT2 baseline 更慢，因为它的 rotation 目标是从 attention 所见的协方差中选取的，而不是从原始 cache 重构中选取的，也因为长上下文会放大累积的 KV 量化误差。在给出检索结果之前，图 3 提供了一个基于 KL 的直接检验。在 Qwen3-4B-Thinking-2507 和 Qwen3-8B 上，随着序列长度增加，OSCAR 都更稳定：其 attention 分布保持更接近 FP16，而 naive INT2 与 Hadamard-only rotation 漂移更快。在 Qwen3-4B-Thinking-2507 上，QuaRot-INT2 在短上下文下就已接近零，而 OSCAR 直到 16k 都接近 BF16，并在 64k 和 128k 保留了不可忽略的检索能力。在 Qwen3-8B 上，QuaRot-INT2 仅在 4k–8k 可用，16k 之后崩溃，而 OSCAR 在整个扫描范围内都保持高得多的检索精度。GLM-4.7-FP8 的初步运行给出了一个互补的大模型案例：三种方法在这个纯检索任务上都表现强劲，OSCAR 在 128k 以内与 BF16 曲线一致。总的来看，RULER 结果与 KL 曲线表明，attention 感知的协方差校准主要在长历史使微小的 KV 误差在许多步骤上累积时发挥作用。

表 3：在 B 组兼容服务的 baseline 上，4k 到 128k token 上下文长度的 RULER-NIAH [42] 长上下文检索精度。每个数字是 3 个随机 seed 的平均，GLM-4.7-FP8 的初步结果除外（单次运行，因为 GLM-4.7 非常稳定）。

| 模型 | 方法 | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---|---|---|---|---|---|
| Qwen3-4B (-Thinking-2507) | BF16 | 100.0±0.0 | 100.0±0.0 | 99.7±2.0 | 99.3±1.0 | 85.3±5.0 | 81.0±1.4 |
| | QuaRot-INT2 [9] | 0.0±0.0 | 0.8±0.2 | 0.0±0.0 | 0.0±0.0 | 15.6±3.2 | 0.0±0.0 |
| | OSCAR | 99.7±0.1 | 100.0±0.0 | 97.8±0.2 | 87.6±0.1 | 61.9±1.3 | 39.5±1.0 |
| Qwen3-8B | BF16 | 100.0±0.0 | 99.6±0.0 | 98.9±0.1 | 97.3±0.0 | 79.2±0.1 | 78.2±1.0 |
| | QuaRot-INT2 [9] | 74.0±1.0 | 80.6±0.3 | 19.0±2.0 | 9.8±1.0 | 0.0±0.0 | 0.0±0.0 |
| | OSCAR | 99.5±0.2 | 97.8±0.3 | 93.9±0.7 | 86.3±0.6 | 61.9±1.8 | 45.0±0.0 |
| GLM-4.7-FP8† | BF16 | 100.0 | 100.0 | 100.0 | 100.0 | 98.8 | 97.2 |
| | QuaRot-INT2 [9] | 100.0 | 99.7 | 100.0 | 100.0 | 98.8 | 96.3 |
| | OSCAR | 100.0 | 100.0 | 100.0 | 100.0 | 98.8 | 97.2 |

![图 3：随着上下文长度增长，OSCAR 使 attention 分布保持稳定。图中为 Qwen3-4B-Thinking-2507 与 Qwen3-8B 上，clip-only INT2、QuaRot（Hadamard）和 OSCAR 在不同上下文长度下相对 FP16 attention 分布的 KL 散度。](images/fig3.png)

### 5.3 消融研究

**Rotation 分析：分解 $`R`$ 并比较 rotation 目标。** OSCAR 的复合 rotation 为 $`R = U \cdot H_{\mathrm{Had}} \cdot P_{\mathrm{br}}`$ ，即 attention 感知的特征基 $`U`$ 、Hadamard 变换 $`H_{\mathrm{Had}}`$ 与 bit-reversal 置换 $`P_{\mathrm{br}}`$ 的乘积。表 4 依次移除 $`R`$ 的每个因子（上半部分），并在同等条件下改变用于计算 $`U`$ 的 PCA 目标（下半部分）：将 OSCAR 的 attention 感知目标替换为原始 cache 重构目标（ $`K^\top K / V^\top V`$ ）、固定 Hadamard rotation 或不使用学习得到的 rotation。

有两点观察。第一，attention 感知的特征基 $`U`$ 与 Hadamard 分量 $`H_{\mathrm{Had}}`$ 都有显著贡献；bit-reversal 置换 $`P_{\mathrm{br}}`$ 在浮点运算中不改变精度，但通过交错大小特征值而改善量化几何，使 per-group 量化看到更均匀的范围。第二，在同样的 INT2 预算下，没有任何一种替代的 rotation 目标（匹配的 Hadamard $`H_{\mathrm{Had}} \cdot P_{\mathrm{br}}`$ 、原始 $`K^\top K / V^\top V`$ 重构目标或不使用 rotation）能与 attention 感知的 $`C_Q / C_S`$ 目标相匹敌。这正好隔离出本文的核心主张：对哪个协方差矩阵做对角化，比是否做对角化更重要。

**Sink 与 recent 窗口大小。** 我们在 Qwen3-4B-Thinking-2507 上扫描 $`(S, R) \in \lbrace (0,0), (32,128), (64,256), (128,512), (256,1024) \rbrace`$ ，并报告精度以及每个保护窗口带来的额外 BF16 KV 内存（表 5）。在 $`(S, R)=(64, 256)`$ 处出现明显的拐点：更小的窗口会明显损失精度，而更大的窗口带来的额外精度可忽略，代价却是大得多的 BF16 KV 内存。 $`(64, 256)`$ 是一个甜点，因此用于主要结果。

表 4：复合 OSCAR rotation $`R = U \cdot H_{\mathrm{Had}} \cdot P_{\mathrm{br}}`$ 的分解（上半部分），以及与先前工作使用的替代 rotation 目标的比较（下半部分），均在 Qwen3-8B 上、相同 INT2 比特预算并带 sink/recent 保护。各项为 3 次运行的均值 ± 标准差。

| 配置 | GPQA | HumanE | LCB v6 | AIME25 | MATH500 | Mean |
|---|---|---|---|---|---|---|
| FP16 reference | 57.07±0.94 | 84.71±0.99 | 48.07±2.20 | 66.00±2.79 | 88.28±0.46 | 68.83 |
| *OSCAR 复合 rotation 的分解* | | | | | | |
| Full OSCAR: $`U \cdot H_{\mathrm{Had}} \cdot P_{\mathrm{br}}`$ | 55.89±1.27 | 87.97±0.19 | 46.00±1.88 | 67.78±1.92 | 92.38±0.20 | 70.01 |
| w/o $`P_{\mathrm{br}}`$ | 52.86±1.62 | 86.71±0.84 | 45.22±0.34 | 63.33±8.82 | 91.85±1.45 | 68.00 |
| w/o $`H_{\mathrm{Had}}`$ (only $`U \cdot P_{\mathrm{br}}`$) | 51.35±1.91 | 83.78±0.37 | 19.49±2.05 | 21.11±1.92 | 82.97±0.80 | 51.74 |
| *替代的 rotation 目标选择* | | | | | | |
| Matched Hadamard baseline ($`H_{\mathrm{Had}} \cdot P_{\mathrm{br}}`$, w/o $`U`$) | 40.74±3.44 | 38.54±1.18 | 4.48±0.68 | 15.56±1.92 | 64.80±1.29 | 32.82 |
| OSCAR with $`K^\top K / V^\top V`$ PCA target | 38.72±1.27 | 35.53±0.67 | 3.70±0.68 | 13.33±3.33 | 64.33±0.53 | 31.12 |
| no rotation (only clip + sink + recent) | 18.52±3.29 | 0.00 | 0.39±0.68 | 2.22±1.92 | 0.00 | 4.23 |

表 5：Qwen3-4B-Thinking-2507 上 sink 与 recent 窗口大小（带 OSCAR rotation 与由校准得出的 clip 的 INT2）。 $`(S, R)`$ 分别表示 BF16 sink token 数与 recent 窗口 token 数。"Extra BF16 KV" 报告受保护的 BF16 token 比例 $`(S+R)/128\mathrm{K}`$ 。

| $`(S, R)`$ | GPQA | HumanE | LCB v6 | AIME25 | MATH500 | Mean | Extra BF16 KV |
|---|---|---|---|---|---|---|---|
| (0, 0) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0% |
| (32, 128) | 57.58±2.20 | 91.91±0.19 | 40.74±2.36 | 55.56±5.09 | 92.65±0.95 | 67.69 | 0.12 % |
| (64, 256) | 64.95±1.16 | 92.24±1.02 | 45.38±1.97 | 64.00±3.65 | 92.75±0.39 | 71.86 | 0.24 % |
| (128, 512) | 65.32±0.77 | 93.17±0.32 | 45.22±0.33 | 67.78±1.92 | 93.32±0.12 | 72.96 | 0.49 % |
| (256, 1024) | 64.98±1.27 | 93.13±0.81 | 46.20±2.03 | 67.78±1.92 | 93.32±0.12 | 73.08 | 0.98 % |

**Clip 阈值。** Clip 阈值是根据 rotation 后的校准激活按层估计的，而不是在下游任务上调出来的。表 6 在 Qwen3-4B-Thinking 上扫描全局 clip 比例，结果显示由校准得出的点 $`(c_K, c_V) = (0.96, 0.92)`$ 与下游最佳网格点相差不到 0.15 个点，证实 OSCAR 的 clip 阈值不需要手工调优。

**校准数据设定。** 我们还测试了 OSCAR 是否对校准数据量或领域敏感。表 7 显示，默认的 8k GPQA-Diamond 校准接近最佳设置，支持只需一次小规模校准的做法。

表 6：对由校准得出的 clip 阈值的验证（Qwen3-4B-Thinking-2507 上的平均精度）。行： $`c_K`$ ；列： $`c_V`$ ；操作点为 $`(0.96, 0.92)`$ 。

| $`c_K \backslash c_V`$ | 0.88 | 0.92 | 0.96 | 0.98 | 1.00 |
|---|---|---|---|---|---|
| 0.88 | 67.20 | 68.27 | 68.10 | 67.56 | 68.25 |
| 0.92 | 69.15 | 70.00 | 70.46 | 70.74 | 70.33 |
| 0.96 | 68.77 | **70.59** | 70.70 | 68.17 | 69.14 |
| 0.98 | 65.22 | 65.76 | 64.12 | 64.79 | 67.31 |
| 1.00 | 60.35 | 59.19 | 58.15 | 58.63 | 56.02 |

表 7：Qwen3-4B-Thinking-2507 上的校准数据设定（带 OSCAR rotation、由校准得出的 clip 以及 sink/recent 保护的 INT2），扫描数据量与领域。

| 领域 | Tokens | GPQA | HumanE | LCB v6 | AIME25 | MATH500 | Mean |
|---|---|---|---|---|---|---|---|
| MMLU | 2k | 60.61±2.20 | 92.52±0.14 | 39.57±2.36 | 55.56±5.09 | 93.12±0.46 | 68.28 |
| MMLU | 8k | 60.44±2.04 | 92.07±0.76 | 40.74±0.89 | 60.00±5.77 | 92.52±0.58 | 69.15 |
| MMLU | 16k | 64.14±0.51 | 92.93±0.53 | 43.86±2.55 | 61.11±10.72 | 92.38±0.53 | 70.88 |
| MMLU | 32k | 61.28±1.54 | 92.20±0.32 | 46.00±2.36 | 57.78±5.09 | 92.25±0.31 | 69.90 |
| WikiText | 8k | 61.11±0.51 | 92.72±0.63 | 42.11±2.11 | 58.89±3.85 | 92.65±0.50 | 69.50 |
| GPQA（默认） | 8k | 62.96±1.27 | 92.56±0.00 | 44.64±1.47 | 62.22±1.92 | 92.65±0.31 | 71.01 |

> 译注：同一默认配置（Qwen3-4B-Thinking-2507，sink 64 / recent 256， $`c_K=0.96, c_V=0.92`$ ，GPQA 8k 校准）在表 5/表 2 中 Mean 为 71.86，在表 6 中为 70.59，在表 7 中为 71.01，三处数值不同，原文未说明（可能是不同次运行）。

### 5.4 端到端服务吞吐

**Kernel 级 profiling。** 我们在 Qwen3-8B 和 GLM-4.7-FP8 上 profile 每步解码延迟，以分离出 OSCAR 的运行时开销。表 8 显示，OSCAR 通过缩减 KV 流量来降低 attention 时间，同时只增加了很小的 fused 量化开销。

表 8：Qwen3-8B 上的每次解码 kernel profiling，1×H100，单个解码步延迟（毫秒）。

| B | BF16 GEMM | BF16 Attn | BF16 Quant | BF16 Other | BF16 Total | OSCAR GEMM | OSCAR Attn | OSCAR Quant | OSCAR Other | OSCAR Total |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 5.6 (56.0%) | 3.8 (37.9%) | – | 0.6 (6.1%) | 9.9 | 5.6 (69.9%) | 1.3 (16.8%) | 0.5 (5.9%) | 0.6 (7.5%) | 8.0 |
| 8 | 5.6 (53.0%) | 4.4 (41.0%) | – | 0.6 (6.0%) | 10.7 | 5.7 (57.4%) | 3.0 (30.1%) | 0.5 (4.9%) | 0.8 (7.7%) | 9.9 |
| 16 | 5.7 (37.5%) | 8.9 (58.1%) | – | 0.7 (4.4%) | 15.2 | 5.7 (49.7%) | 4.6 (39.4%) | 0.5 (4.2%) | 0.8 (6.7%) | 11.6 |
| 32 | 5.7 (24.3%) | 17.0 (72.7%) | – | 0.7 (3.0%) | 23.4 | 5.7 (37.0%) | 8.5 (54.6%) | 0.5 (3.2%) | 0.8 (5.2%) | 15.5 |
| 64 | capacity limited | | | | | 5.8 (24.9%) | 16.2 (69.1%) | 0.5 (2.3%) | 0.9 (3.7%) | 23.4 |
| 128 | capacity limited | | | | | 5.9 (14.9%) | 31.9 (81.1%) | 0.6 (1.4%) | 1.0 (2.6%) | 39.3 |

**代表性服务吞吐。** 表 9 报告了 32 个并发请求、8192 token 输入与 1024 token 输出下的吞吐，给出 per-user 与 per-GPU 吞吐，用于说明下文的加速趋势。

表 9：32 个并发请求（8192 token 输入、1024 token 输出，1×H100）下具有代表性的端到端服务吞吐。U = tokens/s/user，G = tokens/s/GPU，Acc. 为表 2 中五个任务的均值。

| 方法 | Qwen3-4B-Thinking-2507 U | G | Acc. | Qwen3-8B U | G | Acc. |
|---|---|---|---|---|---|---|
| BF16 | 41.1 | 1187.9 | 75.64 | 35.8 | 999.9 | 70.84 |
| Naive INT2 | 66.4 | 1797.4 | 0.00 | 54.2 | 1415.1 | 0.00 |
| QuaRot-INT2 [9] | 66.3 | 1795.8 | 1.40 | 54.1 | 1411.9 | 10.14 |
| Saw-INT4 [12] | 50.6 | 1444.1 | 73.11 | 43.0 | 1183.2 | 69.97 |
| OSCAR (ours) | 63.3 | 1723.9 | 71.86 | 52.5 | 1374.0 | 69.63 |

**纯解码速度。** 我们首先研究 kernel 在纯解码速度上的效果。通过在 batch size 为 1 的情况下设置完整的 prefix-cache 命中，所有方法在整个解码过程中都完全复用已缓存的 KV 状态，从而隔离出 prefill 时间或首 token 时间（TTFT）。在这种条件下，吞吐差异直接反映解码效率，而不是 cache 驻留或调度效应。图 4（左）展示了在不同上下文长度下三个模型相对 BF16 归一化的解码吞吐。结果表明：（i）当序列长度为 100k 时，OSCAR 一致地优于 Saw-INT4 [12] 最多 2 倍，达到理论上界，验证了我们 kernel 设计的效率；（ii）OSCAR 的加速比随上下文长度增加而增大，在 Qwen3-4B 上从 30k 时的 1.98×、60k 时的 2.52× 到 100k 时的 3.08×。这一趋势可扩展到 358B。因此，在长上下文下，解码速度越来越受 KV 带宽限制。通过将 KV cache 内存缩减为 1/8（BF16 到 INT2），随着上下文长度增长，OSCAR 获得显著更大的收益，同时在线 rotation 开销被有效地隐藏在解码 kernel 中。

![图 4：左：batch size 为 1、完整 prefix-cache 命中、输出序列长度 1K 时，相对 BF16 的解码吞吐加速比。随着上下文增长，OSCAR 获得逐步增大的加速。右：100k 序列下的作业级吞吐，作为 Qwen3-4B/8B 与 GLM-4.7-FP8 batch size 的函数。每组柱状图比较 BF16、Saw-INT4 与我们的方法， $`BS \in \lbrace 1, 8, 32 \rbrace`$ 。](images/fig4.png)

**Batch size 的影响。** 接下来我们研究在长上下文解码下服务吞吐如何随 batch size 扩展。图 4（右）报告了在固定输入长度（100k token）、batch size $`BS \in \lbrace 1, 8, 32 \rbrace`$ 、带 prefix warm up 时的作业级吞吐。使用 prefix warm up 是为了模拟具有长前缀复用的流行 agentic 服务负载。有三点值得注意。（i）OSCAR 在所有 batch size 下都一致地优于 BF16。在 GLM-4.7-FP8 上，OSCAR 在 BS=1 时相对 BF16 获得 2.83× 的加速，在 BS=32 时进一步增至 7.83×。这一行为凸显出，在高并发的长上下文服务负载下，INT2 方法缩小的 KV cache 占用越来越有利。（ii）OSCAR 在图 4 的所有模型与 batch size 下都一致地优于 Saw-INT4，表明 fused 在线 rotation 没有引入可观测的吞吐损失。（iii）随着 batch size 增大吞吐显著提升，因为 OSCAR 能在更小的内存压力下容纳更多并发请求。OSCAR 的设计也有利于 prefix caching [24]，提高 cache 命中率和作业级 cache 复用。

**Prefix cache 从 0 到 100% 的服务吞吐。** 图 5 通过将 prefix-cache 命中率从关闭 cache 扫描到接近 100% 命中，评估并发多用户负载下的端到端服务吞吐。

![图 5：prefix-cache 命中率对端到端服务吞吐的影响（100k ISL，1K OSL）。每个子图针对 Qwen3-4B-Thinking-2507 与 GLM-4.7-FP8，在 0%、约 80% 与约 100% 的 prefix-cache 命中情形下，绘制 $`BS \in \lbrace 1, 8, 16, 32 \rbrace`$ 的 per-user 吞吐中位数 $`U`$ （tok/s）对 per-GPU 吞吐均值 $`G`$ （tok/s）。](images/fig5.png)

结果表明：（i）提高 prefix-cache 命中率会通过减少 prefill 重计算而持续扩展吞吐前沿，在更高的 batch size 下收益最大；（ii）OSCAR 在所有 cache 情形下都保持在效率前沿上或其附近，与激进的 INT2 baseline 紧密匹敌，同时避免了额外的解码期内存流量或间接寻址；（iii）与 BF16 相比，低比特 KV 量化能显著提高 per-GPU 吞吐，因为它提升解码效率并减小 KV cache 内存占用，使得在相同内存预算下可以容纳更大的并发 batch；（iv）在 INT2 方法中，OSCAR 取得了最佳精度，同时保留了标准的 paged KV cache 抽象并可以干净地集成到 fused SGLang 解码 kernel 中，而 QuaRot-INT2 虽然可以接近吞吐上限，但如表 2 所示会出现显著的精度退化。

![图 6：100k token 输入下的长上下文服务压力测试。OSCAR 的统一 INT2 KV cache 可扩展至 $`2^8`$ 个请求，吞吐持续增长。](images/fig6.png)

**内存与极端 batch 可扩展性。** 最后，图 6 评估 100k token 输入、最多 $`2^8`$ 个并发请求下的内存使用与 batch 可扩展性。通过在保持统一 INT2 page 的同时把 KV cache 占用相对 BF16 缩减近 8×，OSCAR 在单张 H100（80 GB）上扩展到 $`2^8`$ 个请求并持续获得吞吐增益，而 BF16 与 INT4 baseline 会内存溢出或较早进入平台期。更详细的消融与讨论见附录 E.3 和 D。

## 6 结论

我们提出了 OSCAR，一种 INT2 KV cache 量化方法，它根据 attention 感知的目标协方差而非原始 cache 重构来选择 rotation。借助一次离线校准，OSCAR 固定 key/value 的 rotation 和 clip 阈值，然后通过融合的 SGLang 路径对历史 KV token 进行量化，同时保留 sink 和 recent token。这种目标与 kernel 协同设计的简洁做法，找回了 naive INT2 所损失的大部分 BF16 精度，同时保留了 2-bit KV cache 的内存与服务优势。

## 致谢与资金披露

感谢匿名审稿人与领域主席的详细反馈，这些反馈促成了本版本中新增的匹配 baseline 对比、残差诊断与长上下文分析。本工作由 Together AI 资助，并由其提供全部实验所用算力。Zhongzhu Zhou、Donglin Zhuang、Jisen Li、Shuaiwen Leon Song、Ben Athiwaratkun 与 Xiaoxia Wu 隶属于 Together AI，该公司开发并运营 LLM 服务基础设施；作者声明没有其他利益冲突。

## 参考文献

参考文献列表（[1]–[76]）从略，请见 arXiv 原文：https://arxiv.org/abs/2605.17757v2 。

---

## 附录

## A 补充细节与理论分析

### A.1 Hadamard 变换

Hadamard 变换是一种各元素幅值相等的正交混合变换。我们使用归一化的 Walsh-Hadamard 矩阵 $`H_{\mathrm{Had}}`$ ，它满足 $`H_{\mathrm{Had}}^\top H_{\mathrm{Had}} = I`$ 。其维度由被变换的 key 或 value 向量推断。对于 2 的幂维度，可递归定义为 $`H_1=[1]`$ 且

```math
H_{2m} = \frac{1}{\sqrt{2}} \begin{bmatrix} H_m & H_m \\ H_m & -H_m \end{bmatrix}.
```

在低比特 LLM 量化中，Hadamard 变换常用于在取整之前将离群值能量分散到各通道 [9]。在 OSCAR 中， $`H_{\mathrm{Had}}`$ 被复合在 attention 感知的协方差 rotation 之后，用于进一步平滑被旋转后的坐标，同时保持变换固定且高效。

### A.2 主成分分析

给定对称半正定矩阵 $`A \in \mathbb{R}^{d\times d}`$ ，主成分分析（PCA）通过下式将其对角化：

```math
A = V\Lambda V^\top, \qquad \Lambda = \mathrm{diag}(\lambda_1,\dots,\lambda_r,\dots), \qquad \lambda_1 \ge \lambda_2 \ge \cdots \ge 0.
```

下面回顾 PCA 的一个重要命题 [46]。

**命题 1（前 $`r`$ 个特征向量的刻画）。** 对任意 $`1\le r\le d`$ ，令 $`V_r=[v_1,\dots,v_r]\in\mathbb{R}^{d\times r}`$ 。则

```math
V_r = \arg\max_{U^\top U = I_r} \mathrm{tr}(U^\top A U),
```

且最优值为

```math
\max_{U^\top U = I_r} \mathrm{tr}(U^\top A U) = \sum_{i=1}^{r}\lambda_i.
```

注意，在我们的设定中，当 $`A`$ 被选为由 attention 计算诱导的目标协方差时，PCA 提供了一个正交基，其方向与在 KV 压缩下最重要、最需要保持的方向对齐。

*证明。* 设 $`U\in\mathbb{R}^{d\times r}`$ 满足 $`U^\top U=I_r`$ 。由于 $`A=V\Lambda V^\top`$ ，有 $`\mathrm{tr}(U^\top A U)=\mathrm{tr}(U^\top V\Lambda V^\top U)`$ 。定义 $`B=V^\top U\in\mathbb{R}^{d\times r}`$ 。因为 $`V`$ 是正交的，

```math
B^\top B = U^\top V V^\top U = U^\top U = I_r,
```

所以 $`B`$ 的各列是标准正交的。利用迹的循环性，

```math
\mathrm{tr}(U^\top A U) = \mathrm{tr}(B^\top \Lambda B) = \mathrm{tr}(\Lambda B B^\top).
```

记 $`P=BB^\top\in\mathbb{R}^{d\times d}`$ 。则 $`P`$ 是秩为 $`r`$ 的正交投影矩阵，因此

```math
0 \le P_{ii} \le 1, \qquad \sum_{i=1}^{d} P_{ii} = \mathrm{tr}(P) = r.
```

于是

```math
\mathrm{tr}(U^\top A U) = \mathrm{tr}(\Lambda P) = \sum_{i=1}^{d} \lambda_i P_{ii}.
```

令 $`w_i=P_{ii}`$ ， $`i=1,\dots,d`$ 。则 $`0\le w_i\le 1`$ ， $`\sum_{i=1}^{d} w_i=r`$ ，从而 $`\mathrm{tr}(U^\top A U)=\sum_{i=1}^{d}\lambda_i w_i`$ 。由于 $`\lambda_1\ge\lambda_2\ge\cdots\ge\lambda_d`$ ，量 $`\sum_{i=1}^{d}\lambda_i w_i`$ 在把全部权重分配给最大的 $`r`$ 个特征值时取得最大，即

```math
w_1=\cdots=w_r=1, \qquad w_{r+1}=\cdots=w_d=0.
```

因此

```math
\mathrm{tr}(U^\top A U) \le \sum_{i=1}^{r}\lambda_i.
```

现在取 $`U=V_r`$ 。则 $`V_r^\top A V_r = V_r^\top V\Lambda V^\top V_r = \mathrm{diag}(\lambda_1,\dots,\lambda_r)`$ ，所以 $`\mathrm{tr}(V_r^\top A V_r)=\sum_{i=1}^{r}\lambda_i`$ 。故 $`V_r`$ 达到最大值，因此 $`V_r \in \arg\max_{U^\top U=I_r}\mathrm{tr}(U^\top A U)`$ 。 $`\square`$

### A.3 目标协方差

给定矩阵 $`X=[x_1;\dots;x_N]\in\mathbb{R}^{N\times d}`$ ，其各行为特征向量，在假设各行已中心化的前提下，其经验协方差为

```math
C_X = \frac{1}{N}X^\top X = \frac{1}{N}\sum_{i=1}^{N} x_i^\top x_i \in \mathbb{R}^{d\times d}.
```

本文使用代数形式相同的未中心化二阶矩，并称之为协方差目标（covariance target）。对任意方向 $`u\in\mathbb{R}^d`$ ， $`\|u\|_2=1`$ ，标量

```math
u^\top C_X u = \frac{1}{N}\sum_{i=1}^{N}(x_i u)^2
```

度量了 $`X`$ 的各行沿方向 $`u`$ 的平均平方幅值。因此， $`C_X`$ 的特征向量标识了行激活具有较大能量的方向，PCA 将这些特征向量用作与 $`X`$ 的主导二阶结构对齐的基。

在 OSCAR 中，协方差目标并非仅仅根据原始缓存张量来选取。原因在于，rotation 应当降低下游 attention 误差，而不仅仅是 $`K`$ 和 $`V`$ 的欧氏重构误差。对于 key，经验 logit 失真满足

```math
\|QK^\top - Q\hat K^\top\|_F^2 = \mathrm{tr}\left((K-\hat K)\,Q^\top Q\,(K-\hat K)^\top\right).
```

这一恒等式表明，key 误差由 query 协方差 $`Q^\top Q`$ 加权。启发式地看， $`Q^\top Q`$ 的大特征值所对应的方向就是 query 具有较大能量的方向，因此这些方向上的量化误差会对 attention logit 造成更大的扰动。因此，我们使用 $`Q^\top Q`$ 作为 key 侧的目标协方差来确定原始 key rotation。

对于 value，下游输出失真满足

```math
\|SV - S\hat V\|_F^2 = \mathrm{tr}\left((V-\hat V)^\top S^\top S\,(V-\hat V)\right).
```

等价地，矩阵 $`V^\top S^\top S V=(SV)^\top(SV)`$ 是经 attention 加权的 value 激活 $`SV`$ 的目标协方差。它度量了哪些 value 特征方向在被 attention 分数聚合之后仍然较大。因此， $`V^\top S^\top S V`$ 是由 attention 诱导的 value 目标协方差，而 $`V^\top V`$ 仅仅是 value 的原始缓存协方差。所以，在我们的语境中， $`Q^\top Q`$ 与 $`V^\top S^\top S V`$ 是协方差目标：它们是由下游 attention 计算诱导的二阶矩矩阵。这正是 OSCAR 根据这些 attention 感知的协方差目标，而不是 $`K^\top K`$ 、 $`V^\top V`$ 这类原始缓存目标来估计 rotation 的原因。

### A.4 组合 $`R_K = U_Q H_{\mathrm{Had}} P_K`$ 的直觉

OSCAR 在量化之前施加于 key 的 rotation 是三个正交因子的乘积，

```math
R_K = U_Q H_{\mathrm{Had}} P_K,
```

其中 $`U_Q`$ 是 key 目标协方差 $`C_Q=Q^\top Q`$ 的特征基（见 A.3 节）， $`H_{\mathrm{Had}}`$ 是归一化的 Walsh–Hadamard 矩阵（见 A.1 节）， $`P_K`$ 是下文将描述的置换矩阵。对 $`R_V`$ 采用相同的构造，只需用 $`C_S=V^\top S^\top S V`$ 代替 $`C_Q`$ 。本小节在进入 A.6 节的形式化证明之前，解释每个因子为何必要、以及它们为何以此顺序出现。每个因子都针对 per-group 低比特量化中一种不同的失效模式。

**$`R_K`$ 的两种作用。** 回顾 A.3 节，量化器看到的是被旋转后的 cache $`\tilde K = K R_K`$ ，由此产生的 attention logit 失真为

```math
\|QK^\top - Q\hat K^\top\|_F^2 = \mathrm{tr}\left(R_K^\top C_Q R_K \cdot E_K\right),
```

其中 $`E_K`$ 是 $`\tilde K - Q(\tilde K)`$ 的残差协方差。rotation 在两个不同位置起作用：

- (i) 它塑造 $`R_K^\top C_Q R_K`$ ，即被旋转坐标下的 query 重要性度量；
- (ii) 它塑造 $`E_K`$ ，因为量化器的 per-token、per-group min–max scale（见 A.5 节）取决于 $`\tilde K`$ 的逐通道分布。

三个因子 $`U_Q`$ 、 $`H_{\mathrm{Had}}`$ 、 $`P_K`$ 依次分别针对这两种作用。

**$`U_Q`$ ：使通道与 query 重要性方向对齐。** 对 $`C_Q`$ 做特征分解

```math
C_Q = U_Q \Lambda_Q U_Q^\top, \qquad \Lambda_Q = \mathrm{diag}(\lambda_1,\dots,\lambda_d), \qquad \lambda_1\ge\cdots\ge\lambda_d\ge 0.
```

令 $`R_K=U_Q`$ 即把重要性度量对角化： $`R_K^\top C_Q R_K=\Lambda_Q`$ 。从几何上看， $`\tilde K=KU_Q`$ 的第 $`j`$ 个通道是每个 key 在第 $`j`$ 个 query 主方向 $`u_j`$ 上的投影，而 $`\lambda_j=\|Qu_j\|_2^2`$ 度量了沿 $`u_j`$ 分布的 query 总能量。通道 $`j`$ 上的量化噪声以权重 $`\lambda_j`$ 传播到 attention logit：大 $`\lambda`$ 的通道恰好是其误差被放大最多的通道，而小 $`\lambda`$ 的通道几乎可以"免费"地吸收误差。A.6 节通过对 surrogate $`\tilde{\mathcal{L}}_K(R_k)=\mathrm{tr}(R_k^\top C_Q R_k E_K)`$ 的重排不等式论证将其形式化：在 frozen 残差假设下， $`R_K=U_Q`$ 是最小化重要性加权误差的正交 rotation。

这是正确的第一步，但它留下了一个 per-group 量化问题。真实 LLM 激活中 $`C_Q`$ 的特征谱是高度各向异性的：少数几个特征值占据了 $`\mathrm{tr}(C_Q)`$ 的大部分。经过 $`R_K=U_Q`$ 之后，被旋转的 key 通道继承了这种不平衡，少数通道的方差远大于其余通道。每组使用单一 scale 的 per-group min–max 量化器会根据每组中最大的通道来设定 scale，而同组内较小的通道则以远粗于其动态范围的粒度被量化。因此 $`E_K`$ 有少数非常大的对角元素和许多很小的对角元素， $`\mathrm{tr}(E_K)`$ 由最差的那些分组主导。

**$`H_{\mathrm{Had}}`$ ：在重要性度量上均衡，并抑制 $`K`$ 上的离群值。** $`U_Q`$ 这一步是为 surrogate 选取的，而 surrogate 是 Q 侧的准则（ $`C_Q=Q^\top Q`$ ）。Hadamard 的复合有两个互补的目的：在 surrogate 一侧，它使被旋转后的重要性度量在各通道间均衡；在真实的 $`K`$ 分布上，它在通道间混合离群值能量，使 per-group min–max 量化器（见 A.5 节）看到幅值相近的各通道。第一点是精确成立的；第二点是标准的离群值抑制文献所依赖的 [9]，且仅要求 Hadamard 各列的权重幅值相等。

关于重要性度量的精确陈述如下。

**引理 1（Hadamard 共轭下的对角均衡）。** 设 $`\Lambda\in\mathbb{R}^{d\times d}`$ 为对角矩阵， $`H_{\mathrm{Had}}`$ 为归一化 Walsh–Hadamard 矩阵。则

```math
\left(H_{\mathrm{Had}}^\top \Lambda H_{\mathrm{Had}}\right)_{ii} = \frac{1}{d}\mathrm{tr}(\Lambda), \qquad i=1,\dots,d.
```

*证明。* $`H_{\mathrm{Had}}`$ 的每个元素的幅值均为 $`1/\sqrt{d}`$ 。于是 $`(H_{\mathrm{Had}}^\top\Lambda H_{\mathrm{Had}})_{ii}=\sum_j H_{\mathrm{Had}}[j,i]^2\Lambda_{jj}=\frac{1}{d}\sum_j\Lambda_{jj}=\frac{1}{d}\mathrm{tr}(\Lambda)`$ ，与 $`i`$ 无关。 $`\square`$

将该引理应用于 $`\Lambda=\Lambda_Q`$ （由于 $`U_Q`$ 这一步，它是对角的），得到

```math
\left(R_K^\top C_Q R_K\right)_{ii} = \left(H_{\mathrm{Had}}^\top \Lambda_Q H_{\mathrm{Had}}\right)_{ii} = \frac{1}{d}\mathrm{tr}(C_Q), \qquad \forall i.
```

被 $`U_Q`$ 暴露出来的尖峰特征谱已被一个均匀的对角线所取代：在被旋转的坐标系中，每个通道现在都带有相同的重要性权重 $`\mathrm{tr}(C_Q)/d`$ 。

K 侧的效应是启发式的，但在实践中很重要。经过 $`R_K=U_Q H_{\mathrm{Had}}`$ 之后， $`\tilde K=KR_K`$ 的每一行都是各主方向投影 $`KU_Q`$ 的 Walsh 符号求和，每个元素的权重均为 $`\pm 1/\sqrt{d}`$ 。因此，任何单个主方向上的 per-token 离群值，其幅值被以 $`1/\sqrt{d}`$ 重新分布到全部 $`d`$ 个通道上，使 per-token 最大值大致缩小同样的倍数，并使 per-group min–max scale 进入更窄的范围。frozen 残差 $`E_K`$ 的迹变得小得多，并且在各 $`i`$ 上更均匀。付出的代价是重要性度量不再是对角的： $`R_K^\top C_Q R_K=H_{\mathrm{Had}}^\top\Lambda_Q H_{\mathrm{Had}}`$ 具有耦合各通道的非对角元素。在 per-group 量化噪声主导 $`\mathrm{tr}(E_K)`$ 的区间中， $`\mathrm{tr}(E_K)`$ 的下降胜过重要性对齐的损失。

**经验补充： $`U_Q`$ 并不会碰巧使 $`\Sigma_K`$ 对角化。** 人们可能期望，由于 $`W_Q`$ 和 $`W_K`$ 是在同一激活分布上训练得到的， $`C_Q=Q^\top Q`$ 与 $`\Sigma_K=K^\top K`$ 会共享一组特征基，这样 $`U_Q`$ 就能同时服务于 Q 侧（重要性）与 K 侧（方差）两个目标。经验上并非如此。在 Qwen3-8B 上，每层使用 2000 个校准 token，前 8 个特征向量的自对齐度 $`\sum_{k=1}^{8}\vert U_Q^{Q\top}U_Q^{K}\vert/8`$ 在 36 层中的取值范围为 0.05 到 0.15——与 $`d=128`$ 时预期的随机对齐度 $`1/\sqrt{d}\approx 0.09`$ 基本无法区分。用 $`U_Q`$ 旋转 $`\Sigma_K`$ 通常会*降低*集中在对角线上的 $`\Sigma_K`$ 能量占比（例如，第 1 层：原始为 0.90，经 $`U_Q`$ 旋转后为 0.09；第 16 层：0.16 对 0.07）。图 7 展示了一个有代表性的层。

![图 7：Qwen3-8B 的第 16 层。从左到右： $`Q^\top Q`$ 的热图； $`K^\top K`$ 的热图（相同色标）；特征值谱；两组基均按特征值降序排列时的绝对特征向量对齐度 $`\vert U_Q^\top U_K\vert`$ 。对角线明亮的对齐矩阵意味着共享特征基；观察到的均匀纹理模式表明这两组特征基几乎不相关。](images/fig7.png)

**$`U_Q`$ 的构造是稳健的**，因为两个因子针对的是不同的目标。引理 1 保证无论 $`\Sigma_K`$ 的特征基是什么，重要性度量 $`C_Q`$ 都能被精确地对角均衡，因为该引理只依赖于 $`\Lambda_Q`$ 在 $`U_Q`$ 之后的坐标系中是对角的。上文所述 $`H_{\mathrm{Had}}`$ 的 K 侧离群值抑制效应同样不要求 $`U_Q`$ 与 $`\Sigma_K`$ 的特征基对齐：无论 $`K`$ 事先处于哪一个正交基中，Walsh 符号混合都会把 per-token 离群值缩小 $`1/\sqrt{d}`$ 倍。因此，Q 侧（ $`U_Q`$ ）与 K 侧（ $`H_{\mathrm{Had}}`$ ）两个因子针对的是真正独立的目标，组合时互不干扰，而不是依赖实际上并不成立的近似 $`W_Q \approx W_K`$ 相似性。

**$`P_K`$ ：在各分组间平衡重要性。** Hadamard 混合使各通道的边缘方差均衡，但 A.5 节中的 per-group 量化器每次作用于连续的 $`G_K`$ 个通道块。在分组层面，除边缘方差之外，真正重要的是每个分组是否看到了底层重要性方向的均衡样本：一个由同样少数几个大 $`\lambda_j`$ 特征向量主导其 $`G_K`$ 个通道的分组，在统计上比通道覆盖整个 $`\lambda_j`$ 范围的分组更难量化。

OSCAR 使用置换 bit-reversal（PBR）排序。令 $`\sigma`$ 为按特征值降序的置换，即 $`\lambda_{\sigma(0)}\ge\lambda_{\sigma(1)}\ge\cdots`$ ，令 $`\beta`$ 为 $`\lbrace 0,1,\dots,d-1\rbrace`$ 上的 bit-reversal 置换。置换矩阵 $`P_K`$ 把第 $`k`$ 大特征值对应的特征向量放在位置 $`\beta(k)`$ ，即 $`(P_K)_{:,\beta(k)}=e_{\sigma(k)}`$ 。对于 $`d=128`$ ，这给出如下放置：

```math
\text{top-1}\mapsto 0,\quad \text{top-2}\mapsto 64,\quad \text{top-3}\mapsto 32,\quad \text{top-4}\mapsto 96,\quad \text{top-5..8}\mapsto 16, 80, 48, 112,\ \dots
```

bit-reversal 的决定性性质是：对任意 2 的幂分组大小 $`G \mid d`$ ，前 $`d/G`$ 个特征向量落在 $`d/G`$ 个不同的分组中，每组恰好一个；在每个更粗的二进制层级上也成立同样的递归平衡。与 Hadamard 组合后，这意味着无论部署时选择哪个分组大小 $`G_K`$ ，每个 per-group 量化块都会从重要性层级的每一级各看到一个代表。

**经验补充：误差在 attention 之后才分离。** 图 8 比较了 Qwen3-4B-Thinking-2507 上逐层的误差，既度量原始 KV 张量上的误差，也度量 attention 所消费的下游量上的误差。OSCAR 的设计目标并不是最小化 $`K`$ 或 $`V`$ 的普通欧氏重构误差，所以它的原始 K-MSE 与 V-MSE 并不总是显著小于仅做 rotation 的 baseline。差距在 attention 计算之后变得清晰得多： $`QK^\top`$ 与 $`SV`$ 中的误差大幅降低，且这一优势进一步传播到 attention 输出误差。这正是协方差目标所优化的：key rotation 与 query 侧协方差对齐，而 value rotation 与按 score 加权的 value 协方差对齐。该趋势与上文关于 $`U_K`$ 的直觉一致：使通道与 query 重要性方向对齐未必能最小化原始 K 误差，但它能直接降低乘以 $`Q`$ 之后的误差；类似地，value 的目标被选为使优势出现在经 $`S`$ 聚合之后。

![图 8：OSCAR 的优势体现在 Qwen3-4B-Thinking-2507 上 attention 所消费的量上。仅看原始 K/V 重构 MSE 无法完全解释下游质量，因为 OSCAR 并不优化原始 cache 重构。相反，它使用 query 感知与 score 感知的协方差目标，更直接地降低 $`QK^\top`$ 、 $`SV`$ 与 attention 输出的误差。子图依次为：(8a) $`K`$ MSE；(8b) $`V`$ MSE；(8c) $`QK^\top`$ MSE；(8d) $`SV`$ MSE；(8e) Attention KL；(8f) Attention-output MSE。](images/fig8.png)

> 译注：原文此处引用 $`U_K`$ ，而 A.4 全文使用的记号是 $`U_Q`$ （key 侧 rotation 由 $`C_Q`$ 的特征基给出），应是笔误。

**算例：Qwen3-4B-Thinking，第 10 层， $`d=128`$ 。** 我们在真实激活而非示意性的谱上演示这三个因子。校准样本：Qwen3-4B-Thinking-2507 的第 10 层（32 个 query head，8 个 key/value head，GQA 比例 $`=4`$ ），取 GPQA-diamond 上下文的 $`T=8000`$ 个 token。我们使用实际生产中的重要性度量——Q 侧 query 协方差，先在每个包含 4 个 query head 的 GQA 组内平均，再对全部 8 个 kv-head 平均：

```math
C_Q = \frac{1}{H_{kv}}\sum_{h=1}^{H_{kv}} \frac{1}{T\cdot g}\sum_{i\in\mathcal{G}_h} Q_i^\top Q_i,
```

解码时的 per-group min–max 量化器使用 INT2， $`G_K=64`$ （每个 head 两个分组）；我们在此刻意选取 $`G_K \lt d`$ ，使 PBR 这一步产生非平凡的效果（ $`G_K=d`$ 的退化情形见第 3 步）。我们展示的 K 激活来自 kv-head 0；共享的 rotation $`R_K=U_Q H_{\mathrm{Had}} P_K`$ 由 `compute_qqt` 产生。

**第 10 层的谱。** 对 $`C_Q=U_Q\Lambda_Q U_Q^\top`$ 做特征分解，得到各向异性但并非病态尖峰的谱（降序排列）：

```math
\lambda_{1\ldots 8} \approx (162.5,\ 85.5,\ 35.6,\ 17.4,\ 11.6,\ 7.5,\ 6.1,\ 5.0),
```

```math
\lambda_{121\ldots 128} \approx (0.24,\ 0.22,\ 0.22,\ 0.20,\ 0.18,\ 0.05,\ 0.027,\ 0.009).
```

迹为 $`\mathrm{tr}(C_Q)\approx 443`$ 。仅最大特征方向 $`\lambda_1`$ 就占迹的 36.6%，前八个占 74.7%： $`\lambda_1/\bar\lambda\approx 46.9`$ ，其中 $`\bar\lambda=\mathrm{tr}(C_Q)/d=3.46`$ 。重要性集中在一个低秩子空间中，但不像人们根据 K 自身方差所猜测的那样极端——相反，协方差 $`Q^\top Q`$ 反映的是 attention 层实际查询的内容，其集中程度比 K 的方差碰巧落在哪里要柔和。

**一个 token，全部 128 个通道，分成两个 $`G_K=64`$ 的分组。** INT2 per-group min–max 量化器对每个 token $`t`$ 、每个分组 $`g`$ ，把 scale 拟合为 $`\left(\max_{i\in g}\tilde K_{t,i}-\min_{i\in g}\tilde K_{t,i}\right)/3`$ 。我们通过打印单个典型的非 sink token（ $`t=5`$ ，kv-head 0）的全部 128 个通道来可视化量化器看到的内容，并将其排成 $`8\times 16`$ 的网格（通道 $`j`$ 位于网格位置 $`(\lfloor j/16\rfloor,\ j \bmod 16)`$ ）。水平分隔线把网格分成两个 $`G_K=64`$ 的分组：第 0–3 行为分组 0（通道 0–63），第 4–7 行为分组 1（通道 64–127）。每个矩阵都标注了各分组的 max–min。

通道基下的原始 token：

```math
K_{t,\cdot} = \begin{bmatrix}
3.42 & -0.61 & 1.59 & 0.27 & -3.14 & -0.05 & 3.55 & 1.09 & 2.05 & -1.05 & 1.86 & -0.03 & -0.42 & -0.89 & -1.54 & 2.06 \\
-1.74 & -0.15 & -0.39 & -0.89 & -0.02 & 2.55 & 0.11 & 1.79 & -0.28 & 0.25 & -1.40 & -6.09 & -1.04 & -0.12 & 0.64 & -0.95 \\
9.06 & 1.17 & 0.08 & -1.49 & 0.29 & 1.13 & 0.47 & 0.17 & 1.22 & 0.55 & 14.19 & -0.26 & -0.09 & 0.20 & 2.39 & 0.40 \\
1.09 & -0.06 & -30.62 & 0.00 & 1.03 & 0.57 & -1.30 & 2.47 & -0.11 & -0.08 & 0.56 & -0.47 & 0.45 & -0.88 & 2.31 & -1.05 \\
0.50 & 0.44 & 0.10 & -0.35 & -0.78 & 1.46 & -1.16 & 2.56 & 1.64 & -0.09 & 0.90 & 2.33 & 1.09 & 2.72 & 0.95 & 0.20 \\
1.30 & 1.82 & 0.54 & 1.27 & -1.05 & 0.50 & -4.47 & 1.20 & 0.32 & 1.36 & -0.81 & -0.04 & 2.27 & -0.77 & 0.64 & 1.27 \\
0.03 & -0.20 & 0.41 & 0.58 & 0.79 & 1.05 & 0.46 & -0.09 & 0.49 & 0.29 & -0.02 & 0.20 & 1.36 & 0.77 & -1.01 & -2.33 \\
1.19 & -1.77 & -0.01 & -0.49 & 0.47 & 0.91 & 0.42 & 0.17 & 1.38 & -0.39 & -0.00 & 0.43 & -0.98 & -0.50 & 0.17 & -0.50
\end{bmatrix}
```

分组 0：max − min = 44.81　|　分组 1：max − min = 7.19。

这两个分组极不均衡：分组 0 同时包含两个离群值（ $`j=50`$ 处的 $`-30.62`$ 与 $`j=42`$ 处的 $`14.19`$ ）；分组 1 则很温和。分组 0 的 INT2 scale 必须容纳 44.81 的范围，为少数几个极端值浪费了两个 bit，而该分组中其余约 60 个通道的量化粒度比其真实动态范围粗了一个数量级。

**第 1 步： $`\tilde K = K U_Q`$ （特征基 rotation）。** 把 $`K`$ 投影到 $`Q^\top Q`$ 的特征方向上得到：

```math
(K U_Q)_{t,\cdot} = \begin{bmatrix}
0.16 & -1.75 & 1.86 & -2.42 & 1.11 & 1.05 & -0.69 & 0.26 & 1.11 & -0.55 & 3.39 & -1.80 & 1.78 & 1.65 & -1.49 & -1.32 \\
0.05 & -0.18 & -2.00 & -1.27 & 3.20 & -1.47 & 0.31 & -1.07 & 0.87 & -1.54 & -3.78 & -0.89 & 1.60 & 1.03 & 0.50 & 0.55 \\
0.49 & 0.55 & -0.90 & -0.05 & 0.17 & 0.20 & 0.78 & -1.21 & -1.06 & -1.70 & 0.63 & 0.12 & -0.28 & 2.99 & 2.88 & -0.97 \\
-1.42 & 2.12 & -0.94 & -2.88 & 1.30 & -0.42 & 1.37 & 0.58 & -1.46 & -2.04 & 0.28 & -0.28 & -2.63 & -0.20 & -1.77 & -0.83 \\
0.50 & 0.12 & -1.19 & 0.81 & -1.90 & 0.40 & -1.31 & -0.15 & -2.31 & 1.52 & 3.20 & -0.46 & -0.77 & -0.09 & -1.34 & 1.72 \\
0.40 & -0.72 & -0.57 & 0.40 & 0.84 & -0.72 & -1.94 & -0.11 & 1.26 & 0.07 & 0.09 & -0.06 & 0.87 & -0.92 & -0.63 & 1.19 \\
-2.31 & 1.56 & 1.90 & 1.26 & 1.16 & -0.72 & -0.56 & -0.48 & 1.21 & 0.20 & -0.26 & -1.78 & 1.71 & -1.28 & 1.07 & 1.27 \\
-3.32 & 0.47 & -0.43 & -1.77 & -1.42 & 1.42 & 4.99 & -1.91 & -0.25 & -1.02 & 0.51 & -1.65 & -1.11 & -8.07 & 15.28 & 29.77
\end{bmatrix}
```

分组 0：max − min = 7.16　|　分组 1：max − min = 37.85。

原始离群值并没有被消灭，只是被重新分布到了 $`Q^\top Q`$ 特征基中。由于 $`U_Q`$ 由 $`Q^\top Q`$ 而非 $`K^\top K`$ 构成， $`j=50`$ 处的 K 尖峰不会投影到单个 $`U_Q`$ 方向上——它扩散到较低特征值的尾部，最大投影落在秩最低的特征通道上（矩阵右下角的元素：29.77、15.28、 $`-8.07`$ 等）。 $`U_Q^\top C_Q U_Q`$ 的对角线恰好是 $`\Lambda_Q`$ ，因此 per-channel 重要性现在恰好就是特征值，但 K 的方差被推入了低重要性通道，per-group 动态范围并无改善——事实上分组间的不均衡发生了翻转并且变大：分组 1 的范围从 7.19（原始）跃升到 37.85，而分组 0 的范围从 44.81 降到 7.16。此时 per-group INT2 变得更难，而不是更容易。

**第 2 步： $`\tilde K = K U_Q H_{\mathrm{Had}}`$ （Walsh-Hadamard 混合）。** 乘以标准正交的 Walsh-Hadamard 矩阵 $`H_{\mathrm{Had}}\in\mathbb{R}^{128\times 128}`$ ，把每个输出通道重写为全部 128 个特征通道的 $`\pm 1`$ 加权和（各自按 $`1/\sqrt{128}`$ 缩放）。29.77 的单通道尖峰被以混合符号分布到全部 128 个输出上：

```math
(K U_Q H_{\mathrm{Had}})_{t,\cdot} = \begin{bmatrix}
2.24 & 1.08 & -3.73 & 0.26 & -5.76 & 0.92 & 4.08 & -3.39 & -3.72 & 0.29 & 5.55 & -2.67 & 3.19 & -3.70 & -4.16 & 1.80 \\
-0.87 & 0.64 & 4.12 & -3.18 & 5.12 & 1.16 & -6.79 & 0.97 & 1.91 & -2.08 & -4.91 & 4.21 & -1.67 & 1.97 & 4.47 & -0.63 \\
-2.86 & 0.66 & 6.73 & 1.83 & 4.37 & 1.49 & -5.77 & 0.72 & 1.52 & -0.05 & -4.94 & 3.97 & -3.09 & 2.28 & 4.34 & -0.37 \\
1.90 & -1.30 & -6.06 & -1.90 & -2.58 & 3.27 & 4.18 & -3.10 & -2.31 & 0.88 & 5.04 & -2.61 & -0.07 & -1.10 & -2.17 & 4.09 \\
-3.71 & 2.31 & 6.89 & -1.79 & 1.12 & -0.12 & -5.61 & 3.44 & 4.10 & 0.85 & -3.94 & 3.17 & -3.51 & 0.62 & 7.03 & -5.15 \\
4.11 & 1.23 & -4.84 & 0.19 & -3.60 & 2.16 & 3.36 & -0.01 & -4.31 & 0.17 & 3.97 & -2.02 & 2.49 & -0.04 & -4.11 & 2.57 \\
3.72 & 2.20 & -3.51 & 1.67 & -5.30 & -0.01 & 4.53 & -2.49 & -3.30 & 0.32 & 2.06 & -4.40 & 3.14 & -1.10 & -6.54 & 1.40 \\
-2.85 & 1.72 & 5.21 & -0.32 & 4.97 & 1.00 & -5.68 & -1.24 & 3.87 & -1.45 & -5.40 & 1.67 & -4.30 & 1.20 & 3.73 & -3.39
\end{bmatrix}
```

分组 0：max − min = 13.52　|　分组 1：max − min = 13.58。

现在 128 个元素全部落在紧致的区间 $`[-6.79, 7.03]`$ 内，两个分组的动态范围相差不到 0.5%，绝对范围从 37.85（第 1 步）塌缩到 13.58——缩小为 1/2.8。重要性度量也被精确均衡：对 $`\Lambda_Q`$ 应用引理 1 预测， $`H_{\mathrm{Had}}^\top\Lambda_Q H_{\mathrm{Had}}`$ 的每个对角元素都塌缩为常数 $`\mathrm{tr}(\Lambda_Q)/d=443/128\approx 3.46`$ ，无论 $`\Lambda_Q`$ 原本多么尖峰。表 10 证实 $`\max_i (R_K^\top C_Q R_K)_{ii}/\mathrm{mean}_i(\cdot)=1.00`$ 恰好成立： $`Q^\top Q`$ 重要性中 46.9× 的峰值被压缩到 1.00×。这是第 2 步产生的关键不变量；仅就 per-group 动态范围而言，它还不比纯 Hadamard 更好（与下面的第 5 步比较）。

> 译注：此处"与下面的第 5 步比较"在原文中没有对应：算例实际只有第 1–3 步和 $`G_K=d`$ 的退化情形，可能指表 10 的最后一行或第 3 步。

**第 3 步： $`\tilde K = K U_Q H_{\mathrm{Had}} P_K`$ （置换 bit-reversal）。** $`P_K`$ 是对 128 个输出通道重新排序的置换矩阵。经过 $`U_Q H_{\mathrm{Had}}`$ 之后，每个 Walsh 输出都是全部特征通道的 $`\pm 1`$ 加权和，但这些和的方差并不相同（取决于高特征值特征向量最强烈地激活哪一个 Walsh 行）。PBR 把第 $`k`$ 大的特征向量放在 Walsh 输出下标 $`\beta(k)`$ （ $`k`$ 的 bit-reversal）处。在 $`G_K=64`$ 时，这保证前 2 个特征向量被分进两个分组（各一个），前 4 个按每四分之一各一个分布，对任意 2 的幂分组依此类推，因此不会有单个分组继承不成比例的高能量特征通道份额。

```math
(K U_Q H_{\mathrm{Had}} P_K)_{t,\cdot} = \begin{bmatrix}
2.24 & -3.71 & -2.86 & 3.72 & -0.87 & 4.11 & 1.90 & -2.85 & -3.72 & 4.10 & 1.52 & -3.30 & 1.91 & -4.31 & -2.31 & 3.87 \\
-5.76 & 1.12 & 4.37 & -5.30 & 5.12 & -3.60 & -2.58 & 4.97 & 3.19 & -3.51 & -3.09 & 3.14 & -1.67 & 2.49 & -0.07 & -4.30 \\
-3.73 & 6.89 & 6.73 & -3.51 & 4.12 & -4.84 & -6.06 & 5.21 & 5.55 & -3.94 & -4.94 & 2.06 & -4.91 & 3.97 & 5.04 & -5.40 \\
4.08 & -5.61 & -5.77 & 4.53 & -6.79 & 3.36 & 4.18 & -5.68 & -4.16 & 7.03 & 4.34 & -6.54 & 4.47 & -4.11 & -2.17 & 3.73 \\
1.08 & 2.31 & 0.66 & 2.20 & 0.64 & 1.23 & -1.30 & 1.72 & 0.29 & 0.85 & -0.05 & 0.32 & -2.08 & 0.17 & 0.88 & -1.45 \\
0.92 & -0.12 & 1.49 & -0.01 & 1.16 & 2.16 & 3.27 & 1.00 & -3.70 & 0.62 & 2.28 & -1.10 & 1.97 & -0.04 & -1.10 & 1.20 \\
0.26 & -1.79 & 1.83 & 1.67 & -3.18 & 0.19 & -1.90 & -0.32 & -2.67 & 3.17 & 3.97 & -4.40 & 4.21 & -2.02 & -2.61 & 1.67 \\
-3.39 & 3.44 & 0.72 & -2.49 & 0.97 & -0.01 & -3.10 & -1.24 & 1.80 & -5.15 & -0.37 & 1.40 & -0.63 & 2.57 & 4.09 & -3.39
\end{bmatrix}
```

分组 0：max − min = 13.82　|　分组 1：max − min = 9.36。

这 128 个值的集合与第 2 步相同——只是列下标位置被打乱了——但 $`P_K`$ 把大部分高幅值元素（ $`\lbrace 7.03, -6.54, -6.79, -6.06, 6.89, 6.73, \dots\rbrace`$ ）聚集到了分组 0（第 0–3 行），并让分组 1（第 4–7 行）留下了紧得多的 $`[-5.15, 4.21]`$ 范围。在这个特定 token 上，PBR 使一个分组的动态范围略有增大（ $`13.52\to 13.82`$ ），同时缩小了另一个（ $`13.58\to 9.36`$ ）；较紧的那个分组的残差下降为 $`(9.36/13.58)^2\approx 0.48`$ ，而较松的分组基本不变。在全部 $`T=8000`$ 个 token 上平均，这种聚集效应把平均 per-group max–min 从 13.40（ $`U_Q H_{\mathrm{Had}}`$ ）降到 11.58（OSCAR），对应于 $`\mathrm{tr}(E_K)`$ 的 1.23× 缩减（ $`208\to 169`$ ）。在这一层，相对仅 $`U_Q H_{\mathrm{Had}}`$ 而言，PBR 贡献了 OSCAR 量化残差改善的大部分； $`U_Q H_{\mathrm{Had}}`$ 的作用是让引理 1 生效，从而使重要性度量被精确均衡（max/mean $`=1.00`$ ）。

**退化情形（ $`G_K=d`$ ）：纯 Hadamard，QuaRot 风格。** 一个自然的更简单替代方案是完全舍去 $`U_Q`$ ，仅用 $`H_{\mathrm{Had}}`$ 做 rotation：

```math
(K H_{\mathrm{Had}})_{t,\cdot} = \begin{bmatrix}
2.20 & -0.20 & 3.44 & 2.25 & -1.33 & 2.33 & 3.83 & 2.71 & -2.34 & -5.96 & 4.20 & 5.20 & -3.46 & -0.77 & 4.42 & 4.48 \\
7.15 & 5.23 & -4.17 & -3.54 & 5.85 & 5.28 & -3.61 & -1.41 & 1.05 & 3.94 & -1.22 & -2.85 & 1.48 & 1.03 & 2.05 & -0.46 \\
1.02 & -1.19 & -2.61 & -2.01 & 0.93 & 3.00 & -1.01 & -3.19 & 3.09 & 2.20 & -5.85 & -5.58 & 4.90 & 3.06 & -4.39 & -3.55 \\
-3.07 & -3.65 & 0.48 & 4.83 & -3.59 & -2.92 & 3.38 & 5.09 & -2.81 & -0.89 & 1.22 & 0.46 & -3.49 & -2.21 & 2.88 & 0.84 \\
-1.53 & 1.03 & 0.94 & 0.19 & -2.30 & 0.20 & 5.16 & 1.89 & -1.37 & -3.52 & 4.74 & 4.87 & -3.51 & -4.25 & 4.14 & 5.80 \\
5.48 & 5.35 & -4.44 & -1.88 & 7.12 & 5.46 & -1.44 & -2.71 & 1.37 & 3.77 & 0.45 & -2.59 & 3.21 & 2.03 & -0.67 & 0.81 \\
-1.55 & 2.51 & -2.80 & -3.34 & 0.29 & 1.81 & -2.03 & -0.88 & 5.68 & 4.70 & -6.89 & -5.69 & 1.38 & 1.07 & -4.79 & -2.27 \\
-3.94 & -4.43 & 2.41 & 5.23 & -2.12 & -5.19 & 2.62 & 2.32 & -1.78 & -2.21 & 0.40 & 0.43 & -0.79 & -1.48 & 1.86 & 2.20
\end{bmatrix}
```

分组 0：max − min = 13.12　|　分组 1：max − min = 14.01。

单独的 Hadamard 混合就能使两个分组均衡（ $`13.12\approx 14.01`$ ），在这个 token 上给出与 $`U_Q H_{\mathrm{Had}}`$ （第 2 步）相当的 per-group 动态范围。关键的结构性差别在于重要性度量： $`C_Q`$ 在通道基中不是对角的，所以引理 1 不适用于 $`H_{\mathrm{Had}}^\top C_Q H_{\mathrm{Had}}`$ 。我们测得 max/mean $`=1.72`$ 而不是 1.00——重要性下限没有被均衡。

表 10：Qwen3-4B-Thinking 第 10 层，kv-head 0， $`d=128`$ ，INT2 per-group（ $`G_K=64`$ ，每个 head 两个分组）， $`T=8000`$ 个 token。 $`C_Q=Q^\top Q`$ 在 GQA 组上平均（生产设置）。 $`\max\vert\tilde K\vert`$ 是全部 $`T\times d`$ 个位置中的最大元素；per-group max–min 为 $`\mathbb{E}_t\left[\max_{i\in g}\tilde K_{t,i}-\min_{i\in g}\tilde K_{t,i}\right]`$ 在两个 $`G_K=64`$ 分组上的平均。"importance" 一列度量被旋转后的重要性度量对角线有多尖峰（1.00 表示所有通道同等重要；当 $`C_Q`$ 被 $`U_Q`$ 预先对角化时，引理 1 会强制得到这一结果）。 $`\mathrm{tr}(E_K)`$ 是未加权的 INT2 残差。当 $`G_K=d=128`$ （每个 head 一个分组）时，置换 $`P_K`$ 是空操作，OSCAR 退化为 $`U_Q H_{\mathrm{Had}}`$ ；我们在此刻意使用 $`G_K=64`$ ，使 PBR 这一步产生非平凡的效果。原文中的粗体条目是正文引用到的极值。

| Rotation $`R_K`$ | 量化器看到的 $`\tilde K = K R_K`$ ： $`\max\vert\tilde K\vert`$ | per-group max–min（ $`G_K=64`$ ） | importance $`\max_i (R_K^\top C_Q R_K)_{ii}/\mathrm{mean}_i(\cdot)`$ | INT2 残差 $`\mathrm{tr}(E_K)`$ |
|---|---|---|---|---|
| $`I`$ （无 rotation） | 36.3 | 25.7 | 43.0 | 233 |
| $`H_{\mathrm{Had}}`$ （纯 Hadamard，QuaRot 风格） | 11.1 | 13.3 | 1.72 | 206 |
| $`U_Q`$ （仅特征基） | 29.4 | 22.4 | 46.9 | 1354 |
| $`U_Q H_{\mathrm{Had}}`$ | 7.46 | 13.4 | 1.00 | 208 |
| $`U_Q H_{\mathrm{Had}} P_K`$ （OSCAR） | 7.46 | 11.6 | 1.00 | 169 |

两个"量化器看到的内容"列使 OSCAR 在量化残差上的优势变得具体。纯 Hadamard 把 per-group max–min 从 25.7（原始）降到 13.3（1.9×）；OSCAR 进一步降到 11.6（相对原始为 2.2×）。由于 INT2 残差与动态范围的平方成比例， $`\mathrm{tr}(E_K)`$ 之比理应为 $`(25.7/11.6)^2\approx 4.9`$ 与 $`(13.3/11.6)^2\approx 1.3`$ ，与经验值 $`233/169=1.4`$ 和 $`206/169=1.2`$ 相符（经验比值小于动态范围的平方，是因为残差的 per-token 相关结构也有影响；该关系只是成比例，并不精确）。在这一层，相对 $`U_Q H_{\mathrm{Had}}`$ ，PBR 单独就贡献了 OSCAR 优势的大部分（ $`\mathrm{tr}(E_K)`$ ： $`208\to 169`$ ，1.23×）。importance 一列讲的是正交的另一面：只有 $`U_Q H_{\mathrm{Had}}`$ 与 OSCAR 两行达到 max/mean $`=1.00`$ ，即引理 1 所预测的精确对角均衡；单独的纯 Hadamard 把它留在 1.72，而原始 / 仅 $`U_Q`$ 则留在 43–47。

> 译注：正文称 $`\mathrm{tr}(E_K)`$ 比值与 $`(25.7/11.6)^2\approx 4.9`$ "相符"于经验值 $`233/169=1.4`$ ，二者实际差距很大（4.9 对 1.4），原文用"只成比例、不精确"作了解释；另外 $`U_Q`$ 单独一行 $`\mathrm{tr}(E_K)=1354`$ 远大于其他行，与"per-group max–min 仅 22.4"的幅度相比显得偏大，原文未解释。

**小结。** 这三个因子不可互换，各自提供其他因子无法提供的保证：

- $`U_Q`$ 通过对角化 $`C_Q`$ 来暴露重要性谱，使每个通道的重要性恰好等于 $`\lambda_j`$ 。单独使用它，在真实激活上会让 per-group 动态范围变差，因为 K 的方差被推入低重要性方向，而不是被抹平。
- $`H_{\mathrm{Had}}`$ 与 $`U_Q`$ 组合后，借助引理 1 把重要性度量的对角线均衡为常数 $`\mathrm{tr}(C_Q)/d`$ （max/mean $`=1.00`$ 精确成立）。若缺少 $`U_Q`$ 这一预步骤（单独使用纯 Hadamard），重要性度量不会被均衡（此处 max/mean $`=1.72`$ ），因此取决于层 / token 分布，任何单个被旋转通道中的量化误差都可能不成比例地落在 $`C_Q`$ 的某个高重要性方向上。
- $`P_K`$ 确保对任意 2 的幂分组大小 $`G_K \lt d`$ ，重要性层级在各分组之间被递归地平衡。在真实激活上，OSCAR 相对 $`U_Q H_{\mathrm{Had}}`$ 的经验 $`\mathrm{tr}(E_K)`$ 降低，大部分即来自这里。当 $`G_K=d`$ 时，它只是单个分组内部的列置换，不起作用；PBR 这一步仅对更细的分组严格有益。

value 一侧的同样三因子构造定义为 $`R_V=U_S H_{\mathrm{Had}} P_V`$ ，其中以 $`C_S=V^\top S^\top S V`$ （按 attention score 加权的 value 协方差）代替 $`C_Q`$ 。

### A.5 Scale 确定与 per-token clipping 细节

量化在式 (3) 的复合 rotation 之后进行。在解码步 $`t`$ ，key 和 value 行首先被映射到被旋转的坐标中：

```math
\tilde k_t = k_t R_K, \qquad \tilde v_t = v_t R_V.
```

在量化之前，实现对 key 和 value 分别施加 token-wise 的百分位 clipping。给定 clip 比例 $`\rho_K, \rho_V \in (0,1]`$ ，定义

```math
\tau_t^{(K)} = \mathrm{quantile}_{\rho_K}\left(\lbrace \vert\tilde k_{t,c}\vert \rbrace_{c=1}^{d}\right), \qquad \tau_t^{(V)} = \mathrm{quantile}_{\rho_V}\left(\lbrace \vert\tilde v_{t,c}\vert \rbrace_{c=1}^{d}\right).
```

被 clip 的行为

```math
\tilde k_t^{\mathrm{clip}} = \mathrm{clip}\left(\tilde k_t,\ -\tau_t^{(K)},\ \tau_t^{(K)}\right), \qquad \tilde v_t^{\mathrm{clip}} = \mathrm{clip}\left(\tilde v_t,\ -\tau_t^{(V)},\ \tau_t^{(V)}\right).
```

在当前实现中，默认 clip 比例由被旋转的校准激活离线校准得到，结果为 $`(\rho_K, \rho_V) = (0.96, 0.92)`$ 。

对于 key，默认实现使用非对称 INT2 量化，可选地沿通道维度分组。令 $`b=2`$ ， $`q_{\max}=2^b-1=3`$ 。对被 clip 的旋转后 key 行的一个分组 $`g`$ ，记

```math
\tilde k_{t,g}^{\mathrm{clip}} \in \mathbb{R}^{1\times G_K},
```

其中 $`G_K`$ 为 key 量化分组大小。实现对每个 token 和每个分组计算动态 min–max scale 与 zero point：

```math
a_{t,g}^{(K)} = \min_c \tilde k_{t,g,c}^{\mathrm{clip}}, \qquad b_{t,g}^{(K)} = \max_c \tilde k_{t,g,c}^{\mathrm{clip}},
```

```math
s_{t,g}^{(K)} = \frac{b_{t,g}^{(K)} - a_{t,g}^{(K)}}{q_{\max}}, \qquad z_{t,g}^{(K)} = -\frac{a_{t,g}^{(K)}}{s_{t,g}^{(K)}}.
```

于是，量化后与反量化后的 key 分组为

```math
Q^{+}\left(\tilde k_{t,g}^{\mathrm{clip}}\right) = \mathrm{clip}\left(\lfloor \tilde k_{t,g}^{\mathrm{clip}} / s_{t,g}^{(K)} + z_{t,g}^{(K)} \rceil,\ 0,\ q_{\max}\right),
```

以及

```math
Q\left(\tilde k_{t,g}^{\mathrm{clip}}\right) = Q^{-}\left(Q^{+}\left(\tilde k_{t,g}^{\mathrm{clip}}\right)\right) = s_{t,g}^{(K)}\left(Q^{+}\left(\tilde k_{t,g}^{\mathrm{clip}}\right) - z_{t,g}^{(K)}\right).
```

因此，与固定的 Frobenius 范数 scale 不同，key 的 scale 是根据被 clip 的旋转后 key 行动态计算的，对每个 token 和每个分组相互独立。在我们的默认配置中， $`G_K=64`$ 。

value 使用相同的仿射非对称 INT2 量化规则。对被 clip 的旋转后 value 行的一个分组 $`g`$ ，记

```math
\tilde v_{t,g}^{\mathrm{clip}} \in \mathbb{R}^{1\times G_V},
```

其中 $`G_V`$ 为 value 量化分组大小。实现计算

```math
a_{t,g}^{(V)} = \min_c \tilde v_{t,g,c}^{\mathrm{clip}}, \qquad b_{t,g}^{(V)} = \max_c \tilde v_{t,g,c}^{\mathrm{clip}},
```

```math
s_{t,g}^{(V)} = \frac{b_{t,g}^{(V)} - a_{t,g}^{(V)}}{q_{\max}}, \qquad z_{t,g}^{(V)} = -\frac{a_{t,g}^{(V)}}{s_{t,g}^{(V)}}.
```

量化后与反量化后的 value 分组为

```math
Q^{+}\left(\tilde v_{t,g}^{\mathrm{clip}}\right) := \mathrm{clip}\left(\lfloor \tilde v_{t,g}^{\mathrm{clip}} / s_{t,g}^{(V)} + z_{t,g}^{(V)} \rceil,\ 0,\ q_{\max}\right),
```

```math
Q\left(\tilde v_{t,g}^{\mathrm{clip}}\right) := s_{t,g}^{(V)}\left(Q^{+}\left(\tilde v_{t,g}^{\mathrm{clip}}\right) - z_{t,g}^{(V)}\right).
```

最后，在被旋转坐标中完成量化–反量化之后，近似值被映射回原坐标系：

```math
\hat k_t = Q\left(\tilde k_t^{\mathrm{clip}}\right) R_K^\top, \qquad \hat v_t = Q\left(\tilde v_t^{\mathrm{clip}}\right) R_V^\top.
```

### A.6 定理 1 的证明

我们先证明 key 侧的结论。行向量 rotation 约定给出 frozen-error surrogate

```math
\tilde{\mathcal{L}}_K(R_k) = \mathrm{tr}(R_k^\top C_Q R_k E_K), \qquad R_k^\top R_k = I_d,
```

其中

```math
C_Q = U_Q\Lambda_Q U_Q^\top, \qquad \Lambda_Q = \mathrm{diag}(\lambda_1,\dots,\lambda_d), \qquad \lambda_1\ge\cdots\ge\lambda_d\ge 0,
```

且

```math
E_K = \mathrm{diag}(\mu_1,\dots,\mu_d), \qquad \mu_1\le\cdots\le\mu_d.
```

这里 $`E_K`$ 被视为固定的 frozen 残差协方差矩阵。令 $`R_k = U_Q Z`$ ， $`Z^\top Z = I_d`$ 。代入目标函数得

```math
\tilde{\mathcal{L}}_K(R_k) = \mathrm{tr}(Z^\top U_Q^\top C_Q U_Q Z E_K) = \mathrm{tr}(Z^\top \Lambda_Q Z E_K).
```

记 $`Z=(z_{ij})`$ ，则

```math
(Z^\top \Lambda_Q Z)_{ii} = \sum_{j=1}^{d}\lambda_j z_{ji}^2.
```

因此，

```math
\tilde{\mathcal{L}}_K(R_k) = \sum_{i=1}^{d}\sum_{j=1}^{d}\mu_i\lambda_j z_{ji}^2. \qquad (4)
```

由于 $`Z`$ 是正交的，矩阵 $`W=(w_{ji})`$ （ $`w_{ji}=z_{ji}^2`$ ）是双随机矩阵。因此式 (4) 是 Birkhoff 多面体上的线性函数，其最小值在置换矩阵处取得。于是，

```math
\min_{R_k^\top R_k = I_d}\tilde{\mathcal{L}}_K(R_k) = \min_{\Pi\in\mathcal{P}_d}\mathrm{tr}(\Pi^\top\Lambda_Q\Pi E_K),
```

其中 $`\mathcal{P}_d`$ 表示 $`d\times d`$ 置换矩阵的集合。由重排不等式，由于

```math
\lambda_1\ge\cdots\ge\lambda_d \quad\text{且}\quad \mu_1\le\cdots\le\mu_d,
```

最小值在最大的 $`\lambda_j`$ 与最小的 $`\mu_i`$ 配对时取得。这由恒等置换实现。因此，一个最小化解为 $`Z=I_d`$ ，从而 $`R_k=U_Q`$ 。

value 侧的证明完全相同。value 的 surrogate 为

```math
\tilde{\mathcal{L}}_V(R_v) = \mathrm{tr}(R_v^\top C_S R_v E_V), \qquad R_v^\top R_v = I_d,
```

其中

```math
C_S = U_S\Lambda_S U_S^\top, \qquad \Lambda_S = \mathrm{diag}(\nu_1,\dots,\nu_d), \qquad \nu_1\ge\cdots\ge\nu_d\ge 0,
```

且

```math
E_V = \mathrm{diag}(\eta_1,\dots,\eta_d), \qquad \eta_1\le\cdots\le\eta_d.
```

同样地， $`E_V`$ 被视为固定的 frozen 残差协方差矩阵。令 $`R_v = U_S Z_V`$ ， $`Z_V^\top Z_V = I_d`$ 。则

```math
\tilde{\mathcal{L}}_V(R_v) = \mathrm{tr}(Z_V^\top U_S^\top C_S U_S Z_V E_V) = \mathrm{tr}(Z_V^\top\Lambda_S Z_V E_V).
```

记 $`Z_V=(\zeta_{ij})`$ ，得到

```math
\tilde{\mathcal{L}}_V(R_v) = \sum_{i=1}^{d}\sum_{j=1}^{d}\eta_i\nu_j\zeta_{ji}^2.
```

和之前一样， $`(\zeta_{ji}^2)`$ 是双随机矩阵。因此最小值在置换矩阵处取得。由于

```math
\nu_1\ge\cdots\ge\nu_d \quad\text{且}\quad \eta_1\le\cdots\le\eta_d,
```

重排不等式表明恒等置换是最优的。于是一个最小化解为 $`Z_V=I_d`$ ，从而 $`R_v=U_S`$ 。这证明了两个结论。 $`\square`$

### A.7 定理 1 中 surrogate 目标的合理性

为论证定理 1 中的 surrogate 目标，我们从量化 key 和 value 所诱导的下游 attention 误差出发。对于 key 分支，校准集上的经验 logit 失真为

```math
\ell_K(R_k) = \sum_{i=1}^{N}\sum_{j=1}^{i}\left[q_i(k_j-\hat k_j)^\top\right]^2,
```

其中 $`\hat k_j = Q(k_j R_k)R_k^\top`$ 。将被旋转的量化残差写为

```math
e_j^{(K)}(R_k) := Q(k_j R_k) - k_j R_k,
```

则 $`\hat k_j - k_j = e_j^{(K)}(R_k)R_k^\top`$ ，从而

```math
\ell_K(R_k) = \sum_{j=1}^{N} e_j^{(K)}(R_k)\,R_k^\top C_j R_k\, e_j^{(K)}(R_k)^\top, \qquad C_j := \sum_{i=j}^{N} q_i^\top q_i.
```

为得到易于处理的目标，我们用全局 query 目标协方差

```math
C_Q = \frac{1}{N}\sum_{i=1}^{N} q_i^\top q_i
```

来近似与位置相关的矩阵 $`C_j`$ 。定义 frozen 残差协方差（其中 $`R_k`$ 固定）

```math
E_K := \sum_{j=1}^{N} e_j^{(K)}(R_k)^\top e_j^{(K)}(R_k),
```

则 key 侧的 frozen-error 目标（至多相差常数归一化因子 $`\frac{1}{N}`$ ）变为

```math
\tilde{\mathcal{L}}_K(R_k) = \mathrm{tr}(R_k^\top C_Q R_k E_K).
```

在类似的近似下，value 侧的下游误差被启发式地表示为 frozen-error surrogate

```math
\tilde{\mathcal{L}}_V(R_v) = \mathrm{tr}(R_v^\top C_S R_v E_V).
```

在长校准序列上，显式构造完整的 $`T\times T`$ attention 矩阵 $`S`$ 代价很高，我们的实现用一个流式 score 能量估计量来近似 $`C_S^\star = V^\top S^\top S V`$ ：它用 $`w_{t,h} = k_{t,h} C_{Q,h} k_{t,h}^\top`$ 对 KV head $`h`$ 的每个 value 行 $`v_{t,h}`$ 加权，并累加

```math
C_S = \frac{1}{H_{kv}}\sum_{h=1}^{H_{kv}} \frac{\sum_t w_{t,h}\, v_{t,h}^\top v_{t,h}}{\sum_t w_{t,h}}.
```

### A.8 对角残差假设的经验检验

为评估部署的量化器在多大程度上满足定理 1 中的对角残差假设，我们在 Qwen3-4B-Thinking-2507 的全部 36 层上，使用部署的带 clipping、分组、非对称 INT2 路径（ $`\epsilon`$ 相对于 clipping 之前的旋转激活度量，从而包含 clipping 误差），测量了被旋转坐标下的未中心化残差二阶矩 $`E = \mathbb{E}[\epsilon^\top\epsilon]`$ 。表 11 报告了以下各量的层均值：非对角 Frobenius 比 $`r = \|E - \mathrm{diag}(E)\|_F / \|E\|_F`$ 、对角平方 Frobenius 能量占比 $`1-r^2`$ ，以及最大/均值对角比。在完整的 OSCAR rotation（ $`UHP`$ ）下，key 残差能量的 98.4% 与 value 残差能量的 95.5% 位于对角线上，最大/均值对角比分别降至 1.27 和 1.09，这支持把对角 surrogate 作为合理的一阶近似，同时也确认了残差取决于 rotation。

表 11：部署的 INT2 量化器的残差二阶矩诊断，在 Qwen3-4B-Thinking-2507 的全部 36 层上取平均。

| 统计量 | Keys $`I`$ | Keys $`U`$ | Keys $`UHP`$ | Values $`I`$ | Values $`U`$ | Values $`UHP`$ |
|---|---|---|---|---|---|---|
| Off-diagonal ratio $`r`$ | 0.248 | 0.218 | 0.126 | 0.301 | 0.165 | 0.213 |
| Diagonal energy $`1-r^2`$ | 93.8% | 95.2% | 98.4% | 90.9% | 97.3% | 95.5% |
| Max/mean diagonal | 38.38 | 42.29 | 1.27 | 6.66 | 13.82 | 1.09 |

## B 算法流程与服务过程

算法 1 给出了我们实验和 SGLang 实现中使用的具体 OSCAR 流程。

### B.1 分组查询 attention 与下标约定

令 $`H_q`$ 与 $`H_{kv}`$ 分别表示 query head 数与 KV head 数， $`g=H_q/H_{kv}`$ 为 GQA 组大小， $`\mathcal{G}_h`$ 为共享 KV head $`h`$ 的 $`g`$ 个 query head。对每个 KV head $`h`$ ，我们计算 $`C_{Q,h} = \frac{1}{Tg}\sum_{i\in\mathcal{G}_h} Q_i^\top Q_i`$ ，把 $`C_{Q,h}`$ 在该层的 $`H_{kv}`$ 个 head 上取平均得到 $`C_Q`$ ，并类似地对按 score 加权的 value 二阶矩取平均得到 $`C_S`$ （表 12）。每层存储一个 $`d\times d`$ 的 key rotation $`R_K`$ 与一个 $`d\times d`$ 的 value rotation $`R_V`$ ，并在其各 KV head 之间共享，从而保持运行时的 GQA head 映射不变。key 在 RoPE 之后旋转，query 用 $`R_K`$ 旋转，使得 $`q_t R_K (k_j R_K)^\top = q_t k_j^\top`$ ，而 $`R_V`$ 被折叠进 $`W_V`$ 与 $`W_O`$ 。对于 bit-reversal 置换 $`P_{\mathrm{br}}`$ [28, 29]，令 $`\beta(i)`$ 为对 $`i\in\lbrace 0,\dots,d-1\rbrace`$ 的 $`\log_2 d`$ 个二进制位取反；在特征向量按特征值降序 $`\sigma`$ 排列的情况下， $`P_{\mathrm{br}}`$ 把坐标 $`\sigma(i)`$ 放在下标 $`\beta(i)`$ 处。

**算法 1：OSCAR 校准、prefill 与 decode**（原文伪代码，逐行翻译注释，符号保持原样）

```text
 1: 超参数：sink 长度 S0，recent 窗口 W，块大小 G=128，位宽 b=2
 2: 状态：BF16 sink/recent cache，旋转后的 BF16 staging cache，打包的 INT2 history cache
 3: procedure Calibrate(D)
 4:   for each layer and KV head do
 5:     Q, K, V <- ForwardDump(D)
 6:     S <- softmax_row(Q K^T / sqrt(d) + M)
 7:     C_K <- (1/N) sum_n q_n^T q_n
 8:     C_S <- (1/N) V^T S^T S V
 9:     U_Q <- EigVec(C_K), U_S <- EigVec(C_S)
10:     R_K <- U_Q H_Had P_br, R_V <- U_S H_Had P_br
11:     c_K, c_V <- CalibrateClip(K R_K, V R_V)
12:   end for
13:   return {R_K, R_V, c_K, c_V}
14: end procedure
15: procedure Prefill(X)
16:   Q, K, V <- Forward(X)
17:   K~ <- K R_K, V~ <- V R_V          {写入 prefill 之前先旋转}
18:   Cache_sink <- (K, V)[:S0]
19:   Cache_recent <- (K, V)[-W:]
20:   for i = S0 to |X| - W - 1 do
21:     QuantizeAndWrite(K~_i, V~_i, i)
22:   end for
23: end procedure
24: procedure DecodeStep(x_t)
25:   q_t, k_t, v_t <- Forward(x_t)
26:   k~_t <- k_t R_K, v~_t <- v_t R_V
27:   将 (k_t, v_t) 追加到 Cache_recent；将 (k~_t, v~_t) 追加到 rotated staging
28:   if |Cache_recent| > W then
29:     (k~_j, v~_j) <- PopOldestRotatedStaging()
30:     QuantizeAndWrite(k~_j, v~_j, j)
31:   end if
32:   K^_hist, V^_hist <- DequantHistory(Cache_INT2)
33:   K^_hist <- K^_hist R_K^T, V^_hist <- V^_hist R_V^T
34:   K_all, V_all <- Concat(Cache_sink, K^_hist, Cache_recent)
35:   o_t <- softmax(q_t K_all^T / sqrt(d) + M) V_all
36:   return o_t
37: end procedure
38: function QuantizeAndWrite(k~, v~, i)
39:   k_bar <- clip(k~, c_K), v_bar <- clip(v~, c_V)
40:   K+_i <- AffineINT2(k_bar, G), V+_i <- AffineINT2(v_bar, G)
41:   Cache_INT2[i] <- (K+_i, V+_i, scale, zero)
42: end function
```

> 译注：算法 1 第 7 行把 key 侧目标协方差记作 $`C_K`$ ，而正文与附录其他处记作 $`C_Q`$ （ $`=\frac{1}{N}\sum_n q_n^\top q_n`$ ）；二者指同一对象。另外，第 5–6 行的 attention 掩码 $`M`$ 在正文中未定义（应为因果 mask）。

## C 相关工作

**KV cache 压缩。** KV cache 已成为训练后压缩的主要目标，因为它的内存占用随上下文长度和 batch size 同时增长。一类工作通过驱逐、预算化保留、attention sink 保留或基于显著性的精度分配来减少或重新排定缓存内容的优先级，例如 H2O、SnapKV、PyramidKV、StreamingLLM 和 ZipCache [1, 47, 48, 18, 19, 49]。另一些系统通过低秩结构或跨层共享来压缩 cache，包括 GEAR、PALU、xKV 和 MatryoshkaKV [50–53]。还有一类方法保留所有 token 但降低被缓存张量的精度，这是与 OSCAR 最接近的设定。KIVI、KVQuant 和 WKVQuant 研究低比特 KV 存储，并指出 channel-wise 离群值（尤其是 key 中的）是激进量化的核心障碍 [20, 4, 5]。这些方法表明 KV 量化可以是精确的，但它们也留下了一个开放问题：在不改变服务布局的前提下，精度最多能降低到什么程度。

**2-bit KV 量化。** 将 KV cache 量化推进到 2 bit 通常需要在朴素取整之外加入额外结构。SKVQ 以更高精度保留最近的滑动窗口，并把通道重排与带 clipping 的动态量化结合起来 [21]。Kitty 将敏感的 key cache 通道提升到更高精度，并与一个 residual cache 结合 [6]，而 PM-KVQ 针对长 CoT 模型使用渐进式混合精度与分块内存分配 [54]。相关的混合精度分析还认为，在固定内存预算下，key 通常应当比 value 获得更多精度 [55]。RotateKV 为 2-bit KV 量化使用对离群值敏感的自适应 rotation [7]。这些方法提高了精度，但它们所使用的 channel-wise 精度、residual buffer、渐进式比特分配或自适应布局，可能使其与 paged KV cache 服务和 fused 解码 kernel 的集成变得复杂。相比之下，OSCAR 以固定的 token-wise 变换和统一的 paged 布局瞄准同样的 INT2 区间，使量化路径可以融合进生产环境的服务中。

**基于 rotation 的量化。** 正交变换是在不改变张量形状的前提下使低比特量化更精确的有吸引力的方式。QuaRot、HALO 和 HOT 表明，rotation 可以降低离群值集中度、重新分配激活能量并改善低比特取整行为 [9, 56–58, 12]，而 DuQuant 与 MixQuant 将块 rotation 与通道置换结合起来，以在各块之间平衡离群值质量 [59, 60]。在 KV cache 设定中，TurboQuant 发展了一种与数据无关的在线向量量化方法，基于随机 rotation、per-coordinate 的 Lloyd–Max 量化以及 QJL 风格的残差编码 [44]。KVLinC 将 Hadamard rotation 与轻量线性校正结合，以降低激进 KV 量化下的 attention 误差 [61]。OSCAR 遵循同样宽泛的 rotation 原则，但追问的是：对 INT2 KV cache 量化而言，什么样的 rotation 目标才是合适的。[11] 利用学习得到的 rotation 在 4-bit 下有效缓解了离群值，但在极端的 INT2 水平下会崩溃，因为它的 rotation 无法与下游 attention 所消费的实际协方差结构对齐。此外，它主要关注理论上的算法收益，缺乏在现代服务框架中真实部署所需的自定义 kernel 与系统级集成。

**协方差感知的校准。** 一类相关工作使用校准数据或协方差信息来选择量化或压缩的方向。在权重–激活量化方面，GPTQ 和 QuIP 使用 Hessian 信息指导低比特取整 [31, 27]，WUSH 则根据权重和激活的二阶矩推导闭式的自适应变换 [62]；在低秩压缩方面，Drone、ASVD、SVD-LLM、SVD-LLMv2 和 CorDA 使用校准激活或数据感知的统计量来指导分解 [63–67]。在 KV cache 方面，HaPPI、CARE、RecalKV 和 CommonKV 对 key 与 value 应用协方差或 Hessian 感知的分解，用于 KV 侧的投影或压缩 [68–71]。SmoothQuant、AWQ、GPTQ 和 OmniQuant 等训练后量化方法同样在部署之前使用校准数据来估计 scale、等价变换、clipping 阈值或二阶 surrogate [30, 72, 31, 73]。OSCAR 将这一校准范式专门化到 attention：它估计由下游 attention 诱导的目标协方差（ $`Q^\top Q`$ 与按 score 加权的 $`V`$ ），而不是原始 cache 重构矩（ $`K^\top K`$ 、 $`V^\top V`$ ），并用它们为 paged INT2 KV 服务导出固定的、post-RoPE 的正交 rotation 和 clip 阈值（表 13）。

表 12：校准量的形状与约定（ $`T`$ ：校准 token 数， $`d`$ ：head 维度）。

| 量 | 形状 | 约定 |
|---|---|---|
| $`Q_i`$ | $`T\times d`$ | post-RoPE query head $`i\in\mathcal{G}_h`$ |
| $`K_h, V_h`$ | $`T\times d`$ | KV head $`h`$ 的 post-RoPE key 与 value |
| $`C_{Q,h}, C_Q, C_S`$ | $`d\times d`$ | 校准二阶矩目标 |
| $`R_K, R_V`$ | $`d\times d`$ | 每层一对，在 KV head 之间共享 |

表 13：OSCAR 与代表性低比特量化器的比较。

| 方法 | 张量 | 变换（统计量） | 粒度 | 比特 | 运行时布局 / 开销 |
|---|---|---|---|---|---|
| KIVI [20] | KV | none | K per-channel, V per-token | 2 | FP residual buffer |
| Kitty [6] | KV | none (channel sensitivity) | per-channel boost | ≈2.4 | mixed-width channels |
| TurboQuant [44] | KV | random rotation | per-coordinate Lloyd–Max | 2.5–4 | QJL residual |
| QuaRot [9] | W/A/KV | randomized Hadamard | per-token group | 4 | online Hadamard |
| SpinQuant [11] | W/A/KV | learned rotation (training) | per-token group | 4 | online Hadamard |
| DuQuant, MixQuant [59, 60] | W/A | rotation + permutation | per-channel/token | 4 | merged into weights |
| WUSH [62] | W/A | non-orthogonal (W, X moments) | block | 4 | fused block transform |
| OSCAR (ours) | KV | $`U H_{\mathrm{Had}} P_{\mathrm{br}}`$ ($`Q^\top Q`$, score-weighted $`V`$) | per-token group | 2 | fused into writes and $`W_V, W_O`$; paged |

## D 讨论

**局限性。** 我们的理论分析在明确的假设下（附录 A）解释了为什么所提出的协方差目标 rotation 在 frozen-error surrogate 下是最优的，但它还不是对完整自回归解码过程最优性的完整证明。缩小这一差距——例如证明校准估计量何时对真实的 attention 目标是无偏或最优的——是未来工作的重要方向。我们还专注于 INT2 KV cache 量化，没有探索其他数值格式或混合格式设计，例如 NVFP4、不同的权重精度，或权重/KV 精度组合，这些可能带来不同的精度–系统权衡。同样，OSCAR 对量化的历史 token 使用固定位宽，没有研究 per-token 比特分配或思考自适应的 token 精度，而 ThinKV 等近期工作表明这些对长推理 trace 可能有用 [74]。在系统方面，我们的实现面向 H100 GPU 上 SGLang 风格的 paged 服务；要弄清其他硬件（如 B200）上的最佳 kernel 设计，还需要额外的调优。最后，OSCAR 与 channel-wise 或混合精度方法是正交的：在 channel-wise 方案内部应用 attention 感知/Hadamard rotation 可能进一步提高精度，但在保持高效服务布局的同时把这些想法结合起来仍是开放问题。

**更广泛的影响。** OSCAR 降低了 KV cache 内存和服务成本，这可以使长上下文 LLM 推理更易获得、更节能。与此同时，更便宜的长上下文推理也可能降低部署强大生成模型的成本，其中包括存在滥用风险的应用；OSCAR 并未引入新的模型能力，但应当与底层 LLM 采用相同的安全与使用管控来部署。

## E 补充实验结果

### E.1 补充的动机性图

跨层的更多激活分布见图 9 和图 10。

![图 9：attention 感知的 rotation 使历史 token 的激活更易于量化（第 10 层，Head 0）。Hadamard 混合通过把能量分散到各通道来抹平原始激活尖峰。OSCAR 更进一步：目标协方差把对 attention 重要程度不同的方向分离开，随后 Hadamard 变换再把每一部分混合到更均匀的范围内。图中为 Qwen3-8B 第 10 层 head 0、历史 token [64, 320]（sink=64，已排除 recent 256）的 K/V 激活分布：K（原始）max=35.75, max/std=11.4；K（+Hadamard）max=9.61, max/std=5.4；K（OSCAR）max=7.37, max/std=4.3；V（原始）max=3.69, max/std=12.5；V（+Hadamard）max=2.06, max/std=7.7；V（OSCAR）max=1.30, max/std=5.5。](images/fig9.png)

![图 10：attention 感知的 rotation 使历史 token 的激活更易于量化（第 11 层，Head 0）。Hadamard 混合通过把能量分散到各通道来抹平原始激活尖峰。OSCAR 更进一步：目标协方差把对 attention 重要程度不同的方向分离开，随后 Hadamard 变换再把每一部分混合到更均匀的范围内。图中为 Qwen3-8B 第 11 层 head 0 的激活分布：K（原始）max=21.25, max/std=10.1；K（+Hadamard）max=8.85, max/std=5.8；K（OSCAR）max=6.12, max/std=4.6；V（原始）max=1.46, max/std=9.5；V（+Hadamard）max=1.23, max/std=8.2；V（OSCAR）max=0.69, max/std=5.2。](images/fig10.png)

### E.2 主要精度实验的完整表格

表 14 报告了 Qwen3-4B-Thinking 主要 OSCAR 结果的五次独立运行。表 15–17 报告了用于汇总 Qwen3-8B OSCAR 精度的五次独立运行，对应三种 INT2 分组配置。表 18–20 报告了 Qwen3-32B 的 OSCAR 运行。表 21–23 报告了 GLM-4.7-FP8 对 Naive INT2、QuaRot/Hadamard rotation 与 OSCAR 的详细运行。

表 14：Qwen3-4B-Thinking 主要 OSCAR 配置的完整结果（INT2 group size=128，sink=64，recent=256， $`c_K=0.96`$ ， $`c_V=0.92`$ ）。

| Task | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean | Std |
|---|---|---|---|---|---|---|---|
| GPQA | 66.16 | 63.64 | 64.14 | 64.65 | 66.16 | 64.95 | 1.16 |
| HumanEval | 93.17 | 91.59 | 92.44 | 90.85 | 93.17 | 92.24 | 1.02 |
| LiveCodeBench v6 | 45.03 | 43.27 | 45.61 | 48.54 | 44.44 | 45.38 | 1.97 |
| AIME25 | 63.33 | 63.33 | 63.33 | 60.00 | 70.00 | 64.00 | 3.65 |
| MATH500 | 92.59 | 92.79 | 92.99 | 93.19 | 92.18 | 92.75 | 0.39 |

表 15：Qwen3-8B 在 INT2 group=128 下的完整结果。

| Task | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean | Std |
|---|---|---|---|---|---|---|---|
| GPQA | 53.03 | 54.04 | 54.55 | 57.58 | 55.05 | 54.85 | 1.70 |
| HumanEval | 86.59 | 88.54 | 88.90 | 87.56 | 87.68 | 87.85 | 0.91 |
| LiveCodeBench v6 | 45.03 | 45.03 | 42.11 | 47.95 | 46.20 | 45.26 | 2.13 |
| AIME25 | 66.67 | 63.33 | 56.67 | 63.33 | 63.33 | 62.67 | 3.65 |
| MATH500 | 92.59 | 91.38 | 92.59 | 92.18 | 91.98 | 92.14 | 0.50 |

表 16：Qwen3-8B 在 INT2 group=64 下的完整结果。

| Task | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean | Std |
|---|---|---|---|---|---|---|---|
| GPQA | 53.54 | 56.06 | 54.04 | 57.07 | 54.55 | 55.05 | 1.47 |
| HumanEval | 87.56 | 87.56 | 88.29 | 87.56 | 88.41 | 87.88 | 0.44 |
| LiveCodeBench v6 | 47.37 | 44.44 | 49.12 | 45.03 | 45.61 | 46.32 | 1.91 |
| AIME25 | 63.33 | 70.00 | 66.67 | 63.33 | 70.00 | 66.67 | 3.33 |
| MATH500 | 92.38 | 92.79 | 91.58 | 91.18 | 93.19 | 92.22 | 0.83 |

表 17：Qwen3-8B 在 INT2 group=32 下的完整结果。

| Task | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean | Std |
|---|---|---|---|---|---|---|---|
| GPQA | 52.02 | 55.56 | 59.09 | 52.53 | 56.57 | 55.15 | 2.93 |
| HumanEval | 87.93 | 87.32 | 88.05 | 88.78 | 88.66 | 88.15 | 0.59 |
| LiveCodeBench v6 | 45.61 | 47.37 | 43.86 | 43.86 | 45.61 | 45.26 | 1.47 |
| AIME25 | 66.67 | 53.33 | 63.33 | 66.67 | 60.00 | 62.00 | 5.58 |
| MATH500 | 91.78 | 92.38 | 92.59 | 92.18 | 92.38 | 92.26 | 0.30 |

表 18：Qwen3-32B 在 OSCAR INT2 group=128 下的完整结果。

| Task | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean | Std |
|---|---|---|---|---|---|---|---|
| GPQA | 59.60 | 59.09 | 57.58 | 60.10 | – | 59.09 | 1.09 |
| HumanEval | 90.37 | 89.76 | 89.27 | 89.76 | 89.27 | 89.68 | 0.45 |
| LiveCodeBench v6 | 54.39 | 49.71 | 47.95 | 52.63 | 53.80 | 51.70 | 2.76 |
| AIME25 | 63.33 | 66.67 | 76.67 | 76.67 | 70.00 | 70.67 | 5.96 |
| MATH500 | 92.79 | 93.19 | 92.99 | 91.58 | 93.19 | 92.75 | 0.67 |

表 19：Qwen3-32B 在 OSCAR INT2 group=64 下的完整结果。

| Task | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean | Std |
|---|---|---|---|---|---|---|---|
| GPQA | 60.61 | 63.64 | 61.11 | 62.12 | 54.55 | 60.40 | 3.47 |
| HumanEval | 89.88 | 89.76 | 89.39 | 91.22 | 90.37 | 90.12 | 0.71 |
| LiveCodeBench v6 | 53.80 | 52.63 | 53.80 | 54.39 | 53.22 | 53.57 | 0.67 |
| AIME25 | 76.67 | 70.00 | 80.00 | 66.67 | 76.67 | 74.00 | 5.48 |
| MATH500 | 93.19 | 92.18 | 93.19 | 92.38 | 92.79 | 92.75 | 0.46 |

表 20：Qwen3-32B 在 OSCAR INT2 group=32 下的完整结果。

| Task | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean | Std |
|---|---|---|---|---|---|---|---|
| GPQA | 63.64 | 57.07 | 56.57 | 60.10 | 59.60 | 59.40 | 2.83 |
| HumanEval | 92.20 | 90.85 | 89.76 | 90.73 | 90.24 | 90.76 | 0.91 |
| LiveCodeBench v6 | 58.48 | 54.39 | 54.39 | 50.29 | 55.56 | 54.62 | 2.94 |
| AIME25 | 66.67 | 70.00 | 70.00 | 66.67 | 63.33 | 67.33 | 2.79 |
| MATH500 | 93.39 | 92.99 | 92.79 | 93.59 | 93.19 | 93.19 | 0.32 |

表 21：GLM-4.7-FP8 在 Naive INT2 baseline 下的完整结果。

| Task | Run 1 | Run 2 | Run 3 | Mean | Std |
|---|---|---|---|---|---|
| GPQA | 58.08 | 51.01 | 54.55 | 54.55 | 3.54 |
| HumanEval | 85.61 | 88.15 | 85.73 | 86.50 | 1.43 |
| LiveCodeBench v6 | 33.33 | 44.44 | 33.33 | 37.03 | 6.41 |
| AIME25 | 40.00 | 36.67 | 36.67 | 37.78 | 1.92 |
| MATH500 | 87.40 | 85.80 | 86.60 | 86.60 | 0.80 |

表 22：GLM-4.7-FP8 在 QuaRot/Hadamard rotation baseline 下的完整结果。

| Task | Run 1 | Run 2 | Run 3 | Mean | Std |
|---|---|---|---|---|---|
| GPQA | 70.20 | 63.64 | 70.20 | 68.01 | 3.79 |
| HumanEval | 91.71 | 89.76 | 88.15 | 89.87 | 1.78 |
| LiveCodeBench v6 | 47.37 | 53.80 | 44.44 | 48.54 | 4.79 |
| AIME25 | 80.00 | 80.00 | 76.67 | 78.89 | 1.92 |
| MATH500 | 90.20 | 90.20 | 90.80 | 90.40 | 0.35 |

表 23：GLM-4.7-FP8 在 OSCAR rotation、group size=128 配置下的完整结果。

| Task | Run 1 | Run 2 | Run 3 | Mean | Std |
|---|---|---|---|---|---|
| GPQA | 73.23 | 74.24 | 73.23 | 73.57 | 0.58 |
| HumanEval | 90.85 | 91.34 | 90.98 | 91.06 | 0.25 |
| LiveCodeBench v6 | 53.80 | 52.05 | 52.05 | 52.63 | 1.01 |
| AIME25 | 76.67 | 80.00 | 80.00 | 78.89 | 1.92 |
| MATH500 | 93.79 | 94.99 | 95.19 | 94.66 | 0.76 |

> 译注：表 2 中 Qwen3-8B 与 Qwen3-32B 的 OSCAR 行取自表 16 与表 19（group=64，对应 2.53 BPE），但表 2 的 BPE 列仍标 2.28（group=128 的数值）；GLM-4.7-FP8 的表 2 数值取自表 23（group=128）。此外，表 18 的 GPQA 只有 4 次有效运行（Run 5 缺失），均值按 4 次计算；而表 2 采用 group=64 的结果，故未受影响。

### E.3 消融详细运行

表 24 报告了表 4 中 rotation 分解研究背后的各次单独运行。

表 24：Qwen3-8B 上 rotation 分解研究的完整单次运行结果。

| Configuration | Task | Run 1 | Run 2 | Run 3 | Mean | Std |
|---|---|---|---|---|---|---|
| Full OSCAR | GPQA | 56.06 | 54.55 | 57.07 | 55.89 | 1.27 |
|  | HumanEval | 87.93 | 87.80 | 88.17 | 87.97 | 0.19 |
|  | LiveCodeBench v6 | 43.86 | 47.37 | 46.78 | 46.00 | 1.88 |
|  | AIME25 | 66.67 | 70.00 | 66.67 | 67.78 | 1.92 |
|  | MATH500 | 92.18 | 92.38 | 92.59 | 92.38 | 0.20 |
| Tensor-recon. target ($`K^\top K / V^\top V`$ PCA target) | GPQA | 37.37 | 39.90 | 38.89 | 38.72 | 1.27 |
|  | HumanEval | 35.49 | 36.22 | 34.88 | 35.53 | 0.67 |
|  | LiveCodeBench v6 | 4.09 | 4.09 | 2.92 | 3.70 | 0.68 |
|  | AIME25 | 13.33 | 16.67 | 10.00 | 13.33 | 3.33 |
|  | MATH500 | 64.73 | 63.73 | 64.53 | 64.33 | 0.53 |
| w/o $`P_{\mathrm{br}}`$ | GPQA | 53.54 | 54.04 | 51.01 | 52.86 | 1.62 |
|  | HumanEval | 87.20 | 85.73 | 87.20 | 86.71 | 0.84 |
|  | LiveCodeBench v6 | 45.03 | 45.03 | 45.61 | 45.22 | 0.34 |
|  | AIME25 | 73.33 | 60.00 | 56.67 | 63.33 | 8.82 |
|  | MATH500 | 92.79 | 90.18 | 92.59 | 91.85 | 1.45 |
| w/o $`H_{\mathrm{Had}}`$ | GPQA | 50.00 | 53.54 | 50.51 | 51.35 | 1.91 |
|  | HumanEval | 84.15 | 83.41 | 83.78 | 83.78 | 0.37 |
|  | LiveCodeBench v6 | 19.30 | 17.54 | 21.64 | 19.49 | 2.05 |
|  | AIME25 | 23.33 | 20.00 | 20.00 | 21.11 | 1.92 |
|  | MATH500 | 83.77 | 82.97 | 82.16 | 82.97 | 0.80 |
| w/o $`U`$ | GPQA | 41.92 | 43.43 | 36.87 | 40.74 | 3.44 |
|  | HumanEval | 37.68 | 39.88 | 38.05 | 38.54 | 1.18 |
|  | LiveCodeBench v6 | 4.09 | 4.09 | 5.26 | 4.48 | 0.68 |
|  | AIME25 | 13.33 | 16.67 | 16.67 | 15.56 | 1.92 |
|  | MATH500 | 65.33 | 63.33 | 65.73 | 64.80 | 1.29 |
| No rotation | GPQA | 18.69 | 21.72 | 15.15 | 18.52 | 3.29 |
|  | HumanEval | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
|  | LiveCodeBench v6 | 0.00 | 1.17 | 0.00 | 0.39 | 0.68 |
|  | AIME25 | 3.33 | 0.00 | 3.33 | 2.22 | 1.92 |
|  | MATH500 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

表 25 报告了表 5 中 sink/recent 窗口研究背后的各次单独运行。

表 25：Qwen3-4B-Thinking-2507 上 sink/recent 窗口研究的完整单次运行结果。

| $`(S, R)`$ | Task | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean | Std |
|---|---|---|---|---|---|---|---|---|
| (0, 0) | GPQA | 0.00 | 0.00 | 0.00 | – | – | 0.00 | 0.00 |
|  | HumanEval | 0.00 | 0.00 | 0.00 | – | – | 0.00 | 0.00 |
|  | LiveCodeBench v6 | 0.00 | 0.00 | 0.00 | – | – | 0.00 | 0.00 |
|  | AIME25 | 0.00 | 0.00 | 0.00 | – | – | 0.00 | 0.00 |
|  | MATH500 | 0.00 | 0.00 | 0.00 | – | – | 0.00 | 0.00 |
| (32, 128) | GPQA | 60.10 | 56.57 | 56.06 | – | – | 57.58 | 2.20 |
|  | HumanEval | 91.95 | 92.07 | 91.71 | – | – | 91.91 | 0.19 |
|  | LiveCodeBench v6 | 40.35 | 43.27 | 38.60 | – | – | 40.74 | 2.36 |
|  | AIME25 | 56.67 | 60.00 | 50.00 | – | – | 55.56 | 5.09 |
|  | MATH500 | 93.39 | 92.99 | 91.58 | – | – | 92.65 | 0.95 |
| (64, 256) | GPQA | 66.16 | 63.64 | 64.14 | 64.65 | 66.16 | 64.95 | 1.16 |
|  | HumanEval | 93.17 | 91.59 | 92.44 | 90.85 | 93.17 | 92.24 | 1.02 |
|  | LiveCodeBench v6 | 45.03 | 43.27 | 45.61 | 48.54 | 44.44 | 45.38 | 1.97 |
|  | AIME25 | 63.33 | 63.33 | 63.33 | 60.00 | 70.00 | 64.00 | 3.65 |
|  | MATH500 | 92.59 | 92.79 | 92.99 | 93.19 | 92.18 | 92.75 | 0.39 |
| (128, 512) | GPQA | 65.15 | 66.16 | 64.65 | – | – | 65.32 | 0.77 |
|  | HumanEval | 93.29 | 92.80 | 93.41 | – | – | 93.17 | 0.32 |
|  | LiveCodeBench v6 | 45.03 | 45.61 | 45.03 | – | – | 45.22 | 0.33 |
|  | AIME25 | 70.00 | 66.67 | 66.67 | – | – | 67.78 | 1.92 |
|  | MATH500 | 93.39 | 93.19 | 93.39 | – | – | 93.32 | 0.12 |
| (256, 1024) | GPQA | 66.16 | 65.15 | 63.64 | – | – | 64.98 | 1.27 |
|  | HumanEval | 92.20 | 93.66 | 93.54 | – | – | 93.13 | 0.81 |
|  | LiveCodeBench v6 | 45.03 | 48.54 | 45.03 | – | – | 46.20 | 2.03 |
|  | AIME25 | 66.67 | 70.00 | 66.67 | – | – | 67.78 | 1.92 |
|  | MATH500 | 93.19 | 93.39 | 93.39 | – | – | 93.32 | 0.12 |

表 26 报告了表 6 中 clip 阈值网格背后的逐任务结果。表 27 报告了表 7 中校准数据设定研究背后的各次单独运行。

表 26：Qwen3-4B-Thinking-2507 上 clip 阈值扫描的完整逐任务结果。每一行为一个 $`(c_K, c_V)`$ 设定，每个任务运行一次。

| $`c_K`$ | $`c_V`$ | GPQA | HumanE | LCB v6 | AIME25 | MATH500 | Mean |
|---|---|---|---|---|---|---|---|
| 0.88 | 0.88 | 59.09 | 91.83 | 39.18 | 53.33 | 92.59 | 67.20 |
| 0.88 | 0.92 | 62.12 | 91.22 | 39.77 | 56.67 | 91.58 | 68.27 |
| 0.88 | 0.96 | 57.07 | 91.10 | 42.69 | 56.67 | 92.99 | 68.10 |
| 0.88 | 0.98 | 62.12 | 91.95 | 37.43 | 53.33 | 92.99 | 67.56 |
| 0.88 | 1.00 | 57.58 | 91.59 | 46.78 | 53.33 | 91.98 | 68.25 |
| 0.92 | 0.88 | 61.62 | 93.17 | 41.52 | 56.67 | 92.79 | 69.15 |
| 0.92 | 0.92 | 62.12 | 91.22 | 43.86 | 60.00 | 92.79 | 70.00 |
| 0.92 | 0.96 | 64.14 | 92.32 | 46.20 | 56.67 | 92.99 | 70.46 |
| 0.92 | 0.98 | 65.15 | 93.90 | 48.54 | 53.33 | 92.79 | 70.74 |
| 0.92 | 1.00 | 64.65 | 93.90 | 46.78 | 53.33 | 92.99 | 70.33 |
| 0.96 | 0.88 | 61.62 | 92.80 | 39.77 | 56.67 | 92.99 | 68.77 |
| 0.96 | 0.92 | 64.14 | 93.54 | 46.20 | 56.67 | 92.38 | 70.59 |
| 0.96 | 0.96 | 63.13 | 91.59 | 43.27 | 63.33 | 92.18 | 70.70 |
| 0.96 | 0.98 | 62.12 | 92.68 | 40.35 | 53.33 | 92.38 | 68.17 |
| 0.96 | 1.00 | 62.12 | 91.59 | 42.11 | 56.67 | 93.19 | 69.14 |
| 0.98 | 0.88 | 55.56 | 91.71 | 37.43 | 50.00 | 91.38 | 65.22 |
| 0.98 | 0.92 | 55.05 | 91.59 | 36.84 | 53.33 | 91.98 | 65.76 |
| 0.98 | 0.96 | 48.48 | 90.37 | 36.84 | 53.33 | 91.58 | 64.12 |
| 0.98 | 0.98 | 55.56 | 91.71 | 37.43 | 46.67 | 92.59 | 64.79 |
| 0.98 | 1.00 | 56.57 | 91.34 | 39.77 | 56.67 | 92.18 | 67.31 |
| 1.00 | 0.88 | 48.48 | 89.88 | 30.99 | 40.00 | 92.38 | 60.35 |
| 1.00 | 0.92 | 44.95 | 90.98 | 32.16 | 36.67 | 91.18 | 59.19 |
| 1.00 | 0.96 | 45.45 | 90.37 | 30.41 | 33.33 | 91.18 | 58.15 |
| 1.00 | 0.98 | 43.43 | 90.73 | 32.16 | 36.67 | 90.18 | 58.63 |
| 1.00 | 1.00 | 47.47 | 90.73 | 30.41 | 23.33 | 88.18 | 56.02 |

表 27：Qwen3-4B-Thinking-2507 上校准数据设定研究的完整单次运行结果。

| Calibration setting | Task | Run 1 | Run 2 | Run 3 | Mean | Std |
|---|---|---|---|---|---|---|
| MMLU 2k | GPQA | 61.62 | 58.08 | 62.12 | 60.61 | 2.20 |
|  | HumanEval | 92.68 | 92.44 | 92.44 | 92.52 | 0.14 |
|  | LiveCodeBench v6 | 37.43 | 39.18 | 42.11 | 39.57 | 2.36 |
|  | AIME25 | 50.00 | 56.67 | 60.00 | 55.56 | 5.09 |
|  | MATH500 | 93.39 | 93.39 | 92.59 | 93.12 | 0.46 |
| MMLU 8k | GPQA | 62.63 | 58.59 | 60.10 | 60.44 | 2.04 |
|  | HumanEval | 91.22 | 92.68 | 92.32 | 92.07 | 0.76 |
|  | LiveCodeBench v6 | 40.94 | 41.52 | 39.77 | 40.74 | 0.89 |
|  | AIME25 | 66.67 | 56.67 | 56.67 | 60.00 | 5.77 |
|  | MATH500 | 92.18 | 93.19 | 92.18 | 92.52 | 0.58 |
| MMLU 16k | GPQA | 63.64 | 64.65 | 64.14 | 64.14 | 0.51 |
|  | HumanEval | 93.29 | 92.32 | 93.17 | 92.93 | 0.53 |
|  | LiveCodeBench v6 | 46.78 | 42.69 | 42.11 | 43.86 | 2.55 |
|  | AIME25 | 73.33 | 53.33 | 56.67 | 61.11 | 10.72 |
|  | MATH500 | 92.18 | 92.99 | 91.98 | 92.38 | 0.53 |
| MMLU 32k | GPQA | 62.63 | 61.62 | 59.60 | 61.28 | 1.54 |
|  | HumanEval | 92.07 | 92.56 | 91.95 | 92.20 | 0.32 |
|  | LiveCodeBench v6 | 48.54 | 45.61 | 43.86 | 46.00 | 2.36 |
|  | AIME25 | 53.33 | 63.33 | 56.67 | 57.78 | 5.09 |
|  | MATH500 | 92.59 | 91.98 | 92.18 | 92.25 | 0.31 |
| WikiText 8k | GPQA | 61.11 | 60.61 | 61.62 | 61.11 | 0.51 |
|  | HumanEval | 93.41 | 92.20 | 92.56 | 92.72 | 0.63 |
|  | LiveCodeBench v6 | 39.77 | 43.86 | 42.69 | 42.11 | 2.11 |
|  | AIME25 | 56.67 | 56.67 | 63.33 | 58.89 | 3.85 |
|  | MATH500 | 93.19 | 92.59 | 92.18 | 92.65 | 0.50 |
| GPQA-Diamond 8k | GPQA | 63.13 | 64.14 | 61.62 | 62.96 | 1.27 |
|  | HumanEval | 92.56 | 92.56 | 92.56 | 92.56 | 0.00 |
|  | LiveCodeBench v6 | 46.20 | 44.44 | 43.27 | 44.64 | 1.47 |
|  | AIME25 | 63.33 | 63.33 | 60.00 | 62.22 | 1.92 |
|  | MATH500 | 92.38 | 92.59 | 92.99 | 92.65 | 0.31 |

### E.4 Rotation 因子、置换与窗口诊断

**纯特征基（仅 $`U`$ ）与 Hadamard 之后的置换。** 表 28 在 Qwen3-4B-Thinking-2507 上评估单独应用协方差特征基 $`U`$ （不带 $`H_{\mathrm{Had}}`$ 或 $`P_{\mathrm{br}}`$ ）的情形：GPQA 从 $`64.95\pm 1.16`$ （ $`U H_{\mathrm{Had}} P_{\mathrm{br}}`$ ）降到 $`30.98\pm 1.27`$ ， $`\Delta`$PPL 从 $`+0.063`$ 增至 $`+0.477`$ ，这证实 $`U`$ 必须与 Hadamard 混合配合，才能为 4 级量化均衡各通道的动态范围。表 29 在 $`G=64`$ 下固定 $`U`$ 、 $`H_{\mathrm{Had}}`$ 、clipping 和窗口，比较 $`U H_{\mathrm{Had}}`$ 之后的五种通道到分组的置换，其中包括对 ZigZag [59] 与 MassDiff [60] 分组启发式的改编。bit-reversal 取得最低的 token-logit KL，而五种置换的困惑度相互之间都在 0.06 以内。

表 28：Qwen3-4B-Thinking-2507 上纯 $`U`$ 与完整 $`U H_{\mathrm{Had}} P_{\mathrm{br}}`$ 的对比（WikiText-2 模拟，2048 个 token；纯 $`U`$ 的 GPQA 为 3 次运行，OSCAR/BF16 为 5 个 seed）。

| Rotation | PPL | $`\Delta`$PPL | KL | GPQA |
|---|---|---|---|---|
| BF16 | 11.440 | – | 0 | 67.27±1.80 |
| $`U`$ only | 11.917 | +0.477 | 0.0323 | 30.98±1.27 |
| $`U H_{\mathrm{Had}} P_{\mathrm{br}}`$ | 11.503 | +0.063 | 0.0160 | 64.95±1.16 |

表 29：Qwen3-4B-Thinking-2507 上 $`U H_{\mathrm{Had}}`$ 之后的置换（ $`G=64`$ ，WikiText-2 模拟；BF16 PPL = 11.440）。

| Permutation after $`U H_{\mathrm{Had}}`$ | PPL | KL |
|---|---|---|
| none ($`U H_{\mathrm{Had}}`$) | 11.552 | 0.01391 |
| random | 11.535 | 0.01303 |
| ZigZag-style [59] | 11.595 | 0.01374 |
| MassDiff-style [60] | 11.547 | 0.01253 |
| bit reversal (OSCAR) | 11.585 | 0.01117 |

> 译注：表 28 中完整 $`U H_{\mathrm{Had}} P_{\mathrm{br}}`$ 的 PPL/KL 为 11.503 / 0.0160，而表 29 中同一 bit-reversal（OSCAR）的 PPL/KL 为 11.585 / 0.01117；两表设置（表 29 明确为 $`G=64`$ ，表 28 未注明，主结果使用 $`G=128`$ ）可能不同，原文未说明。另外在表 29 中，bit-reversal 的 PPL（11.585）实际上在五种置换中偏高（仅低于 ZigZag 的 11.595），仅 KL 最低。

**单侧窗口与位置 attention 偏移。** 表 30 在 Gemma-4-12B-it 上、固定 320 token 的 BF16 预算下，将 sink 与 recent 窗口解耦：仅 sink 保护 $`(320, 0)`$ 在 AIME25 与 LiveCodeBench v6 上都崩溃为 0.00，而仅 recent 保护 $`(0, 320)`$ 仍然可用（38.33 和 50.86），表明在长生成过程中，保留最近的推理 token 是首要要求。表 31 在 Qwen3-8B 上以 4K 上下文、对八个 block 测量单步解码 attention： $`(64, 256)`$ 窗口把 attention KL 从 0.551 降到 0.186，同时量化噪声使中间 INT2 历史上的 attention 质量略有增加（ $`+0.054`$ ），而不是使 attention 偏向干净的 recent 窗口（ $`-0.040`$ ）。

表 30：Gemma-4-12B-it 上使用 OSCAR INT2 的单侧与扩大的 BF16 窗口。

| $`(S_0, W)`$ | AIME25 | LCB v6 | Seeds |
|---|---|---|---|
| BF16 | 54.17±0.72 | 62.86±0.99 | 3 |
| (320, 0) sink only | 0.00 | 0.00 | 1 |
| (0, 320) recent only | 38.33 | 50.86 | 1 |
| (32, 288) | 40.00 | 52.57 | 1 |
| (64, 256) default | 40.14±2.44 | 54.10±1.84 | 3 |
| (64, 512) | 48.19±2.77 | 60.95±0.66 | 3 |

表 31：Qwen3-8B 在 4K 上下文下，按位置区间划分的 attention KL 与 attention 质量变化（量化减去 FP16）。

| Policy | Attn KL | $`\Delta`$sink | $`\Delta`$hist | $`\Delta`$recent |
|---|---|---|---|---|
| default (64, 256) | 0.186 | −0.014 | +0.054 | −0.040 |
| no windows | 0.551 | −0.023 | +0.025 | −0.003 |
| sink only (320, 0) | 0.448 | −0.023 | +0.020 | +0.002 |
| recent only (0, 320) | 0.271 | −0.013 | +0.055 | −0.042 |

### E.5 长上下文诊断、更多模型与 baseline 对比

**64K 的 K/V 隔离与大模型 RULER。** 表 32 在 Qwen3-8B 上，于 64K token 的 WikiText-2 前缀（打分 512 个 token）之后，隔离出仅 K 量化与仅 V 量化的效果：仅 V 的 INT2 与 BF16 几乎无法区分（PPL 8.218 对 8.217，KL 0.0039），而仅 K 的 INT2 则导致了全部的困惑度上升（23.318，KL 1.1371），证实长上下文退化源于 key 侧的 logit 误差。在 MiniMax-M2.7（229B MoE，TP=4）上，对 RULER niah_single_1 的全部 500 个样本进行配对评估，BF16 与 OSCAR 在 64K 与 128K token 下均达到 100.0% 的检索率，与 GLM-4.7 相符（表 3 中 128K 下为 97.2% 对 97.2%）。

表 32：Qwen3-8B 在 64K token 前缀之后的 K/V 与窗口隔离（WikiText-2 模拟，打分 512 个 token）。

| Configuration | INT2 tensors | $`(S_0, W)`$ | PPL | KL |
|---|---|---|---|---|
| BF16 | – | – | 8.217 | 0 |
| V-only INT2 | V | (64, 256) | 8.218 | 0.0039 |
| K-only INT2 | K | (64, 256) | 23.318 | 1.1371 |
| K+V INT2 (default) | K, V | (64, 256) | 21.862 | 1.0867 |
| K+V INT2, recent=512 | K, V | (64, 512) | 21.712 | 1.0558 |
| recent-only | K, V | (0, 320) | 23.969 | 1.1483 |
| sink-only | K, V | (320, 0) | 47.492 | 1.8010 |
| no windows | K, V | (0, 0) | 57.190 | 1.9484 |

**更广泛的模型家族、工具调用（BFCL）与推理长度截断。** 表 33 将评估扩展到六个额外的模型，涵盖混合线性/全 attention（Qwen3.5-4B 使用统一 INT2；Qwen3.5-35B-A3B 使用 Lloyd–Max 量化级）、滑动/全局 attention（Gemma-4-12B-it）、大型 MoE（229B 的 MiniMax-M2.7，它在 OSCAR INT2 下的 SWE-bench Verified 得分也为 70.8%；以及 428B 稠密 attention 的 MiniMax-M3，GPQA 使用校准得到的 rotation，HumanEval/AIME25/MATH500 使用 Hadamard rotation），以及 753B 的 MLA（GLM-5.2，对 512 维 latent $`c_{kv}`$ 采用协方差 rotation 与 Lloyd–Max 量化，同时保持 $`k_{\mathrm{pe}}`$ 为 BF16）。表 34 报告了 BFCL [75] 上的多轮函数调用。在 GLM-5.2 的 GPQA 上，32K 生成上限下，INT2 使推理 trace 长度的中位数增长 1.69×，并使截断率从 14% 升至 28%，而在共同作答的问题上选项一致率为 97.1%，表明长 CoT 任务上较大的下降主要由预算截断所驱动 [45]。

表 33：额外模型家族上的 BF16 → INT2 精度（%）（32K 上限下 3 个 seed；Qwen3.5-35B-A3B 的 AIME25：8 个 seed；MiniMax-M3 的 GPQA：1 次运行；† MiniMax-M2.7 的单元格报告单 seed 的仅 OSCAR 精度，AIME25/LCB 使用 95K 上限，另有 SWE-bench Verified 70.8%）。

| Model | GPQA | HumanE | AIME25 | MATH500 | LCB v6 | MMMU-Pro |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | 76.9→75.8 | 81.7→83.9 | 47.8→46.7 | 89.5→88.0 | – | – |
| Qwen3.5-35B-A3B | 83.3→84.0 | 83.9→86.6 | 66.7→62.1 | 92.8→91.7 | – | – |
| Gemma-4-12B-it | 63.47→60.94 | 93.70→93.09 | 54.17→40.14 | 93.73→90.13 | 62.86→54.10 | 42.89→40.67 |
| MiniMax-M2.7† | 80.3† | 92.1† | 90.0† | 94.6† | 68.4† | – |
| MiniMax-M3 | 88.38→85.35 | 93.1→91.7 | 77.8→67.8 | 79.7→78.7 | – | – |
| GLM-5.2 | 81.3→68.7 | 91.5→88.2 | 76.7→75.6 | 94.8→93.8 | – | – |

表 34：BFCL 多轮精度（%），BF16 → INT2（单次运行）。

| Model | Overall | Long-ctx |
|---|---|---|
| Qwen3-8B | 38.4→37.1 | 30.0→23.0 |
| Qwen3-32B | 49.1→44.4 | 44.5→36.0 |
| Qwen3.5-4B | 50.1→47.6 | 48.0→49.5 |

**与 KIVI、Kitty、TurboQuant 的比较及上游集成验证。** 表 35 比较了 Qwen3-8B 上 teacher-forced 的 WikiText-2 困惑度与 token-logit KL（512 token 前缀之后打分 2048 个 token，以及 64K token 前缀之后打分 512 个 token，对 TurboQuant 采用与 OSCAR 的 BF16 窗口相匹配的设置），并附上使用 Kitty 官方 HF 评估协议的同 harness 4K 上限下游评估（表 36）。在 Qwen3-4B-Thinking-2507 的 5-shot GSM8K [76]（ $`n=1319`$ ，4K 上限）上，TurboQuant 的原生混合精度 vLLM 预设（K3V3+NC，带 4 个 BF16 边界层，4.61 BPE）取得 81.05/51.55 的 strict/flexible 精度，而 SGLang 中的 OSCAR（3.55 存储 BPE）为 83.09/58.07，BF16 为 87.19/61.87。表 37 报告了 Qwen3-8B 上固定的 64K 输入、32K 输出解码 benchmark 的耗时（batch size 为 1，1×H100），表 38 在 Qwen3-8B 上验证了我们基于最新上游的 SGLang 移植版本 [22] 与研究用 fork 参考实现的一致性。

表 35：Qwen3-8B 上 teacher-forced WikiText-2 PPL 与 token-logit KL（模拟量化）。

| Method | K/V | PPL | KL | PPL@64K |
|---|---|---|---|---|
| FP16 | 16/16 | 10.155 | 0 | 8.217 |
| KIVI [20] | 2/2 | 11.251 | 0.1316 | – |
| KIVI* (32-tok sink) | 2/2 | 10.623 | 0.0440 | – |
| Kitty (12.5% K INT4) | 2/2 | 10.311 | 0.0249 | – |
| TurboQuant [44] | 2/2 | 50.769 | 1.9467 | 973.368 |
| TurboQuant [44] | 4/2 | 11.810 | 0.1814 | 9.967 |
| OSCAR | 2/2 | 10.167 | 0.0106 | 21.862 |

表 36：Qwen3-8B 上使用 Kitty 官方协议的同 harness 4K 上限评估（单次运行）。

| Method | GPQA | HumanE | AIME25 |
|---|---|---|---|
| FP16 | 42.35 | 85.98 | 26.67 |
| KIVI | 33.16 | 75.61 | 13.33 |
| KIVI* | 46.43 | 84.76 | 20.00 |
| Kitty | 43.88 | 87.80 | 13.33 |
| OSCAR | 43.37 | 87.80 | 20.00 |

表 37：Qwen3-8B（1×H100，batch size 为 1）上固定的 64K 输入 + 32K 输出解码。

| Method / Runtime | Wall time | Output tok/s |
|---|---|---|
| OSCAR (SGLang) | 5.43 min | 100.65 |
| HF generate (FP16) | 55.29 min | 9.88 |
| KIVI Qwen3 simulator | 61.07 min | 8.94 |
| Kitty released path | 93.27 min | 5.86 |

表 38：Qwen3-8B 上的上游 SGLang 集成验证（GPQA-Diamond 198 道题，32K 上限）。

| Implementation | GPQA | 8.6K Needle | Failures |
|---|---|---|---|
| Research fork reference | 56.06 | – | 0 |
| Fresh-upstream port | 57.07 | exact (8,659 tok) | 0 |

> 译注：表 36 中 Qwen3-8B 的 FP16 GPQA 为 42.35，明显低于表 2 中同模型 BF16 的 56.67；这是 4K 生成上限、单次运行、Kitty 协议下的另一套设置，两者不可直接比较。
## NeurIPS 论文检查清单

（各题下原文均附有 NeurIPS 官方模板的 "Guidelines" 条目，为通用模板文字，此处从略；以下翻译每一题的 Question、Answer 与 Justification。）

1. **主张（Claims）**
   - 问题：摘要和引言中提出的主要主张是否准确反映了论文的贡献与范围？
   - 回答：[Yes]。
   - 理由：摘要与第 1 节陈述了贡献及其范围，包括 Qwen3 上剩余的长上下文差距以及理论的 surrogate 性质；第 3–5 节支持这些主张，第 1 节列出了哪些组件是从先前工作中采用的。

2. **局限性（Limitations）**
   - 问题：论文是否讨论了作者所做工作的局限性？
   - 回答：[Yes]。
   - 理由：局限性在附录 D 中讨论，涵盖理论分析的 surrogate 范围、数值格式与精度选择、硬件与服务栈范围，以及长上下文行为。

3. **理论假设与证明（Theory assumptions and proofs）**
   - 问题：对每个理论结果，论文是否给出了完整的假设集合以及完整（且正确）的证明？
   - 回答：[Yes]。
   - 理由：定理 1 陈述了其假设（半正定的目标、具有所述顺序的固定对角残差）；证明在附录 A.6，通向 surrogate 的近似在附录 A.7，附录 A.8 对对角假设做了经验检验。

4. **实验结果的可复现性（Experimental result reproducibility）**
   - 问题：论文是否充分披露了复现主要实验结果所需的全部信息（在影响论文主要主张和/或结论的范围内，无论是否提供代码和数据）？
   - 回答：[Yes]。
   - 理由：第 5.1 节给出了模型、任务、解码参数、seed、校准数据和 OSCAR 超参数；附录 B 给出了算法、GQA 约定、置换索引映射、量化器公式与比特核算；附录 E 给出了逐次运行结果以及所有额外实验的协议。

5. **数据与代码的开放获取（Open access to data and code）**
   - 问题：论文是否按补充材料中的说明，提供了对数据和代码的开放访问，并附有足够的说明以忠实复现主要实验结果？
   - 回答：[Yes]。
   - 理由：SGLang 实现位于 https://github.com/FutureMLS-Lab/OSCAR ，校准得到的 rotation 位于 https://huggingface.co/Zhongzhu/OSCAR-RotationZoo ；所有评估数据均为公开 benchmark。

6. **实验设置/细节（Experimental setting/details）**
   - 问题：论文是否指明了理解结果所需的全部训练与测试细节（如数据划分、超参数及其选择方式、优化器类型）？
   - 回答：[Yes]。
   - 理由：第 5.1 节指明了模型、benchmark、生成设置、seed 数、校准数据和硬件；OSCAR 不涉及训练，其超参数（窗口大小、clip 比例、分组大小）如所述固定，敏感性研究见附录 E。

7. **实验统计显著性（Experiment statistical significance）**
   - 问题：论文是否适当且正确地报告了误差棒，或其他关于实验统计显著性的适当信息？
   - 回答：[Yes]。
   - 理由：精度表报告了五个 seed（Qwen3）或三次运行（GLM-4.7）上的均值与样本标准差，用以刻画生成过程中的采样随机性；单次运行的结果已被相应标注，附录 E 列出了每一次运行。

8. **实验计算资源（Experiments compute resources）**
   - 问题：对每个实验，论文是否提供了足够的计算资源信息（计算节点类型、内存、执行时间），以便复现实验？
   - 回答：[Yes]。
   - 理由：主要实验在 NVIDIA H100 80 GB GPU 上运行（4B 与 8B 模型各用一张，Qwen3-32B 用两张，GLM-4.7 用八张，MiniMax-M2.7 用四张），附录 E.5 中最大的额外模型使用两个 8-GPU 节点；校准是对 8,878 个 token 的一次 prefill，随后是 $`d\times d`$ 的特征分解。附录 E.5 报告了长解码的耗时。该项目还在未报告的初步实验上使用了计算资源。

9. **伦理守则（Code of ethics）**
   - 问题：论文所做的研究是否在各方面都符合 NeurIPS 伦理守则？
   - 回答：[Yes]。
   - 理由：这项工作在公开 benchmark 上评估公开发布的模型，以提升服务效率；我们已审阅 NeurIPS 伦理守则，未发现任何偏离。

10. **更广泛的影响（Broader impacts）**
    - 问题：论文是否讨论了所做工作潜在的正面与负面社会影响？
    - 回答：[Yes]。
    - 理由：附录 D 讨论了长上下文服务成本与能耗的降低、相应地滥用成本的降低，以及标准 benchmark 未能发现的质量变化风险。

11. **安全保障（Safeguards）**
    - 问题：对于具有较高滥用风险的数据或模型（如预训练语言模型、图像生成器或爬取的数据集），论文是否描述了为负责任发布而采取的安全保障措施？
    - 回答：[N/A]。
    - 理由：本文不发布具有高滥用风险的预训练模型或数据集；它为现有模型提出一种 KV cache 量化方法。

12. **现有资产的许可（Licenses for existing assets）**
    - 问题：论文中使用的资产（如代码、数据、模型）的创建者或原始所有者是否得到恰当致谢，许可及使用条款是否被明确提及并被恰当遵守？
    - 回答：[Yes]。
    - 理由：我们引用了所使用的每个模型、benchmark、服务系统和 baseline 实现（第 5.1 节与附录 E.5）；它们均按各自许可公开发布供研究使用（例如 Qwen3、SGLang 和 vLLM 为 Apache-2.0；HumanEval、GSM8K 和 MATH 为 MIT；GPQA 为 CC BY 4.0），我们仅将其用于评估。

13. **新资产（New assets）**
    - 问题：论文引入的新资产是否有良好的文档，且文档是否与资产一并提供？
    - 回答：[Yes]。
    - 理由：我们发布了 SGLang 实现与校准得到的 rotation 矩阵；它们的用法记录在所链接的仓库中。我们不发布新的数据集或模型权重。

14. **众包与涉及人类受试者的研究（Crowdsourcing and research with human subjects）**
    - 问题：对于众包实验和涉及人类受试者的研究，论文是否包含给参与者的完整指示文本及截图（如适用），以及关于报酬的细节（如有）？
    - 回答：[N/A]。
    - 理由：这项工作不涉及众包或人类受试者实验。

15. **涉及人类受试者研究的机构审查委员会（IRB）批准（IRB approvals）**
    - 问题：论文是否描述了研究参与者可能面临的风险，这些风险是否已告知受试者，以及是否按所在国家或机构的要求获得了 IRB（或同等的批准/审查）的批准？
    - 回答：[N/A]。
    - 理由：这项工作不涉及人类受试者，因此不需要 IRB 批准。

16. **LLM 使用声明（Declaration of LLM usage）**
    - 问题：若 LLM 是本研究核心方法中重要的、原创的或非标准的组成部分，论文是否描述了对 LLM 的使用？注意，若 LLM 仅用于写作、编辑或格式化，且不影响研究的核心方法、科学严谨性或原创性，则无需声明。
    - 回答：[N/A]。
    - 理由：核心方法没有把 LLM 用作原创的或非标准的组成部分；LLM 只是被该量化方法评估的推理目标。
