> 中文翻译（CC-BY 4.0 原文: arXiv:2502.12665）

# A2ATS：基于窗口化旋转位置编码与查询感知向量量化的检索式 KV Cache 压缩

Junhui He（武汉大学）、Junna Xing、Nan Wang、Rui Xu（阿里云计算）、Shangyu Wu、Peng Zhou（阿里云计算）、Qiang Liu（阿里云计算）、Chun Jason Xue（MBZUAI）、Qingan Li（暨南大学、香港城市大学）

（*共同第一作者；†通讯作者。）

## 摘要

长上下文大语言模型（LLM）的高效服务面临重大挑战，原因在于 KV cache 占用内存大、访问开销高。检索式 KV cache 压缩方法可以缓解这些问题，其典型做法是将完整的 KV cache 卸载到 CPU，并在推理时按需检索所需的 token。然而，这些方法仍然存在精度下降不理想以及额外检索开销的问题。为解决这些局限，本文提出 A2ATS，一种新的检索式 KV cache 压缩方法。A2ATS 旨在对 key 状态应用向量量化技术，以获得注意力分数的准确近似，从而实现高效且精确的 top-K token 检索。首先，我们提出窗口化旋转位置编码（Windowed Rotary Position Embedding），将位置依赖性从位置编码之后的 query 和 key 状态中解耦。然后，我们提出查询感知向量量化，直接优化注意力分数近似这一目标。最后，我们设计了用于 KV cache 卸载的异构推理架构，使长上下文服务能够使用更大的 batch size。实验结果表明，与现有方法相比，A2ATS 能以相近或更低的开销取得更低的性能下降，从而将长上下文服务的吞吐量最高提升 $`2.7\times`$ 。

## 1 引言

具有长上下文窗口的大语言模型（LLM）（OpenAI, 2023; Reid et al., 2024; Dubey et al., 2024; Jiang et al., 2024; Yang et al., 2024a; DeepSeek-AI et al., 2024）正在推动 AI 应用的发展。然而，这些模型给高效服务带来了重大挑战。其基于 Transformer（Vaswani et al., 2017）的架构在推理过程中会生成并维护键值（KV）cache，用于存储中间结果以避免重复计算。随着上下文长度增加，KV cache 的大小成比例增长，带来严重的开销。首先，生成每个 token 时所访问的 KV cache 变大，导致 GPU 显存带宽成为瓶颈。其次，每个请求的 KV cache 过大，限制了最大可行 batch size，造成 GPU 利用率不佳。

针对这些挑战，已有多种方法从不同角度被提出。基于量化的方法（Liu et al., 2024b; Hooper et al., 2024）使用更低位宽表示 KV cache 元素来压缩 KV cache。基于驱逐的方法（Xiao et al., 2024; Zhang et al., 2023; Li et al., 2024; Yang et al., 2024b）直接将不重要的 token 从内存中驱逐，以减小 KV cache 大小。基于检索的方法（Tang et al., 2024; Singhania et al., 2024; Zhang et al., 2024; Liu et al., 2024a; Chen et al., 2025）将完整的 KV cache 卸载到 CPU 内存，并在推理时按需检索所需的 token。然而，这些方法仍然面临压缩比有限、精度下降不理想或额外检索开销等挑战。

为解决上述局限，本文提出 A2ATS，一种新的检索式 KV cache 压缩方法。A2ATS 旨在对 key 状态应用向量量化技术，以获得注意力分数的准确近似（Accurate Approximation of ATtention Scores），从而实现高效且精确的 top-K token 检索。为实现这一目标，我们面临两个主要挑战。第一，应用位置编码之后，key 状态具有位置依赖性，这阻碍了在不同输入之间直接使用共享码本。第二，直接使用传统向量量化无法保证注意力分数的准确近似。

为克服这些挑战，本文的主要贡献如下：

- 我们通过实验与理论分析，观察到位置编码之前的 key 状态的码本在不同输入之间具有很高的相似性，以及向量量化与注意力分数近似之间存在目标不一致；
- 我们提出窗口化旋转位置编码，将位置依赖性从位置编码之后的 query 和 key 状态中解耦；
- 我们提出查询感知向量量化，直接优化注意力分数近似这一目标；
- 我们设计了用于 KV cache 卸载的异构推理系统，使长上下文服务能够使用更大的 batch size。

实验结果表明，A2ATS 仅访问整个 KV cache 的 6%，在 Llama-3.1-8B 上的精度下降仅为 2.2，在 Mistral-7B 上仅为 0.4，并将长上下文服务吞吐量最高提升 $`2.7\times`$ 。我们的源代码已公开（https://github.com/junhuihe-hjh/A2ATS）。

## 2 预备知识

### 2.1 自注意力模块与旋转位置编码

自注意力模块（Vaswani et al., 2017）和旋转位置编码（RoPE）（Su et al., 2021）已成为最先进（SOTA）LLM 的事实标准组件（Dubey et al., 2024; Yang et al., 2024a; Jiang et al., 2024; DeepSeek-AI et al., 2024）。在自注意力模块中，解码阶段的推理过程首先将第 $`i`$ 个 token 的输入状态线性投影为 query（ $`q_i`$ ）、key（ $`k_i`$ ）和 value（ $`v_i`$ ）状态，其中 $`q_i,k_i,v_i\in\mathbb{R}^{1\times d}`$ ， $`d`$ 表示每个 head 的通道数（隐藏维度）。为使模型能有效捕捉 token 之间的位置关系，随后对 query 和 key 状态施加位置编码。位置编码变换前后的隐藏状态分别简称为 pre-PE 状态和 post-PE 状态。

RoPE 是 SOTA LLM 中常用的位置编码。具体而言，对第 $`i`$ 个 token，将一个与位置相关的旋转矩阵 $`R_i\in\mathbb{R}^{d\times d}`$ 作用于 query $`q_i`$ 和 key $`k_i`$ ，得到对应的 post-PE 状态，记为 $`\tilde{q}_i`$ 和 $`\tilde{k}_i`$ ：

```math
\tilde{q}_i=q_i R_i,\quad \tilde{k}_i=k_i R_i \qquad(1)
```

则上下文的 KV cache 矩阵可分别记为 $`\tilde{K}=[\tilde{k}_1;\tilde{k}_2;\dots;\tilde{k}_n]\in\mathbb{R}^{n\times d}`$ 和 $`V=[v_1;v_2;\dots;v_n]\in\mathbb{R}^{n\times d}`$ ，其中 $`n`$ 表示上下文长度。接着，如式 (2) 所示，利用这些 post-PE 状态计算输出状态 $`o_i`$ ：

```math
o_i=\mathrm{Softmax}\left(\frac{\tilde{q}_i\tilde{K}^\top}{\sqrt{d}}\right)V=\mathrm{Softmax}\left(\frac{u_i}{\sqrt{d}}\right)V \qquad(2)
```

其中 $`u_i=\tilde{q}_i\tilde{K}^\top\in\mathbb{R}^{1\times n}`$ 表示 softmax 之前的注意力分数。由于旋转矩阵的固有性质 $`R_iR_j^\top=R_{i-j}`$ （Su et al., 2021），第 $`i`$ 个 query 与第 $`j`$ 个 key 之间的注意力分数 $`u_{i,j}`$ 可表示为：

```math
\begin{aligned}
u_{i,j}&=\tilde{q}_i\tilde{k}_j^\top=q_iR_i(k_jR_j)^\top\\
&=q_iR_iR_j^\top k_j^\top\\
&=q_iR_{i-j}k_j^\top
\end{aligned} \qquad(3)
```

该式说明 RoPE 如何将相对位置 $`i-j`$ 直接编码进注意力分数，使模型能有效捕捉 token 之间的位置关系。

### 2.2 用于高效注意力分数近似的向量量化

向量量化（Buzo et al., 1980）是一种数据压缩技术，将输入向量映射到从学习得到的码本中选取的有限码字集合。形式化地，给定数据分布为 $`\mathcal{D}`$ 的输入空间 $`X\subseteq\mathbb{R}^{1\times d}`$ ，向量量化旨在构造一个含 $`L`$ 个码字的码本 $`C=\lbrace c_1,c_2,\dots,c_L\rbrace\subset\mathbb{R}^{1\times d}`$ ，以最小化如下目标：

```math
J(C)=\mathbb{E}_{x\sim\mathcal{D}}\left[\|x-\hat{x}\|^2\right] \qquad(4)
```

其中 $`x\in\mathbb{R}^{1\times d}`$ 表示输入向量， $`\hat{x}=c_{f(x;C)}`$ 表示量化后的向量， $`f(x;C)`$ 表示将 $`x`$ 映射到其最近码字的量化函数：

```math
f(x;C)=\mathrm{argmin}_j\|x-c_j\|^2 \qquad(5)
```

寻找最优码本 $`C`$ 的计算代价很高，因此通常采用 LBG 和 k-means++（Linde et al., 1980; Arthur and Vassilvitskii, 2007）等近似算法来寻找次优但有效的码本。得到码本后，向量量化用输入 $`x`$ 的索引 $`s=f(x;C)`$ 代替原始向量来压缩 $`x`$ 。由于索引的存储需求远低于原始向量，向量量化可获得显著的数据压缩比。

多项研究（Lingle, 2024; Zhang et al., 2024; Liu et al., 2024a）探索了将向量量化应用于 LLM 的 post-PE key 状态，以高效近似注意力分数。设 $`s\in\lbrace 1,2,\dots,L\rbrace^{1\times n}`$ 表示所有 post-PE key 状态的码字索引向量，其长度为 $`n`$ ，每个元素 $`s_i\in\lbrace 1,2,\dots,L\rbrace`$ 表示第 $`i`$ 个 key 状态的码字索引。则 $`\tilde{k}_i`$ 可被量化为 $`\hat{k}_i=c_{s_i}`$ ，注意力分数 $`u_{i,j}`$ 可近似为：

```math
\hat{u}_{i,j}=\tilde{q}_i\hat{k}_j^\top=\tilde{q}_ic_{s_j}^\top \qquad(6)
```

该式说明了如何在无需对 $`\tilde{k}_j`$ 进行访存密集型访问的情况下近似注意力分数。

## 3 动机

### 3.1 码本的跨输入相似性

PQCache（Zhang et al., 2024）与 ClusterKV（Liu et al., 2024a）提出对 post-PE key 状态应用向量量化，并在 prefill 阶段为每个输入分别构造码本。然而，在推理期间构造码本需要对整个 KV cache 进行迭代访问，带来很高的访存开销。为解决这一局限，我们基于码本的跨输入相似性，研究对所有输入使用共享码本的可行性。

为量化码本 $`C_1`$ 与 $`C_2`$ 之间的相似性，我们将码本间的余弦相似度定义为度量，形式化为：

```math
\mathrm{sim}(C_1,C_2)=\frac{1}{2L}\sum_{i=1}^{L}\max_{j\in\lbrace 1,2,\dots,L\rbrace}\cos({c_1}_i,{c_2}_j)+\frac{1}{2L}\sum_{i=1}^{L}\max_{j\in\lbrace 1,2,\dots,L\rbrace}\cos({c_2}_i,{c_1}_j) \qquad(7)
```

其中 $`{c_1}_i,{c_1}_j\in C_1`$ ， $`{c_2}_i,{c_2}_j\in C_2`$ 。该度量计算的是：从一个码本中的每个码字到另一个码本中任意码字的最大余弦相似度的平均值。余弦相似度越接近 $`1`$ ，表示码本越相似；越接近 $`0`$ 或为负值，表示码本相似性越低。

我们使用 Llama-3.1-8B-Instruct 模型（Dubey et al., 2024），以及来自 FineWeb 数据集（Penedo et al., 2024）的两个随机样本（每个样本上下文长度约 32k token）进行实验。我们在两个样本上收集所有注意力 head 的 pre-PE 和 post-PE（此处使用 RoPE）key 状态，然后使用 k-means++ 算法（Arthur and Vassilvitskii, 2007）为每组 key 状态生成大小为 4096 个码字的码本，并利用式 (7) 计算 pre-PE 与 post-PE 码本的样本间余弦相似度。所得相似度如图 1 所示。

![图 1：pre-PE 与 post-PE 码本的样本间余弦相似度。](images/fig1.png)

根据实验结果，我们得到以下关键观察：

**观察 1：pre-PE 码本的跨输入相似度很高，说明可以使用共享码本有效近似不同输入的 key 状态。** pre-PE 码本的余弦相似度始终很高，在大多数层中超过 0.9，表明不同输入的码本之间有很强的相似性。这一发现说明 key 状态中的语义信息可能大体相似。

**观察 2：post-PE key 状态的位置依赖性阻碍了共享码本的直接应用。** post-PE 码本的相似度一致偏低，在 0.85 附近波动，部分层低于 0.8，说明不同输入之间的相似性较弱。原因在于 RoPE 使得位于不同位置的语义相近的 key 状态具有不同的表示。post-PE key 状态的位置依赖性使得很难构造出一个能有效量化所有可能位置上全部语义信息的单一码本。这种表示上的分歧成为直接在 post-PE key 状态上应用共享码本的关键挑战，因此需要开发一种与向量量化相兼容的新型位置编码方法。

### 3.2 向量量化的目标不一致

向量量化的优化目标是最小化近似 key 状态的均方误差（MSE），而注意力分数近似关注的是最小化注意力分数的 MSE。二者优化目标之间的这一差异引出一个根本性问题：向量量化的最优码本是否必然能给出最准确的注意力分数近似？

形式化地，设 $`C`$ 表示由向量量化构造的码本， $`J(C)`$ 表示使用 $`C`$ 时向量量化的 MSE， $`J^{\prime}(C)`$ 表示使用 $`C`$ 时注意力分数近似的 MSE。我们需要研究下式是否成立：

```math
\mathrm{argmin}_C J(C)\equiv\mathrm{argmin}_C J^{\prime}(C) \qquad(8)
```

为回答这一问题，我们分析 $`J`$ 与 $`J^{\prime}`$ 之间的关系。对于向量量化，目标 $`J`$ 可改写为：

```math
\begin{aligned}
J(C)&=\mathbb{E}_{\tilde{k}\sim\mathcal{D}^{\mathrm{key}}}\left[\|\tilde{k}-\hat{k}\|^2\right]\\
&=\mathbb{E}_{\tilde{k}\sim\mathcal{D}^{\mathrm{key}}}\left[(\tilde{k}-\hat{k})(\tilde{k}-\hat{k})^\top\right]
\end{aligned} \qquad(9)
```

其中 $`\mathcal{D}^{\mathrm{key}}`$ 表示 post-PE key 状态的分布， $`\hat{k}`$ 表示量化后的 key。对于注意力分数近似，目标 $`J^{\prime}`$ 表述为：

```math
\begin{aligned}
J^{\prime}(C)&=\mathbb{E}_{\tilde{k}\sim\mathcal{D}^{\mathrm{key}},\ \tilde{q}\sim\mathcal{D}^{\mathrm{query}}}\left[(\tilde{q}\tilde{k}^\top-\tilde{q}\hat{k}^\top)^2\right]\\
&=\mathbb{E}_{\tilde{k}\sim\mathcal{D}^{\mathrm{key}},\ \tilde{q}\sim\mathcal{D}^{\mathrm{query}}}\left[(\tilde{q}(\tilde{k}-\hat{k})^\top)^2\right]\\
&=\mathbb{E}_{\tilde{k}\sim\mathcal{D}^{\mathrm{key}},\ \tilde{q}\sim\mathcal{D}^{\mathrm{query}}}\left[(\tilde{k}-\hat{k})\tilde{q}^\top\tilde{q}(\tilde{k}-\hat{k})^\top\right]\\
&=\mathbb{E}_{\tilde{k}\sim\mathcal{D}^{\mathrm{key}}}\left[(\tilde{k}-\hat{k})H(\tilde{k}-\hat{k})^\top\right]
\end{aligned} \qquad(10)
```

其中 $`\mathcal{D}^{\mathrm{query}}`$ 表示 post-PE query 状态的分布， $`H=\mathbb{E}_{\tilde{q}\sim\mathcal{D}^{\mathrm{query}}}[\tilde{q}^\top\tilde{q}]\in\mathbb{R}^{d\times d}`$ 表示 query 状态的二阶矩矩阵。

只有当与 query 相关的 $`H`$ 正比于单位矩阵时，这两个目标才是一致的。为检验这种一致性，我们在一组输入样本上可视化 $`H`$ ，如图 2 所示。

![图 2：post-PE query 状态的二阶矩矩阵 H 的可视化。每个像素代表 H 中的一个元素；暖色对应较高的值，冷色对应较低的值。左：(a) 第 16 层，第 8 个 head；右：(b) 第 32 层，第 8 个 head。](images/fig2.png)

可视化结果表明， $`H`$ 并不正比于单位矩阵，呈现出非均匀且非对角的结构。这一结果揭示了向量量化目标 $`J`$ 与注意力分数近似目标 $`J^{\prime}`$ 之间存在根本性的不一致，暗示注意力分数近似可能不够准确。为验证这种目标不匹配的影响，我们在图 3 中比较了最小化目标 $`J`$ 的传统向量量化与直接最小化目标 $`J^{\prime}`$ 的查询感知变体（实现细节见第 4.2 节）。实验结果表明，查询感知方法在注意力分数近似上始终取得更低的平方误差。由此我们得到如下观察：

![图 3：传统向量量化与查询感知向量量化在注意力分数近似上的 MSE 对比。](images/fig3.png)

**观察 3：仅优化向量量化本身无法保证注意力分数的准确近似，原因是目标不一致，因此需要查询感知向量量化来弥合这一目标差距。**

## 4 方法

A2ATS 分为两个阶段。在离线预处理阶段（第 1 阶段），A2ATS 在一个有代表性的数据集上为每一层的每个注意力 head 构造一个共享码本。在推理阶段（第 2 阶段），A2ATS 对 key 状态应用量化函数，将其映射到最近的码字。在每个自回归解码步，A2ATS 首先利用码本和码字索引近似注意力分数，然后检索注意力分数最高的 top-K token 参与计算，从而减轻访问整个 KV cache 的内存开销。

### 4.1 窗口化旋转位置编码

如第 3.1 节所述，post-PE key 状态的位置依赖性阻碍了在向量量化过程中直接应用共享码本。一个看似直接的解决方案是对 pre-PE key 状态进行量化，然后在近似注意力分数时再引入 RoPE。然而，这种做法计算开销很大，因为每次推理都需要为每个 token 计算并应用旋转矩阵。

为克服这一低效问题，同时消除 post-PE key 状态固有的位置依赖性，我们提出窗口化旋转位置编码（Windowed Rotary Position Embedding，WRoPE）。该方法基于 Su (2023b)；Su (2023a) 的发现：基于 Transformer 的模型对非局部 token 的位置信息不敏感。WRoPE 的核心思想是：对局部 token（即窗口内的 token）使用标准 RoPE，对非局部 token（即窗口外的 token）使用近似的位置信息。具体而言，WRoPE 按如下方式计算注意力分数：

```math
u_{i,j}=\begin{cases}q_iR_{i-j}k_j^\top, & i-j\lt w\\ q_iR_bk_j^\top, & i-j\geq w\end{cases} \qquad(11)
```

其中 $`w`$ 是窗口大小，作为区分局部与非局部 token 的阈值， $`b`$ 是一个常数，表示非局部 token 的固定相对位置近似。对于局部 token（即 $`i-j\lt w`$ ），WRoPE 的作用与式 (3) 所定义的标准 RoPE 完全相同。对于窗口之外的非局部 token（即 $`i-j\geq w`$ ），与位置相关的旋转矩阵 $`R_{i-j}`$ 被替换为固定的旋转矩阵 $`R_b`$ ，即用常数偏移 $`b`$ 近似相对位置信息 $`(i-j)`$ 。于是，post-PE query 和 key 状态可计算为：

```math
\tilde{q}_i=q_iR_b,\quad \tilde{k}_i=k_i \qquad(12)
```

由于 post-PE key 状态 $`\tilde{k}_i`$ 与其 pre-PE 对应状态 $`k_i`$ 相同，WRoPE 将位置依赖性从 post-PE 表示中解耦，从而为后续的向量量化提供优化。

### 4.2 查询感知向量量化

如第 3.2 节所述，由于向量量化与注意力分数近似之间的目标不一致，传统向量量化无法实现准确的注意力分数近似。为解决这一局限，我们提出查询感知向量量化，一种直接优化注意力分数近似目标的定制化向量量化方法。具体而言，我们将传统向量量化中的欧氏距离平方 $`\|\tilde{k}-\hat{k}\|^2`$ 替换为由式 (10) 导出的查询感知二次型 $`(\tilde{k}-\hat{k})H(\tilde{k}-\hat{k})^\top`$ ，其中 $`H`$ 表示 query 状态的二阶矩矩阵。形式化地，查询感知向量量化最小化如下目标：

```math
J^{\prime}(C)=\mathbb{E}_{\tilde{k}\sim\mathcal{D}^{\mathrm{key}}}\left[(\tilde{k}-\hat{k})H(\tilde{k}-\hat{k})^\top\right] \qquad(13)
```

其中 $`\hat{k}=c_{f^{\prime}(\tilde{k};C)}`$ 表示量化后的 $`\tilde{k}`$ ，对应的查询感知量化函数为：

```math
f^{\prime}(\tilde{k};C)=\mathrm{argmin}_j(\tilde{k}-c_j)H(\tilde{k}-c_j)^\top \qquad(14)
```

在码本构造过程中，我们对目标函数进行重新表述，以便使用 k-means++（Arthur and Vassilvitskii, 2007）等传统高效的向量量化算法。具体来说，我们对正定矩阵 $`H=LL^T`$ 做 Cholesky 分解，其中 $`L\in\mathbb{R}^{d\times d}`$ 表示 Cholesky 因子。令

```math
z=\tilde{k}L,\quad C^z=CL,\quad \hat{z}=\hat{k}L \qquad(15)
```

其中 $`z\in\mathbb{R}^{1\times d}`$ 表示变换后的 key 状态。于是，注意力分数近似目标 $`J^{\prime}`$ 可重新推导为：

```math
\begin{aligned}
J^{\prime}(C)&=\mathbb{E}_{\tilde{k}\sim\mathcal{D}^{\mathrm{key}}}\left[(\tilde{k}-\hat{k})H(\tilde{k}-\hat{k})^\top\right]\\
&=\mathbb{E}_{\tilde{k}\sim\mathcal{D}^{\mathrm{key}}}\left[(\tilde{k}-\hat{k})LL^\top(\tilde{k}-\hat{k})^\top\right]\\
&=\mathbb{E}_{\tilde{k}\sim\mathcal{D}^{\mathrm{key}}}\left[(\tilde{k}L-\hat{k}L)(\tilde{k}L-\hat{k}L)^\top\right]\\
&=\mathbb{E}_{z\sim D^z}\left[(z-\hat{z})(z-\hat{z})^\top\right]
\end{aligned} \qquad(16)
```

量化函数 $`f^{\prime}`$ 可重新推导为：

```math
\begin{aligned}
f^{\prime}(\tilde{k};C)&=\mathrm{argmin}_j(\tilde{k}-c_j)H(\tilde{k}-c_j)^\top\\
&=\mathrm{argmin}_j(\tilde{k}L-c_jL)(\tilde{k}L-c_jL)^\top\\
&=\mathrm{argmin}_j(z-c^z_j)(z-c^z_j)^\top\\
&=f(z;C^z)
\end{aligned} \qquad(17)
```

其中 $`f(z;C^z)`$ 表示传统向量量化的量化函数。于是可以推出：

```math
\hat{z}=\hat{k}L=c_{f^{\prime}(\tilde{k};C)}L=c^z_{f(z;C^z)} \qquad(18)
```

式 (16) 和 (18) 表明，注意力分数近似的目标等价于在变换后的 $`z`$ 上进行传统向量量化的目标。这种对齐使得我们能够在码本构造过程中使用传统的高效向量量化算法。在离线预处理阶段，我们在一个有代表性的数据集上收集 $`z`$ ，并使用 k-means++（Arthur and Vassilvitskii, 2007）构造其码本 $`C^z`$ 。然后， $`\tilde{k}`$ 对应的原始共享码本 $`C`$ 计算为：

```math
C=C^zL^{-1} \qquad(19)
```

在推理时，通过查询感知量化函数计算 $`\tilde{k}`$ 的码字索引：

```math
f^{\prime}(\tilde{k};C)=\mathrm{argmin}_j(\tilde{k}L-c_jL)(\tilde{k}L-c_jL)^\top \qquad(20)
```

设 $`s\in\lbrace 1,2,\dots,L\rbrace^{1\times n}`$ 表示应用查询感知向量量化之后所有 key 状态的码字索引向量，其中 $`s_j=f^{\prime}(\tilde{k}_j;C)`$ 。则注意力分数近似为：

```math
\hat{u}_{i,j}=\tilde{q}_i\hat{k}_j=\tilde{q}_ic_{s_j} \qquad(21)
```

### 4.3 异构推理设计

尽管通过向量量化近似注意力分数、再有选择地检索 top-K token 参与计算可以降低访存开销，但 KV cache 占用大量 GPU 显存的问题仍未解决。为减小 KV cache 的内存占用、支持更大的 batch size 以提升 GPU 利用率，我们设计了一个异构推理系统。我们将所提出的 A2ATS 的解码过程划分为三个部分：

(1) 基于 GPU 的模型执行：所有模型权重常驻 GPU 显存。推理期间，涉及模型权重的计算在 GPU 上执行。

(2) 基于 GPU 的注意力分数近似：码本存放在 GPU 上。推理时，GPU 首先执行量化函数为 key 状态分配码字，然后利用码本和索引计算注意力权重近似，最后收集 top-K token 的索引。

(3) 基于 CPU 的选择性注意力：完整的 KV cache 保存在 CPU 内存中。解码时，top-K token 索引与当前 query 状态被传输到 CPU，在 CPU 上执行选择性注意力计算以得到注意力输出。该输出随后被传回 GPU 进行后续计算。

该设计旨在最小化 CPU 与 GPU 之间的数据传输，从而降低延迟。此外，为充分利用 CPU 的线程级并行和 SIMD 能力，我们实现了针对 CPU 执行优化的定制化选择性注意力 kernel。

## 5 实验

### 5.1 实验设置

**任务。** 我们使用 RULER（Hsieh et al., 2024）作为下游任务评测基准。这一合成基准包含十三个子任务，分为四类：信息检索、多跳追踪、信息聚合和问答。它评测 LLM 的长上下文理解与推理能力，同时能有效揭示 KV cache 压缩方法造成的精度下降。

**模型。** 我们的主要实验在 Llama-3.1-8B-Instruct（Dubey et al., 2024）和 MegaBeam-Mistral-7B-512k（Wu et al., 2024）上进行。这两个模型具备长上下文处理能力，上下文窗口分别最长可达 128K 和 512K token。消融研究和端到端吞吐量评测则采用 Llama-3.1-8B-Instruct 模型。

**方法。** 在主实验中，我们将所提出的 A2ATS 与以下四种 KV cache 压缩方法以及全注意力基线进行比较：H2O（Zhang et al., 2023）、SnapKV（Li et al., 2024）、Quest（Tang et al., 2024）、MagicPIG（Chen et al., 2025）。为保证公平比较，所有 KV cache 压缩方法的稀疏率均控制在 0.06 左右。详细讨论见附录 A。对于消融研究，我们在 Llama-3.1-8B-Instruct 上评估以下配置：

- **Baseline**：使用标准 RoPE 和传统向量量化。
- **WRoPE**：使用 WRoPE 和传统向量量化。
- **QAVQ**：使用标准 RoPE 和查询感知向量量化。
- **A2ATS**：所提出的方法，同时使用 WRoPE 和查询感知向量量化。

**实现细节。** WRoPE 的超参数 $`w`$ 和 $`b`$ 分别设置为 $`64`$ 和 $`2048`$ 。查询感知向量量化的码本大小均为 4096，由一组样本输入构造而成，这些输入包含从 FineWeb（Penedo et al., 2024）中随机采样的约 64K token 文本，以及 16K token 的随机生成 uuid 字符串。端到端加速实验在配备一块 80GB 显存的 NVIDIA H800 GPU 和 Intel Xeon Platinum 8469C CPU 的服务器上进行。

### 5.2 下游任务的主要结果

| 模型 | 稀疏率↓ | 辅助内存↓ | 16K | 32K | 64K | 96K | 平均 |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 1.000 | 0.000 | 94.4 | 91.9 | 85.9 | 83.1 | 88.8 |
| H2O | 0.060 | 0.008 | 27.6 | 30.6 | 24.9 | 25.0 | 27.0 |
| SnapKV | 0.060 | 0.008 | 72.7 | 75.1 | 72.2 | 70.7 | 72.7 |
| Quest | 0.060 | 0.031 | 84.3 | 84.0 | 80.0 | 74.4 | 80.7 |
| MagicPIG | 0.068 | 2.344 | 92.3 | 87.6 | 83.9 | 79.1 | 85.7 |
| A2ATS | 0.060 | 0.008 | 92.2 | 90.4 | 84.3 | 79.6 | 86.6 |
| MegaBeam-Mistral-7B-512K | 1.000 | 0.000 | 91.8 | 88.2 | 83.3 | 83.4 | 86.7 |
| H2O | 0.060 | 0.008 | 22.5 | 23.4 | 20.7 | 22.6 | 22.3 |
| SnapKV | 0.060 | 0.008 | 69.3 | 68.5 | 69.5 | 65.2 | 67.6 |
| Quest | 0.060 | 0.031 | 81.5 | 80.8 | 76.7 | 74.4 | 78.4 |
| MagicPIG | 0.064 | 2.344 | 88.7 | 85.2 | 82.6 | 81.8 | 84.6 |
| A2ATS | 0.062 | 0.008 | 91.6 | 88.1 | 83.4 | 82.2 | 86.3 |

表 1：RULER 基准上稀疏率、辅助内存占用与精度的比较。“辅助内存”指“辅助内存占用”，表示相对于原始 key cache，KV cache 压缩方法所带来的额外内存占用。“16K”、“32K”、“64K”和“96K”表示输入上下文长度。精度列为 Accuracy↑。

表 1 比较了不同方法在 RULER 上的精度，以及注意力稀疏率和辅助内存开销。实验结果得出以下结论：

**在相当的稀疏率下，A2ATS 的精度下降最小。** 对于 Llama 模型，A2ATS 的平均精度为 86.6，优于 H2O（27.0）、SnapKV（72.7）、Quest（80.7）和 MagicPIG（85.7）。对于 Mistral 模型，A2ATS 的平均精度为 86.3，超过 H2O（22.3）、SnapKV（67.6）、Quest（78.4）和 MagicPIG（84.6）。值得注意的是，A2ATS 取得这些精度时，其稀疏率（Llama 为 0.060，Mistral 为 0.062）与 H2O、SnapKV 和 Quest 相当，并低于 MagicPIG（Llama 为 0.068，Mistral 为 0.064）。这些结果表明 A2ATS 具有更优的精度保持能力。

**与现有方法相比，A2ATS 带来的辅助内存开销相当或更低。** A2ATS 的辅助内存占用（0.008）与基于驱逐的方法（即 H2O 和 SnapKV）相同，同时显著比基于检索的方法（即 Quest（0.031）和 MagicPIG（2.344））更节省内存。这种高效性来自向量量化的固有特性：每个注意力 head 中的每个 token 只需要一个码字索引，无需存储逐页元数据（Quest）或庞大的 LSH 表（MagicPIG）。

### 5.3 消融研究

| 配置 | 16K↑ | 32K↑ | 64K↑ | 96K↑ | 平均↑ |
|---|---|---|---|---|---|
| Baseline | 86.4 | 86.3 | 81.5 | 71.3 | 81.4 |
| WRoPE | 92.3 | 90.0 | 82.8 | 78.4 | 85.9 |
| QAVQ | 91.7 | 86.9 | 76.3 | 69.4 | 81.1 |
| A2ATS | 92.2 | 90.4 | 84.3 | 79.6 | 86.6 |

表 2：关于 WRoPE 与查询感知向量量化对精度重要性的消融研究。

表 2 验证了 WRoPE 与查询感知向量量化在提升模型精度方面的有效性。实验结果得出以下结论：(1) WRoPE 是利用共享码本进行注意力分数近似的基础。(2) 查询感知向量量化通过对齐向量量化与注意力分数近似的目标，进一步提升了模型精度。详细分析见附录 B。

### 5.4 端到端推理加速

![图 4：Llama-3.1-8B-Instruct 在不同上下文长度和 batch size 下的端到端推理吞吐量。(a) 上下文长度 16K 下的推理吞吐量；(b) 上下文长度 64K 下的推理吞吐量。（纵轴：吞吐量，token/s；横轴：batch size；蓝线 Full Attention，橙线 Ours。）](images/fig4.png)

图 4 比较了所提出的 A2ATS 与全注意力在 Llama-3.1-8B-Instruct 上的推理吞吐量。在上下文长度为 16K 时，对于较小的 batch size（ $`\leq 5`$ ），A2ATS 的吞吐量最初略低于全注意力，这主要是由于 CPU-GPU 数据传输开销。随着 batch size 增大，A2ATS 的吞吐量线性增长并超过 100 tokens/s，而全注意力由于显存带宽瓶颈停滞在 80 tokens/s 以下，并在 batch size 为 22 时显存溢出。A2ATS 达到超过 160 tokens/s 的峰值吞吐量，相对全注意力加速 2.1 倍，最大 batch size 超过 64。这一趋势在 64K 上下文长度下更为明显：全注意力在 batch 超过 5 时就难以支撑，而 A2ATS 可服务最大 16 的 batch size，吞吐量最高达 45 tokens/s，带来 $`2.7\times`$ 的性能优势。这些结果凸显了 A2ATS 在缓解长上下文 LLM 服务显存瓶颈方面的潜力。

## 6 相关工作

**基于量化的 KV cache 压缩。** 这类方法旨在使用更低位宽表示 KV cache 元素来压缩 KV cache（Liu et al., 2024b; Hooper et al., 2024）。然而，它们通常面临压缩比有限以及反量化过程带来额外计算开销的挑战。

**基于驱逐的 KV cache 压缩。** 这类方法旨在直接将不重要的 token 从内存中驱逐，以减小 KV cache 大小（Xiao et al., 2024; Zhang et al., 2023; Li et al., 2024; Yang et al., 2024b）。这些方法通常记录每个 token 的注意力权重统计量。当 KV cache 达到容量上限时，它们利用启发式规则和历史统计量预测哪些 token 在未来解码中更可能获得较高的注意力权重，然后保留这些 token 并驱逐其余的。尽管这些方法通常额外开销较低，但往往导致明显的性能下降。

**基于检索的 KV cache 压缩。** 这类方法将整个 KV cache 保留在内存中，同时有选择地检索对当前推理至关重要的 token。Quest（Tang et al., 2024）将连续的 KV cache 切分为页，并在 prefill 期间为每页预先计算必要的元数据。解码时，它选择 top-K 关键的 cache 页参与选择性注意力计算。PQCache（Zhang et al., 2024）和 ClusterKV（Liu et al., 2024a）对 key 状态进行向量量化，并在 prefill 期间为每个输入分别构造码本。解码时，系统使用码本的码字近似注意力分数，然后检索 top-K token 参与计算。MagicPIG（Chen et al., 2025）对 query 和 key 状态使用局部敏感哈希（LSH）进行 token 检索。尽管这些方法与基于驱逐的方法相比通常性能下降更低，但它们的性能仍不尽如人意，并带来额外开销。

## 7 结论

本文提出 A2ATS，一种新的检索式 KV cache 压缩方法。首先，我们提出窗口化旋转位置编码，将位置依赖性从位置编码之后的 query 和 key 状态中解耦。然后，我们提出查询感知向量量化，以实现准确的注意力分数近似。接着，我们引入用于 KV cache 卸载的异构推理设计，增大了可用的 batch size。实验结果表明，与现有方法相比，A2ATS 在开销相当或更低的情况下实现了更低的性能下降，从而将长上下文服务吞吐量最高提升 $`2.7\times`$ 。

## 8 局限性

本工作的局限性可归纳为两个主要方面。第一，尽管 A2ATS 在访问相当比例 KV cache 的情况下，精度下降低于现有方法，但仍存在不可忽视的性能下降。这提示未来工作可以研究自适应的注意力稀疏度分配策略，根据各层和各注意力 head 的上下文重要性动态优化其稀疏率。第二，尽管 A2ATS 将长上下文服务吞吐量最高提升 $`2.7\times`$ ，但我们当前的实现仅限于单 GPU 部署。未来研究可进一步探索：(1) 面向规模化部署的分布式多 GPU 系统设计；(2) 与 MoonCake（Qin et al., 2024）等分离式 LLM 服务架构的集成。

## 致谢

感谢所有审稿人富有见地的意见。本工作得到国家自然科学基金（No. 62472330）资助。

## 参考文献

参考文献列表保持原文（英文），此处从略；见 arXiv:2502.12665。

## 附录 A 方法配置

在主实验中，我们比较以下五种 KV cache 压缩方法以及全注意力基线：

- H2O（Zhang et al., 2023）：一种基于驱逐的方法，保留 heavy hitter token 和最近的 token；
- SnapKV（Li et al., 2024）：一种基于驱逐的方法，根据观察窗口内的统计量保留重要 token；
- Quest（Tang et al., 2024）：一种基于检索的方法，根据 KV cache 页的元数据选择 token；
- MagicPIG（Chen et al., 2025）：一种基于检索的方法，利用 LSH 进行 token 采样；
- A2ATS：所提出的方法。

为保证公平比较，所有 KV cache 压缩方法的稀疏率均控制在 0.06 左右，即每次推理大约访问 6% 的 KV cache。需要注意的是，本文所讨论的稀疏率与 MagicPIG（Chen et al., 2025）中的 $`\mathrm{cost}_2`$ 定义不同。具体而言， $`\mathrm{cost}_2`$ 衡量的是相对于全注意力的计算开销（FLOPs）比例，而我们的稀疏率衡量的是相对于全注意力的访存开销（MOPs）比例。由于注意力模块通常被认为是访存受限的（Kim et al., 2023），我们认为后一指标能更有意义地反映潜在的开销降低。此外，为与 MagicPIG 保持一致（Xiao et al., 2024），最初的 4 个 token 和最近的 64 个 token 被静态保留。各方法的详细配置见表 3。

| 方法 | 配置 |
|---|---|
| H2O | hh_size = 0.06 $`\times`$ input_length |
| SnapKV | prompt_capacity = 0.06 $`\times`$ input_length |
| Quest | page_size = 32, ratio = 0.06 |
| MagicPIG | K = 10, L = 150 |
| A2ATS | topk = 0.03 |

表 3：KV cache 压缩方法的配置。

## 附录 B 消融研究的详细分析

表 2 验证了 WRoPE 与查询感知向量量化在提升模型精度方面的有效性。实验结果得出以下结论：

**WRoPE 是利用共享码本进行注意力分数近似的基础。** WRoPE 相比基线平均提升 +4.5，且在所有上下文长度上均有一致的增益。这一结果证实了 WRoPE 在防止位置编码引起的 key 状态表示分歧方面的关键作用。

**查询感知向量量化通过对齐向量量化与注意力分数近似的目标，进一步提升了模型精度。** 包含查询感知向量量化的完整方法展现出进一步的提升，尤其是在较长的上下文长度上（64K 上 +1.5，96K 上 +1.2）。然而，单独使用查询感知向量量化并不优于传统向量量化。这是因为查询感知向量量化依赖于对 query 二阶矩矩阵的估计，即 $`H=\mathbb{E}_{\tilde{q}\sim\mathcal{D}^{\text{query}}}[\tilde{q}^\top\tilde{q}]`$ （第 4.2 节，式 13）。RoPE 引起的位置依赖性导致 $`\tilde{q}^\top\tilde{q}`$ 的表示出现分歧，妨碍了对 $`H`$ 的准确估计，从而降低精度。WRoPE（消除位置依赖性）与查询感知量化（对齐向量量化与注意力分数近似的目标）之间的协同，最终带来了最先进的性能。

## 附录 C LongBench 上的补充实验

为进一步验证所提方法在真实任务上的有效性，我们在 LongBench（Bai et al., 2024）的 6 个任务（HotpotQA、MultiFieldQA-en、QMSum、TriviaQA、PassageRetrieval-en 和 RepoBench-P）上进行了补充实验。所有 KV cache 压缩方法的配置与第 5.1 节相同。

| 模型 | 稀疏率↓ | HpQA | MfQA | QMS | TrQA | PRe | RBP | 平均 |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 1.00 | 58.41 | 56.43 | 25.01 | 91.47 | 100.0 | 56.37 | 64.62 |
| H2O | 0.060 | 57.44 | 49.72 | 24.09 | 91.55 | 99.50 | 52.28 | 62.43 |
| SnapKV | 0.060 | 57.38 | 54.12 | 24.59 | 90.92 | 99.50 | 54.36 | 63.48 |
| Quest | 0.060 | 57.79 | 55.49 | 24.58 | 90.70 | 99.50 | 53.94 | 63.67 |
| MagicPIG | 0.068 | 57.80 | 55.99 | 25.26 | 90.82 | 99.50 | 55.31 | 64.11 |
| A2ATS | 0.060 | 58.03 | 56.84 | 25.03 | 91.63 | 99.50 | 56.27 | 64.55 |

表 4：LongBench 上的实验结果（精度列，越高越好）。

表 4 比较了不同方法的精度以及注意力稀疏率。实验结果表明，在稀疏率相当的情况下，所提出的 A2ATS 优于其他基线，凸显了我们所提方法在更广泛的长上下文任务上的有效性。
