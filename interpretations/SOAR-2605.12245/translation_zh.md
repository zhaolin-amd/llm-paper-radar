> 中文翻译（复述，非逐字翻译）：SOAR: Scale Optimization for Accurate Reconstruction in NVFP4 Quantization，arXiv: [2605.12245](https://arxiv.org/abs/2605.12245)。以下按原文章节顺序用中文重新叙述，公式、表格数字保持原样。

# SOAR：面向 NVFP4 量化的精确重建尺度优化

作者：Chengzhu Bao、Xianglong Yan、Zhiteng Li、Guangshuo Qin（上海交通大学）、Guanghua Yu（腾讯混元）、Yulun Zhang（上海交通大学，通讯作者）。代码与模型计划发布于 https://github.com/steven-bao1/SOAR 。

## 摘要

NVFP4 是近来很受关注的 4-bit 微缩放（microscaling）格式，数值保真度高，且有原生硬件支持。但现有方法的效果并不理想，原因有二：尺度（scale）的选择不够灵活；量化尺度与反量化尺度被绑在一起处理。

论文提出 SOAR（Scale Optimization for Accurate Reconstruction），一种提升 NVFP4 精度的训练后量化（PTQ）框架，由两部分组成：

- CJSO（Closed-form Joint Scale Optimization）：以重建误差最小化为目标，推导出解析解，联合优化全局尺度与块级尺度；
- DSS（Decoupled Scale Search）：把高精度的"量化尺度"与受硬件约束的"反量化尺度"拆开，通过离散搜索缓解尺度本身被量化所带来的精度损失。

多个 LLM 上的实验表明，在相同显存占用、无额外硬件开销的前提下，SOAR 稳定优于现有 NVFP4 量化基线。

## 1 引言

LLM 的能力很大程度来自规模扩张（Qwen、LLaMA 等持续变大），但显存与算力需求让边缘部署和低延迟场景很困难。量化是常用的解决手段：用更低位宽表示参数，既省显存又能借助低精度硬件加速。早期工作集中在 INT8/INT4 等整数格式，近期转向更贴合 LLM 张量分布的低精度浮点格式，其中 MXFP4 与 NVFP4 这两种微缩放格式最受关注。它们采用分层量化：同一个块内的元素共享一个缩放因子。浮点表示与 LLM 权重的重尾分布更匹配，细粒度的块级缩放又提升了局部重建精度，而且 NVIDIA Blackwell GPU 原生支持。

![图 1：Qwen3-8B 在 NVFP4 量化下的零样本表现](images/fig1.png)

针对微缩放格式已有一批工作：4over6 与 MR-GPTQ 都是基于 MSE 搜索缩放因子，后者还结合了 GPTQ 和块级 Hadamard 旋转；另一些工作也强调块级旋转/变换对缓解离群值导致的性能崩塌很重要；最新的工作用"溢出感知"和"宏块"策略在不改硬件的前提下扩大动态范围；RaZeR 则把 NVFP4 中冗余的"零"重新映射到额外数值上，在同样存储下提升精度。图 1 显示这些方法确实在一定程度上改善了 NVFP4。

![图 2：SOAR 的动机。(a) 权重分布对比：现有缩放策略对 LLM 权重拟合欠佳，SOAR 能自适应拟合；(b) 耦合缩放问题：硬件对反量化尺度的约束传导到了量化尺度，SOAR 通过解耦消除这一限制](images/fig2.png)

作者指出仍有两个瓶颈没被解决（图 2）：

1. 现有方法主要靠确定性规则算全局/块级尺度。即便是 4over6 这样的自适应策略，也只是在两个预设范围间二选一，分辨率不足以刻画大模型里复杂、不规则的权重分布。
2. 在微缩放量化里，同一个被量化过的块级尺度既用于量化又用于反量化，尺度的量化误差因此同时影响两个过程。实际上反量化必须遵守硬件限制，但量化过程本身可以用更高精度的尺度，因为最终存储的只有 FP4 权重矩阵和一个量化过的反量化尺度。

为此提出 SOAR。第一步 CJSO：对重建误差分别关于全局尺度和块级尺度求导，得到闭式更新，迭代地联合优化两种尺度。第二步 DSS：把块级尺度拆成一个全精度的量化尺度和一个受硬件约束、模拟推理时 E4M3 量化的反量化尺度，然后设计离散搜索，同时探索两个尺度的候选空间，选出重建误差最小的组合。两者合起来就是 SOAR。结果：Qwen3-8B 在 NVFP4 下 5 个零样本任务平均精度 70.68，而此前最佳（SOTA）为 70.12。

贡献归纳如下：

- 提出 SOAR，一个无需额外硬件开销、能精确重建的 NVFP4 PTQ 框架；
- 提出 CJSO，通过解析闭式更新联合优化全局与块级尺度；
- 提出 DSS，解耦量化与反量化尺度并做离散搜索，减少 E4M3 块级尺度带来的精度损失；
- 在多种 LLM 上稳定超过现有 NVFP4 基线，且显存占用不变。

## 2 相关工作

### 2.1 LLM 的训练后量化

PTQ 不需要重训练，是高效部署的主流手段。现有策略可分三类：

- 混合精度：按量化敏感度分配不同位宽。Quik 及后续工作大部分参数用 INT4，少量离群通道保留为 INT8 或 FP16；Slim-LLM 等做 1-bit 粒度的更细位宽分配，重要权重多给 bit。
- 补偿类：GPTQ 用 Hessian 信息调整全精度权重以降低重建误差；GPTAQ、QEP 考虑输入误差；BOA 改进 Hessian 估计。
- 变换类：在量化前做等价变换压平分布。AWQ、SmoothQuant 做逐通道缩放；QuaRot 等一系列工作用旋转变换压平激活分布。

这些方法为整数量化设计，对微缩放格式（数值特性不同、缩放受硬件限制）往往效果打折。

### 2.2 微缩放浮点格式

MXFP4 和 NVFP4 的参数按块共享缩放因子，有原生硬件支持，是低比特部署的有力选项。针对它们的工作包括：4over6 在 6 和 4 两种缩放范围间自适应选择；MR-GPTQ 通过重建感知搜索细化缩放因子，并把 GPTQ 和块级 Hadamard 旋转结合；其他工作表明全局旋转甚至会损害性能，块级变换更能缓解离群值；Chhugani 等提出 Overflow-Aware Scaling 与 Macro Block Scaling 提升 MXFP4 保真度；ARCQuant 用量化残差通道扩充激活；RaZeR 重映射冗余零。作者认为这些方法对块级尺度都只用简单固定规则，而近期研究（Zhang 等）已指出缩放因子不准是误差来源；再加上硬件限制的块尺度同时影响量化与反量化，会带来额外误差。SOAR 的做法是解析地确定缩放因子并解耦两个过程。

## 3 方法

![图 3：SOAR 总览。左侧是迭代式尺度精炼框架；右上是 CJSO，给出全局与块级尺度的联合更新；右下是 DSS，解耦量化/反量化尺度，通过联合离散搜索缓解精度损失](images/fig3.png)

本节先回顾 NVFP4 量化（3.1），再讲 CJSO（3.2）和 DSS（3.3），最后把两者组合成完整框架（3.4）。

### 3.1 预备知识

NVFP4 是分层的块级低精度浮点格式：元素用 FP4（E2M1），采用两级缩放，一个是整张张量共用的 FP32 全局尺度，另一个是每 16 个元素一组的 FP8（E4M3）块级尺度。对高精度张量 $`X`$ ，量化过程写作：

```math
\alpha=\frac{\max(|X|)}{M_{\text{FP4}}\cdot M_{\text{FP8}}},\quad\Delta_{i}=\mathcal{Q}_{\text{E4M3}}\!\left(\frac{\max\left(|X_{i}|\right)}{\alpha\cdot M_{\text{FP4}}}\right), \qquad(1)
```

```math
\bar{X}=\begin{cases}\frac{1}{2}\left\lceil\frac{2X}{\alpha\Delta}\right\rfloor,&\left|\frac{X}{\alpha\Delta}\right|\lt 2\\\left\lceil\frac{X}{\alpha\Delta}\right\rfloor,&2\leq\left|\frac{X}{\alpha\Delta}\right|\lt 4\\2\left\lceil\frac{X}{2\alpha\Delta}\right\rfloor,&4\leq\left|\frac{X}{\alpha\Delta}\right|\leq 6.\end{cases} \qquad(2)
```

其中 $`M_{\text{FP4}}`$ 与 $`M_{\text{FP8}}`$ 分别是 FP4（E2M1）和 FP8（E4M3）的最大可表示值，即 6 和 448； $`\mathcal{Q}_{\text{E4M3}}`$ 是 FP8（E4M3）量化函数； $`\lceil\cdot\rfloor`$ 表示四舍五入。对应的反量化为：

```math
\hat{X}=\bar{X}\cdot(\alpha\Delta), \qquad(3)
```

这里 $`\Delta`$ 是作用于每个 16 元素组的块级缩放向量。

### 3.2 闭式联合尺度优化（CJSO）

动机：现有 NVFP4 方法用简单的启发式公式（如按最大值缩放）或在很小的候选集里离散搜索来确定全局和块级尺度，结果通常次优。尤其是 FP32 全局尺度，只用固定规则或粗糙的离散空间，很难刻画 LLM 复杂的权重分布。因此需要一种更有原则的解析方法，把尺度确定当作一个联合优化问题。

CJSO 直接最小化原始权重 $`W`$ 与反量化权重 $`\hat{W}`$ 之间的重建误差：

```math
\min_{\alpha,\lbrace \Delta_{i}\rbrace }\mathcal{L}=\sum_{i}\left\|W_{i}-Q_{i}\cdot(\alpha\Delta_{i})\right\|_{2}^{2}, \qquad(4)
```

其中 $`Q_{i}=\mathcal{Q}_{\text{FP4}}(W_{i}/(\alpha\Delta_{i}))`$ 是 FP4 量化结果。

直接优化很难，因为 $`Q_{i}`$ 是离散的，且同时依赖 $`\alpha`$ 和 $`\Delta_{i}`$ 。但只要固定 $`Q_{i}`$ 的取值，目标就变成关于缩放因子的二次函数，于是可以令一阶条件 $`\frac{\partial\mathcal{L}}{\partial\alpha}=0`$ 与 $`\frac{\partial\mathcal{L}}{\partial\Delta_{i}}=0`$ 得到闭式更新。

全局尺度：给定各块尺度 $`\Delta_{i}`$ ，最优的张量级尺度为

```math
\alpha^{*}=\frac{\sum_{i=1}^{N}\sum_{j\in\text{block}_{i}}W_{ij}\cdot Q_{ij}\cdot\Delta_{i}}{\sum_{i=1}^{N}\sum_{j\in\text{block}_{i}}Q_{ij}^{2}\cdot\Delta_{i}^{2}}. \qquad(5)
```

块级尺度：固定 $`\alpha`$ 后，每个块的尺度可独立拟合其局部分布：

```math
\Delta_{i}^{*}=\frac{\sum_{j\in\text{block}_{i}}W_{ij}\cdot Q_{ij}\cdot\alpha}{\sum_{j\in\text{block}_{i}}Q_{ij}^{2}\cdot\alpha^{2}}, \qquad(6)
```

得到的 $`\Delta_{i}^{*}`$ 随后要投影到最近的 FP8（E4M3）可表示值上。

迭代方案：求最优尺度和 FP4 赋值 $`Q`$ 构成一个坐标下降式的优化。用 NVFP4 标准的按最大值规则初始化 $`\alpha`$ 与 $`\Delta_{i}`$ ，然后迭代更新全局尺度、块级尺度和量化矩阵 $`Q`$ ：每次尺度更新后，在新尺度下重新做 FP4 量化得到新的 $`Q`$ 。

### 3.3 解耦尺度搜索（DSS）

动机：NVFP4 的块级缩放因子受硬件 FP8（E4M3）精度限制，本身就有量化误差，这个误差还会同时传到量化与反量化两个阶段，直接影响重建精度。而现有方法用同一个块级缩放因子兼顾两者，没有区分，使得低精度约束下两个过程无法分别优化，限制了尺度设计的表达力。

解耦的表述：NVFP4 的存储内容由硬件决定：一个张量级 FP32 全局尺度 $`\alpha`$ 、块级 FP8（E4M3）反量化尺度 $`\Delta_{i}^{d}`$ 和 4-bit（E2M1）权重矩阵。关键观察是， $`\Delta_{i}^{d}`$ 必须是 FP8 才能兼容硬件，但量化时决定 FP4 赋值所用的尺度并不受此约束，两个过程存在天然的不对称性。

基于此，把块级缩放拆成高精度的量化尺度 $`\Delta_{i}^{q}`$ 和受硬件限制的反量化尺度 $`\Delta_{i}^{d}`$ ：前者通过影响权重取整来决定 FP4 赋值，后者负责重建。NVFP4 量化被重新表述为：

```math
\min_{\Delta_{i}^{q}\in\mathbb{R},\Delta_{i}^{d}\in\text{FP8}}\mathcal{L}=\sum_{i}\left\|W_{i}-\mathcal{Q}_{\text{FP4}}\!\left(\frac{W_{i}}{\alpha\Delta_{i}^{q}}\right)\cdot(\alpha\Delta_{i}^{d})\right\|_{2}^{2}. \qquad(7)
```

这样 $`\Delta_{i}^{q}`$ 决定量化时权重映射到哪个 FP4 档位， $`\Delta_{i}^{d}`$ 是硬件约束下真正存储的缩放因子，量化过程便可在高精度空间里优化，而不被重建所用的低精度尺度束缚。

联合搜索：对每个块联合优化 $`\Delta_{i}^{q}`$ 与 $`\Delta_{i}^{d}`$ 。因为两者共同决定最终重建误差，单独优化其中一个常得到次优的 FP4 赋值，所以把问题表述为对尺度对的局部联合搜索：

(i) 初始化：用 3.1 节的按最大值规则初始化 $`\alpha`$ 和块级反量化尺度 $`\Delta_{i}^{d}`$ ，初始量化尺度取 $`\Delta_{i}^{q}=\Delta_{i}^{d}`$ 。

(ii) 联合精炼：在每个块内对 $`(\Delta_{i}^{q},\Delta_{i}^{d})`$ 做局部联合搜索。反量化尺度的候选值限制在附近的 FP8 可表示值（因最终要存储，必须满足硬件要求）；量化尺度则在初始值周围做连续的乘性扰动，以高精度搜索，从而更灵活地控制 FP4 赋值。对每个候选对，计算重建目标：

```math
\mathcal{L}_{i}=\left\|W_{i}-\mathcal{Q}_{\text{FP4}}\!\left(\frac{W_{i}}{\alpha\Delta_{i}^{q}}\right)\cdot(\alpha\Delta_{i}^{d})\right\|_{2}^{2}, \qquad(8)
```

并选使块级重建误差最小的那一对。这样 $`\Delta_{i}^{q}`$ 找到更合适的 FP4 映射，而 $`\Delta_{i}^{d}`$ 保证反量化与硬件兼容。

![图 4：重建 MSE 的收敛情况。(a)(b) 分别为注意力和 MLP 模块的优化过程，SOAR 能稳定达到比仅用 CJSO 更低的误差平台](images/fig4.png)

### 3.4 SOAR 整体框架

如附录 C 的算法所示，SOAR 把 CJSO 与 DSS 合成一个统一的迭代框架，每轮包含两个阶段：闭式解析尺度更新与解耦局部搜索。

闭式更新：从初始尺度出发，先在当前 FP4 赋值下用一步闭式优化更新张量级全局尺度 $`\alpha`$ 与块级尺度 $`\Delta_{i}`$ 。这一步能快速把优化推到低误差区域，并为随后的搜索提供精确先验。

解耦搜索：随后基于更新后的块级尺度做 DSS 精炼。对每个块，反量化尺度 $`\Delta_{i}^{d}`$ 限制为当前解附近最近的几个 FP8 可表示邻居（避免搜索开销过大且保持硬件兼容）；量化尺度 $`\Delta_{i}^{q}`$ 在此局部区域内高精度搜索，以得到更好的 FP4 赋值。重建误差最小的那一对进入下一轮。

交替执行解析优化与局部解耦搜索，既有闭式估计的效率，又有细粒度重建感知精炼的灵活性：CJSO 给 DSS 提供强先验，DSS 则补偿硬件 FP8 尺度造成的精度损失。图 4 显示 SOAR 在各迭代步上的 MSE 始终低于只用 CJSO 的基线。

## 4 实验

### 4.1 实验设置

实现：基于 PyTorch 与 HuggingFace Transformers，在 NVIDIA A800-80GB 上运行。需要校准数据的方法（如 GPTQ）使用 WikiText-2 的 128 条、序列长度 2048 样本。SOAR 迭代 15 轮以保证收敛，若相对 MSE 改善低于 $`10^{-3}`$ 则提前停止。更多细节见附录 B。

基线：与 4over6 和 RaZeR 这两个有代表性的 NVFP4 方法比较。由于 SOAR 本身不需要校准数据，也不依赖重建感知的校准，作者另外把它和 GPTQ 结合，并与原始 GPTQ 对比。

模型与评测：LLaMA-3.1（8B）-Instruct、LLaMA-3.2（1B/3B）-Instruct、Qwen3（4B/8B）。语言建模和下游任务都评测：零样本准确率用 WinoGrande、PIQA、HellaSwag、ARC-Easy/Challenge；另外用 MMLU 和 GSM8K 评估多领域知识与数学推理。

### 4.2 主要结果

零样本精度（表 1，W4A4 设置）。SOAR 在大多数任务和模型规模上稳定优于 NVFP4 基线。例如 Qwen3-8B 平均精度从 68.75（NVFP4）提升到 70.68，增益 +1.93，并超过 RaZeR；LLaMA3.2-3B-Instruct 上由 65.19（RaZeR）提升到 66.00，增益 +0.81，进一步缩小与 FP16 的差距。

表 1：NVFP4 量化主要结果（W4A4，5 个常识任务零样本准确率，越高越好；原文以粗体标最优）。

| Model | Method | WinoGrande | PIQA | HellaSwag | Arc-E | Arc-C | Avg. |
|---|---|---|---|---|---|---|---|
| LLaMA3.1 8B-Instruct | FP16 | 74.43 | 81.01 | 79.30 | 82.87 | 54.78 | 74.48 |
| | NVFP4 | 71.82 | 78.84 | 77.98 | 78.70 | 52.22 | 71.91 |
| | 4over6 | 71.03 | 80.25 | 77.96 | 78.91 | 52.30 | 72.09 |
| | RaZeR | 71.51 | 80.36 | 78.13 | 79.76 | 52.90 | 72.53 |
| | SOAR | 72.30 | 79.71 | 77.86 | 78.87 | 54.10 | 72.57 |
| LLaMA3.2 1B-Instruct | FP16 | 61.64 | 74.92 | 61.59 | 63.72 | 37.54 | 59.88 |
| | NVFP4 | 59.19 | 71.22 | 57.97 | 59.64 | 35.07 | 56.62 |
| | 4over6 | 60.30 | 71.38 | 57.78 | 60.02 | 36.43 | 57.18 |
| | RaZeR | 59.51 | 72.09 | 59.00 | 60.94 | 36.01 | 57.51 |
| | SOAR | 59.91 | 71.22 | 58.34 | 61.24 | 38.23 | 57.79 |
| LLaMA3.2 3B-Instruct | FP16 | 66.83 | 76.66 | 71.55 | 71.09 | 46.25 | 66.83 |
| | NVFP4 | 65.11 | 75.63 | 70.38 | 69.36 | 44.62 | 65.02 |
| | 4over6 | 65.43 | 75.63 | 70.03 | 69.28 | 43.34 | 64.74 |
| | RaZeR | 67.01 | 76.17 | 70.79 | 67.85 | 44.11 | 65.19 |
| | SOAR | 67.88 | 76.17 | 70.70 | 70.03 | 45.22 | 66.00 |
| Qwen3 8B | FP16 | 67.64 | 77.58 | 74.86 | 80.89 | 56.66 | 71.53 |
| | NVFP4 | 66.54 | 75.63 | 73.27 | 73.27 | 55.03 | 68.75 |
| | 4over6 | 64.09 | 75.68 | 73.24 | 79.25 | 53.50 | 69.15 |
| | RaZeR | 67.72 | 76.22 | 73.58 | 78.41 | 54.69 | 70.12 |
| | SOAR | 68.35 | 77.26 | 73.19 | 79.42 | 55.20 | 70.68 |
| Qwen3 4B | FP16 | 65.9 | 75.08 | 68.46 | 78.45 | 54.01 | 68.38 |
| | NVFP4 | 61.01 | 73.07 | 65.94 | 74.49 | 50.94 | 65.09 |
| | 4over6 | 60.3 | 71.65 | 66.11 | 73.06 | 48.04 | 63.83 |
| | RaZeR | 63.77 | 73.61 | 66.54 | 74.79 | 50.26 | 65.79 |
| | SOAR | 63.14 | 74.32 | 66.68 | 74.24 | 50.94 | 65.86 |

作者据此认为，SOAR 在不同架构上都能较好保住 LLM 的基础推理与常识能力。

推理任务（表 2）。SOAR 在几乎所有规模上都有提升。Qwen3-8B 上相对标准 NVFP4，MMLU +0.77、GSM8K +3.26；LLaMA-3.2-3B-Instruct 上 GSM8K 比 RaZeR 高 0.69，也明显缩小与 FP16 的差距。作者的结论是 SOAR 能缓解 NVFP4 量化带来的知识退化，且不需要针对任务的适配。

表 2：推理任务结果（原文以粗体标最优）。

| Model | Method | MMLU | GSM8K | Avg. |
|---|---|---|---|---|
| LLaMA-3.2 1B-Instruct | FP16 | 48.25 | 45.26 | 46.76 |
| | NVFP4 | 43.28 | 31.77 | 37.53 |
| | 4over6 | 43.98 | 30.93 | 37.46 |
| | RaZeR | 43.74 | 32.22 | 37.98 |
| | SOAR | 44.05 | 32.83 | 38.44 |
| LLaMA-3.2 3B-Instruct | FP16 | 62.30 | 77.10 | 69.70 |
| | NVFP4 | 59.07 | 71.19 | 65.13 |
| | 4over6 | 58.43 | 71.80 | 65.12 |
| | RaZeR | 59.29 | 72.93 | 66.11 |
| | SOAR | 59.23 | 73.62 | 66.43 |
| Qwen3 8B | FP16 | 72.93 | 86.05 | 79.49 |
| | NVFP4 | 70.70 | 79.30 | 75.00 |
| | 4over6 | 70.61 | 81.96 | 76.29 |
| | RaZeR | 71.31 | 82.41 | 76.86 |
| | SOAR | 71.47 | 82.56 | 77.02 |

与校准类方法结合（表 3）。SOAR 虽无需校准数据，但能和依赖校准的方法很好地配合。把它和 GPTQ 结合后，各架构上 GPTQ 量化模型的性能都有提升：LLaMA-3.1-8B-Instruct 的平均零样本精度从 72.95% 升至 73.18%，WikiText2 与 C4 困惑度几乎不变；LLaMA-3.2 系列有类似的叠加收益，3B 模型平均精度提升到 65.82%。作者认为这说明 SOAR 与 GPTQ 这类数据依赖的方法互补，可进一步推高 NVFP4 的上限。

表 3：与 GPTQ 结合（困惑度越低越好，零样本准确率越高越好）。

| Model | Method | Wiki2 | C4 | Wino. | PIQA | Hella. | Arc-E | Arc-C | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| LLaMA3.1 8B-Instruct | GPTQ | 6.57 | 9.40 | 71.59 | 79.82 | 78.65 | 80.43 | 54.27 | 72.95 |
| | Ours+GPTQ | 6.57 | 9.39 | 73.40 | 79.92 | 78.43 | 80.30 | 53.84 | 73.18 |
| LLaMA3.2 1B-Instruct | GPTQ | 14.17 | 19.56 | 60.93 | 73.50 | 60.10 | 62.37 | 37.46 | 58.87 |
| | Ours+GPTQ | 14.21 | 19.60 | 61.88 | 73.83 | 59.81 | 62.29 | 36.95 | 58.95 |
| LLaMA3.2 3B-Instruct | GPTQ | 11.57 | 14.97 | 66.54 | 76.50 | 70.63 | 67.72 | 45.73 | 65.42 |
| | Ours+GPTQ | 11.61 | 14.98 | 66.77 | 76.39 | 70.85 | 69.95 | 45.14 | 65.82 |

### 4.3 消融实验

CJSO 与 DSS 的作用（表 4，LLaMA3.2-3B-Instruct，NVFP4）。单加 CJSO 就比 NVFP4 基线有稳定提升，尤其是下游准确率（+0.62）；DSS 通过解耦方式精炼块级尺度，进一步改善重建质量和推理表现；两者合用的 SOAR 在所有指标上整体最好，说明闭式优化和局部尺度精炼是互补的。

表 4：CJSO 与 DSS 的分项消融（LLaMA-3.2-3B-Instruct，原文以粗体标最优）。

| Model | Method | Wiki2 | C4 | Wino. | PIQA | Hella. | Arc-E | Arc-C | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| LLaMA-3.2-3B-Instruct | NVFP4 | 11.98 | 15.53 | 65.11 | 75.63 | 70.38 | 69.36 | 44.62 | 65.02 |
| | +CJSO | 12.04 | 15.53 | 67.56 | 75.52 | 70.24 | 69.53 | 45.31 | 65.64 |
| | +DSS | 11.96 | 15.45 | 66.85 | 76.33 | 70.33 | 68.86 | 45.14 | 65.50 |
| | SOAR | 11.88 | 15.44 | 67.88 | 76.17 | 70.70 | 70.03 | 45.22 | 66.00 |

DSS 用在 MXFP4 上（表 5）。为检验 DSS 的通用性，作者把它用到另一种微缩放格式 MXFP4 上，对比标准 MXFP4 基线。解耦量化/反量化尺度在多个模型家族上都带来更好的零样本表现：文中写 LLaMA-3.1-8B-Instruct 平均准确率 +1.02（53.75 到 54.77）（注：表 5 中对应的行标注为 LLaMA-3.1 1B-Instruct，数字与 LLaMA-3.2-1B 的 FP16 一致，疑似原文标注不一致）；LLaMA3.2-3B-Instruct 与 Qwen3-4B 分别 +0.86 和 +0.47。结论是尺度量化是当前微缩放格式的重要限制，而 DSS 是一个有效、通用、且符合硬件原生约束的缓解办法。

表 5：DSS 在 MXFP4 上的效果（4-bit 格式中最优者原文以粗体标出）。

| Model | Method | WinoGrande | PIQA | HellaSwag | Arc-E | Arc-C | Avg. |
|---|---|---|---|---|---|---|---|
| LLaMA-3.2 3B-Instruct | FP16 | 68.59 | 76.66 | 71.55 | 71.09 | 46.25 | 66.83 |
| | MXFP4 | 63.22 | 73.67 | 68.15 | 64.94 | 42.32 | 62.46 |
| | DSS | 65.82 | 74.16 | 67.60 | 66.71 | 42.32 | 63.32 |
| Qwen3 4B | FP16 | 65.90 | 75.08 | 68.46 | 78.45 | 54.01 | 69.00 |
| | MXFP4 | 60.46 | 71.33 | 63.87 | 66.33 | 47.01 | 61.80 |
| | DSS | 62.35 | 70.84 | 63.57 | 68.35 | 46.25 | 62.27 |
| LLaMA-3.1 1B-Instruct | FP16 | 61.64 | 74.92 | 61.59 | 63.72 | 37.54 | 59.88 |
| | MXFP4 | 57.70 | 69.21 | 53.48 | 56.10 | 32.25 | 53.75 |
| | DSS | 58.48 | 69.75 | 55.01 | 56.65 | 33.96 | 54.77 |

### 4.4 显存分析

![图 5：Qwen 系列的模型大小](images/fig5.png)

如图 5，SOAR 的显存占用与标准 NVFP4 完全相同，远小于全精度模型（Qwen-32B：65.52 GB 到 20.67 GB，3.17x；Qwen-14B：29.51 GB 到 10.55 GB，2.80x；Qwen-8B：16.38 GB 到 6.40 GB，2.56x）。原因是方法没有引入 NVFP4 格式之外的任何参数：量化尺度 $`\Delta^{q}`$ 只在优化阶段使用，推理时无需保存；反量化尺度依旧是标准 NVFP4 的 FP8 表示。所以量化质量提升了，却不增加显存，适合资源受限的硬件部署。

## 5 讨论与未来工作

SOAR 目前是免校准框架，可以和 GPTQ 等方法结合。一个值得探索的方向是引入激活感知的目标：用少量校准数据 $`X`$ ，把 CJSO 和 DSS 的优化目标改写为逐层输出失真最小化：

```math
\min_{\alpha,\Delta}\sum\|(W-\hat{W})X\|_{2}^{2}. \qquad(17)
```

把校准数据带进解析更新后，缩放因子可以适应通道级的激活显著性，有望进一步提升重建质量，使数据感知的尺度优化更有效。（式 (17) 在原文中无编号，此处为便于引用所加。）

## 6 结论

论文重新审视了 LLM 的 NVFP4 量化，指出现有方法在尺度选择上的局限，并提出统一的优化框架 SOAR，包括 CJSO 与 DSS：CJSO 为全局和块级尺度提供高效解析更新，DSS 在 FP8 约束下显式解耦量化与反量化尺度，进一步提升重建。多个 LLM 家族与零样本推理基准上的大量实验表明，SOAR 稳定优于现有 NVFP4 基线，与 GPTQ 等校准类 PTQ 方法兼容，且不增加显存或推理开销。MXFP4 上的实验还说明，由于方法基于通用的尺度优化原则，SOAR 有可能推广到 NVFP4 之外的其他微缩放格式。

## 参考文献

原文参考文献列表（Arai & Ichikawa 2025 至 Zhao et al. 2024 等）此处不复述，请见 [arXiv 原文](https://arxiv.org/abs/2605.12245)。

## 附录 A 更多实验结果

仅权重量化（W4A16）。表 6 汇总了 SOAR 在仅权重量化设置下的结果：各模型家族上 SOAR 优于现有微缩放基线。例如 LLaMA-3.2-3B-Instruct 上平均准确率 66.68，超过 RaZeR（66.54）和 4over6（66.17）；Qwen3-4B 上平均 67.08，在 ARC-E（76.73）和 HellaSwag（67.88）上增益明显。作者的结论是 CJSO 与 DSS 为权重表示提供了高保真基础，在 NVFP4 格式下能保住推理能力与下游知识。（从表中看，LLaMA-3.1-8B-Instruct 上 SOAR 的 73.42 并未超过 4over6 的 73.97 和 RaZeR 的 73.96，LLaMA-3.2-1B 上也低于 RaZeR，所以"全面优于"并不准确。）

表 6：W4A16 NVFP4 零样本准确率（4-bit 方法中最优者原文以粗体标出）。

| Model | Method | Winogrande | PIQA | HellaSwag | ARC-E | ARC-C | Avg. |
|---|---|---|---|---|---|---|---|
| LLaMA-3.1 8B-Instruct | FP16 | 74.43 | 81.01 | 79.30 | 82.87 | 54.78 | 74.48 |
| | NVFP4 | 73.24 | 80.63 | 78.84 | 80.39 | 53.50 | 73.32 |
| | 4over6 | 73.24 | 81.07 | 78.94 | 81.57 | 55.03 | 73.97 |
| | RaZeR | 73.24 | 81.06 | 78.85 | 81.69 | 54.96 | 73.96 |
| | SOAR | 73.80 | 80.20 | 79.00 | 80.18 | 53.92 | 73.42 |
| LLaMA-3.2 1B-Instruct | FP16 | 61.64 | 74.92 | 61.59 | 63.72 | 37.54 | 59.88 |
| | NVFP4 | 62.67 | 73.56 | 59.22 | 61.41 | 37.12 | 58.80 |
| | 4over6 | 61.48 | 73.18 | 59.52 | 61.36 | 36.60 | 58.43 |
| | RaZeR | 62.19 | 73.83 | 60.02 | 61.70 | 37.54 | 59.06 |
| | SOAR | 61.64 | 73.78 | 59.41 | 62.29 | 37.63 | 58.95 |
| LLaMA-3.2 3B-Instruct | FP16 | 68.59 | 76.66 | 71.55 | 71.09 | 46.25 | 66.83 |
| | NVFP4 | 67.64 | 76.50 | 71.24 | 70.62 | 45.13 | 66.23 |
| | 4over6 | 68.19 | 76.50 | 70.84 | 70.54 | 44.80 | 66.17 |
| | RaZeR | 68.51 | 76.50 | 71.25 | 70.45 | 45.99 | 66.54 |
| | SOAR | 68.75 | 76.22 | 71.30 | 71.42 | 45.73 | 66.68 |
| Qwen3 8B | FP16 | 67.64 | 77.58 | 74.86 | 80.89 | 56.66 | 71.53 |
| | NVFP4 | 68.43 | 76.71 | 74.06 | 80.22 | 56.66 | 71.22 |
| | 4over6 | 68.19 | 76.17 | 73.97 | 79.63 | 55.80 | 70.75 |
| | RaZeR | 68.03 | 77.20 | 74.24 | 79.97 | 56.48 | 71.18 |
| | SOAR | 69.69 | 77.80 | 73.96 | 81.44 | 56.99 | 71.98 |
| Qwen3 4B | FP16 | 65.90 | 75.08 | 68.46 | 78.45 | 54.01 | 68.38 |
| | NVFP4 | 62.98 | 74.70 | 67.26 | 76.47 | 50.68 | 66.42 |
| | 4over6 | 64.40 | 74.76 | 67.26 | 76.26 | 51.62 | 66.86 |
| | RaZeR | 63.77 | 75.19 | 67.54 | 75.93 | 51.45 | 66.78 |
| | SOAR | 63.61 | 75.03 | 67.88 | 76.73 | 52.13 | 67.08 |

迭代次数的影响（表 7，Qwen3-8B，NVFP4）。迭代越多，尺度精炼越精确，性能稳步提升：从 1 到 15 轮，最好结果出现在 15 轮（含提前停止），平均零样本精度 70.68。即使只迭代 1 轮，也已显著超过 NVFP4 基线，说明解析初始化本身很有效；但迭代太少（如 1）时尺度精炼不够，与完整迭代仍有差距。因此最大迭代次数取 15，由提前停止机制兼顾效率与重建精度。

表 7：SOAR 迭代次数消融（Qwen3-8B； $`\dagger`$ 表示按相对 MSE 改善提前停止；原文以粗体标最优）。

| Model | Iteration | WinoGrande | PIQA | HellaSwag | Arc-E | Arc-C | Avg. |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | NVFP4 (baseline) | 66.54 | 75.63 | 73.27 | 73.27 | 55.03 | 68.75 |
| | SOAR (Iter=1) | 68.27 | 76.39 | 72.98 | 79.34 | 54.95 | 70.39 |
| | SOAR (Iter=5) | 68.19 | 76.66 | 72.74 | 79.76 | 55.38 | 70.55 |
| | SOAR (Iter=15$`\dagger`$) | 68.35 | 77.26 | 73.19 | 79.42 | 55.20 | 70.68 |

量化耗时（表 8）。所有被评测的模型都能在 40 分钟内完成量化。

表 8：SOAR 在不同规模模型上的执行时间。

| Model | LLaMA-3.2-1B | LLaMA-3.2-3B | LLaMA-3.1-8B | Qwen-3-4B | Qwen-3-8B |
|---|---|---|---|---|---|
| Time (min) | 6.66 | 16.65 | 36.29 | 21.64 | 36.51 |

## 附录 B 额外实验细节

### B.1 评测指标与困惑度设置

为评估量化模型的语言建模能力，在 WikiText-2 和 C4 上报告困惑度（PPL）。遵循 LLM 量化文献的标准协议，所有困惑度测量都使用 2048 token 的序列长度，以覆盖长程依赖，并与已有工作保持可比。

### B.2 激活量化

为保证各实验的计算效率，激活量化统一采用标准 NVFP4 格式。唯一例外是 RaZeR 基线，它沿用其原论文专门提出的激活量化方法，以便公平且忠实地复现其报告的性能。

### B.3 超参数配置

DSS 阶段的搜索空间设置如下，目的是在重建精度与计算效率之间取得平衡：

- 反量化尺度（ $`\Delta^{d}`$ ）：每个块的候选集合限制为 CJSO 解析解附近、FP8（E4M3）格式中最近的两个可表示值，既保证硬件兼容，又尽量减小取整带来的精度损失。
- 量化尺度（ $`\Delta^{q}`$ ）：用细粒度网格搜索精炼。从初始值出发，探索乘性范围 $`[0.5,1.5]`$ ，步长 $`0.01`$ 。这种高精度搜索使 FP4 赋值更灵活，能更好贴合底层权重分布。

## 附录 C 详细伪代码

算法 1：SOAR，面向 NVFP4 量化的迭代尺度优化。

输入：全精度权重 $`\mathbf{W}\in\mathbb{R}^{m\times n}`$ ，块大小 $`G`$ ，迭代次数 $`T`$ 。输出：量化后权重 $`\hat{\mathbf{W}}`$ 。

1. 初始化：初始化全局尺度 $`\alpha^{(0)}`$ 、块级尺度 $`\Delta_{i}^{d,(0)}`$ ，并令 $`\Delta_{i}^{q,(0)}\leftarrow\Delta_{i}^{d,(0)}`$ 。
2. for $`t=0`$ to $`T-1`$ do
3. 　CJSO：闭式尺度更新
4. 　计算 FP4 赋值：

```math
Q_{i}^{(t)}=\mathcal{Q}_{\text{FP4}}\!\left(\frac{W_{i}}{\alpha^{(t)}\Delta_{i}^{q,(t)}}\right)
```

5. 　更新全局尺度：

```math
\alpha^{(t+1)}=\frac{\sum_{i}\sum_{j\in\text{block}_{i}}W_{ij}Q_{ij}^{(t)}\Delta_{i}^{d,(t)}}{\sum_{i}\sum_{j\in\text{block}_{i}}(Q_{ij}^{(t)})^{2}(\Delta_{i}^{d,(t)})^{2}}
```

6. 　更新块级尺度（闭式）：

```math
\Delta_{i}^{d,(t+1)}=\frac{\sum_{j\in\text{block}_{i}}W_{ij}Q_{ij}^{(t)}\alpha^{(t+1)}}{\sum_{j\in\text{block}_{i}}(Q_{ij}^{(t)})^{2}(\alpha^{(t+1)})^{2}}
```

7. 　DSS：解耦局部精炼
8. 　找反量化候选（E4M3 中最近的两个可表示值）：

```math
\mathcal{D}_{i}^{d}=\text{Neighbors}_{\text{E4M3}}(\Delta_{i}^{d,(t+1)},\text{count}=2)
```

9. 　构造量化尺度搜索空间（细粒度搜索）：

```math
\mathcal{D}_{i}^{q}=\lbrace\Delta_{i}^{d,(t+1)}\cdot\beta\mid\beta\in\lbrace0.50,0.51,\dots,1.50\rbrace\rbrace
```

10. 　在候选上评估重建误差：

```math
\mathcal{L}_{i}(\Delta_{i}^{q},\Delta_{i}^{d})=\left\|W_{i}-\mathcal{Q}_{\text{FP4}}\!\left(\frac{W_{i}}{\alpha^{(t+1)}\Delta_{i}^{q}}\right)\cdot(\alpha^{(t+1)}\Delta_{i}^{d})\right\|_{2}^{2}
```

11. 　选最优尺度：

```math
(\Delta_{i}^{q,(t+1)},\Delta_{i}^{d,(t+1)})=\arg\min_{\Delta_{i}^{q}\in\mathcal{D}_{i}^{q},\ \Delta_{i}^{d}\in\mathcal{D}_{i}^{d}}\mathcal{L}_{i}
```

12. end for
13. 重建：

```math
\hat{\mathbf{W}}=\mathcal{Q}_{\text{FP4}}\!\left(\frac{\mathbf{W}}{\alpha\Delta^{q}}\right)\cdot(\alpha\Delta^{d})
```

14. 返回 $`\hat{\mathbf{W}}`$ 。

## 附录 D CJSO 的数学基础

本节给出 3.2 节 CJSO 更新式的逐步解析推导。

### D.1 CJSO 更新式的解析推导

CJSO 的目标是最小化高精度权重 $`W`$ 与反量化权重 $`\hat{W}`$ 之间的重建误差。对划分为 $`N`$ 个块的整张张量，目标函数为：

```math
\min_{\alpha,\lbrace \Delta_{i}\rbrace }\mathcal{L}=\sum_{i=1}^{N}\sum_{j\in\text{block}_{i}}\left(W_{ij}-Q_{ij}\cdot(\alpha\Delta_{i})\right)^{2}, \qquad(9)
```

其中 $`W_{ij}`$ 是第 $`i`$ 个块的第 $`j`$ 个元素， $`\alpha`$ 是张量级 FP32 全局尺度， $`\Delta_{i}`$ 是块 $`i`$ 的块级尺度， $`Q_{ij}`$ 是离散的 FP4 量化赋值。在坐标式优化框架里，尺度更新这一步把 $`Q_{ij}`$ 视为固定。

1. 全局尺度 $`\alpha^{*}`$ 的推导。固定块级尺度 $`\lbrace \Delta_{i}\rbrace `$ ，对 $`\alpha`$ 求偏导：

```math
\frac{\partial\mathcal{L}}{\partial\alpha}=\sum_{i=1}^{N}\sum_{j\in\text{block}_{i}}2\left(W_{ij}-Q_{ij}\cdot\alpha\Delta_{i}\right)\cdot\left(-Q_{ij}\cdot\Delta_{i}\right). \qquad(10)
```

令导数为零（一阶最优性条件）：

```math
\sum_{i=1}^{N}\sum_{j\in\text{block}_{i}}\left(W_{ij}\cdot Q_{ij}\cdot\Delta_{i}-\alpha\cdot Q_{ij}^{2}\cdot\Delta_{i}^{2}\right)=0. \qquad(11)
```

整理出 $`\alpha^{*}`$ ：

```math
\alpha^{*}=\frac{\sum_{i=1}^{N}\sum_{j\in\text{block}_{i}}W_{ij}\cdot Q_{ij}\cdot\Delta_{i}}{\sum_{i=1}^{N}\sum_{j\in\text{block}_{i}}Q_{ij}^{2}\cdot\Delta_{i}^{2}}. \qquad(12)
```

2. 块级尺度 $`\Delta_{i}^{*}`$ 的推导。固定全局尺度 $`\alpha`$ ，独立优化每个 $`\Delta_{i}`$ ，对其求偏导：

```math
\frac{\partial\mathcal{L}}{\partial\Delta_{i}}=\sum_{j\in\text{block}_{i}}2\left(W_{ij}-Q_{ij}\cdot\alpha\Delta_{i}\right)\cdot\left(-Q_{ij}\cdot\alpha\right). \qquad(13)
```

对特定块 $`i`$ 令其为零：

```math
\sum_{j\in\text{block}_{i}}\left(W_{ij}\cdot Q_{ij}\cdot\alpha-\Delta_{i}\cdot Q_{ij}^{2}\cdot\alpha^{2}\right)=0. \qquad(14)
```

解得每个块的解析更新：

```math
\Delta_{i}^{*}=\frac{\sum_{j\in\text{block}_{i}}W_{ij}\cdot Q_{ij}\cdot\alpha}{\sum_{j\in\text{block}_{i}}Q_{ij}^{2}\cdot\alpha^{2}}. \qquad(15)
```

在 NVFP4 格式中， $`\Delta_{i}^{*}`$ 随后还要投影到 FP8（E4M3）数值空间以满足硬件约束：

```math
\Delta_{i}^{\text{final}}=\text{clip}\left(\text{round}_{\text{E4M3}}(\Delta_{i}^{*}),\text{min}_{\text{E4M3}},\text{max}_{\text{E4M3}}\right). \qquad(16)
```

## 附录 E 对话示例

作者在 NVFP4 格式下，用零样本对话提示评测多个 LLM。附录给出的对话示例显示：标准 NVFP4 基线会出现明显的语义退化，常输出事实错误或逻辑矛盾的回答；SOAR 则稳定给出准确、切题、连贯的回答，说明它在硬件原生约束下仍能缓解知识退化并保持结构完整。下面是原文给出的 6 组示例（提示与回答均保留英文原文）。

| Prompt | NVFP4 | SOAR |
|---|---|---|
| Who was the first emperor of China, and which dynasty did he found? | Qin was the first emperor of China, and he founded the Qin dynasty, which was the first imperial dynasty of China. The Qin dynasty lasted from 221 to 206 BC. | The first emperor of China is widely believed to be Qin Shi Huang, who ruled from 221 to 206 BC. He was a unifying figure who unified the various tribes and city-states of China under his rule, and he established the Qin dynasty. |
| Who directed Titanic, and who played the main male character? | Leonardo DiCaprio and Kate winslet. (Note: Missed the director information) | James Cameron directed the film, which was released in 1997. Leonardo DiCaprio played the role of Jack Dawson, the main male character. |
| Who is known as the "King of Pop", and name one of his most famous albums? | I am familiar with the fact that Michael Jackson was a renowned musician and artist. He is known for his incredible talents in music, dance, and television. What I do not know is his personal life. | Michael Jackson was a legendary figure in the music industry, known for his incredible vocal range, electrifying live performances, and iconic music videos. One of his most famous albums is "Thriller". |
| If water boils at 100°C at sea level, what happens to the boiling point at higher altitudes, and why? | The boiling point of water is inversely proportional to the atmospheric pressure. Therefore, if the atmospheric pressure decreases, the boiling point of water increases. | At higher altitudes, the atmospheric pressure is lower, so the boiling point is lower. This is because the boiling point of a liquid is directly proportional to the atmospheric pressure. |
| Which civilization built Machu Picchu, and in which modern country is it located? | Machu Picchu is located in Peru. Machu Picchu is a UNESCO World Heritage Site, and it is one of the Seven Wonders of the World. (Note: Failed to identify the Inca civilization) | Machu Picchu is located in Peru. Machu Picchu was built by the Inca Empire, which was a civilization that existed from the 13th to the 16th century. |
| What gas do humans inhale for respiration, and what organ is primarily responsible for gas exchange? | Carbon dioxide | Humans inhale oxygen (O2) and exhale carbon dioxide (CO2). The primary organ responsible for gas exchange is the lungs. |
