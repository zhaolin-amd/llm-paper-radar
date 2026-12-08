# Displacement Is Not Direction: Evaluating Fidelity Metrics for Quantized LLM Deployment（中文复述）

> 中文翻译（复述）：本文是对 [arXiv:2606.19558](https://arxiv.org/abs/2606.19558)（Nikolić, Zadeh, Torres Sanchez, Moshovos，ByteShape / University of Toronto，2026-06-17）逐节的中文复述，**不是逐字翻译**；表格数字与公式照原文保留，叙述用自己的话重写。

## 摘要

业界常拿"量化模型相对高精度参考模型的逐 token KL 散度（KLD）"当作下游基准得分的廉价代理。作者在两组量化模型上检验这一做法：Qwen3.6-35B-A3B 的 28 个量化版本，以及 Devstral-Small-2-24B 的 41 个量化版本，下游评测覆盖一整套基准。

主要发现：

- 在整个队列上，KLD 与基准得分强相关（Qwen $`\rho=-0.72`$ ，Devstral $`\rho=-0.86`$ ，均 $`p\lt 0.001`$ ）。
- 但在"近基线"的 **silent zone（沉默区）** 里，这个相关性塌缩到不显著（Qwen $`\rho=+0.00`$ ；Devstral $`\rho=-0.24`$ ， $`p=0.36`$ ）。
- 这种塌缩在 14 种测量变体下都存在：不同的 KLD 聚合方式、困惑度（PPL）写法、top-1 一致率、校准语料、上下文长度。
- 在单 prompt 粒度上，KLD 对代码任务只有微弱的失败预测力：LiveCodeBench 上 5 个模型的"失败/通过"几何平均比在 $`[1.08,1.22]`$ 之间；作为跨模型路由信号，在两模型分歧 prompt 上准确率仅 42.3–49.4%。
- 结构性解释：KLD 主要度量与参考模型"分歧的数量（volume）"，silent zone 内与其综合 $`\rho=+0.94`$ （Qwen， $`p\lt 0.001`$ ）、 $`+0.55`$ （Devstral， $`p=0.03`$ ）；而它与分歧"方向"（是变好还是变坏）的关系很弱，且随任务而变。

## 1 引言

LLM 能力越强，越想到处部署，从边缘设备到数据中心；能力靠的是参数规模，从几十亿到万亿级，也就吃掉越来越多的显存、带宽、算力与能耗。量化压缩是应对之道，数据中心靠它榨吞吐，边缘设备往往只能靠它才跑得起来。但"选哪个量化版本"并不简单：仅 Qwen3.6-35B-A3B 一个模型，社区就发布了数百个 GGUF 量化，出自不同发布者、不同校准配方，输出质量差异很大。对每个候选都跑一遍完整基准太贵，于是大家改用便宜的保真度指标，主要是相对 BF16 参考的 KLD 或 PPL。

本文考察这些指标和下游质量之间的关系。表面上它们有效：整队列上 KLD、PPL 与综合得分强相关，Spearman $`\rho(\text{KLD},\text{composite quality})`$ 在 Qwen 上为 $`-0.72`$ ，在 Devstral-2-Small-24B 上为 $`-0.86`$ （ $`p\lt 0.001`$ ），各种指标变体数值也类似。

然而这个信号在质量范围内并不均匀，主要由明显劣化的量化版本撑起：它们 KLD/PPL 跨度大、质量已大幅下滑。若只看用户真正会在其中挑选的近基线候选，相关性就塌了：Qwen $`\rho=+0.00`$ ，Devstral $`\rho=-0.24`$ （ $`p=0.36`$ ）。作者把这一区域称为 **silent zone**：KLD/PPL 仍在度量"离参考多远"，却不再能给下游质量排序。相对地，在 **lossy zone（有损区）**，KLD/PPL 仍可作为粗糙的劣化探测器，因为质量已明显受损。

silent zone 内保真度指标在三个层面失效：(1) 不能可靠地给模型排名；(2) 不能区分单个回答的对错；(3) 两个模型意见不一致时不能把 prompt 路由给更好的那个。作者用"分歧量—方向"分解来解释：KLD 追踪的是量化模型与参考在正误上"有多常不同"，而任务质量还取决于这些不同是进步还是退步。

贡献共四点：

1. **silent zone 与 lossy zone 的刻画**：指出 KLD/PPL 在近基线区丧失排序力、在劣化区仍是粗预测器（表 2）。
2. **把得分分解为 volume 与 direction**：在 Dutta 等（2024）的 flips 基础上，把 flip 拆成 leapfrog（量化模型对、参考错）和 drop（反之），并推出闭式分解 $`\text{score}=\text{ref}_{\text{score}}+\text{vol}\cdot(2f-1)/N`$ 。KLD 普遍追踪 volume，是否追踪 direction 取决于任务（表 5）。
3. **单 prompt KLD 没有可用的选模信号**：LiveCodeBench 上，KLD 只能微弱区分模型自己的通过与失败（5 个模型的失败/通过几何平均比 $`[1.08,1.22]`$ ），在量化模型之间路由的错误率为 $`50.6-57.7\%`$ 。
4. **塌缩与度量无关**：silent zone 里不显著的相关（ $`|\rho|\leq 0.25`$ ，全部 $`p>0.10`$ ）在 14 种变体（PPL 比、 $`\Delta`$ log-PPL、top-1 一致率、更长上下文、任务内校准等）下都成立（表 3）。

## 2 相关工作

量化被广泛用于降低部署的显存、带宽与算力开销。GPTQ、AWQ、SmoothQuant 等训练后量化方法在低比特下保质量；混合精度则把精度分配到比整网更细的粒度（张量、层、通道、特征）。近期还有研究比较不同模型族、位宽、硬件与下游任务上的精度—性能权衡，结论是量化模型质量不能只看大小，实际价值取决于质量、吞吐、硬件和负载的交互。本文只问一个更窄的问题：在同一模型的多个量化变体之间，廉价的 KLD/PPL 能否用来给下游质量排序？

### 2.1 超越 PPL 与 KLD

PPL 等保真度指标对压缩模型的局限早有人指出。Jaiswal 等（2024）发现剪枝/量化模型可以保住困惑度却丢掉下游能力，并提出更广的压缩模型评测集；Deiseroth 等（2024）同样认为困惑度与聚合精度无法完整反映生成退化，提出"divergent token"指标作为对剪枝和量化更敏感的诊断。尽管保真度指标不完美，它们便宜，所以在开源模型比较中依然有吸引力。本文在此基础上聚焦选模：保真度指标能否在近基线量化模型之间分出高下、区分回答对错、或在两个量化模型之间路由 prompt。

### 2.2 Flips

最接近的前作是 Dutta 等（2024）。他们定义 flips：多选题答案在基线与量化模型之间正误发生变化的百分比，并研究 KLD、flips 与 MMLU 精度的关系，表明单看精度会掩盖量化后的大量行为变化。

本文从五个方面扩展：

1. 从 MMLU/多选扩展到编码、工具调用、指令遵循、数学推理等更多任务；
2. 把 flips 拆成 leapfrog（量化对、参考错）与 drop（参考对、量化错），并把得分分解为 $`\text{ref}_{\text{score}}+\text{vol}\cdot(2f-1)/N`$ ；
3. 证明 KLD 稳定地预测分歧的 volume，但对分歧的方向只在特定任务与质量区间内有预测力；
4. 刻画近基线低 KLD 量化版本构成的 silent zone（其队列没有单独分离出该区域），表观的 KLD—质量相关性在这里消失；
5. 在单 prompt 粒度上评估 KLD 及其作为路由信号的能力，表明在代码基准上它既不能选模型、也不能判断回答是否正确。

此外 Dutta 等还提出 top-margin 分析（模型第一与第二选择之间的概率差），是一种单 prompt 不稳定性指标。本文关心的是：相对参考的保真度能否预测量化模型之间的下游质量。

## 3 方法

作者用两个刻意不同架构的量化队列（表 1）：Qwen3.6-35B-A3B（MoE）的 28 个 GGUF 量化，以及稠密、偏代码的 Devstral-Small-2-24B-Instruct-2512（Mistral AI, 2025）的 41 个量化。所有保真度指标和 leapfrog/drop 计数都相对各自的 BF16 参考计算。

**表 1：两个队列的实验设置。**

| 项目 | Qwen 队列 | Devstral 队列 |
|---|---|---|
| 参考模型 | Qwen3.6-35B-A3B | Devstral-Small-2-24B |
| 架构 | MoE (35B/3B active) | dense (24B) |
| 专长 | general / coding-capable | code-specialized |
| 队列规模 | 28 quants | 41 quants |
| 量化来源数 | 5 | 3 |
| bpw 范围 | 2.17–6.14 | 1.88–9.84 |
| Silent-zone $`\tau`$ | KLD $`\leq 0.064`$ | KLD $`\leq 0.027`$ |
| Silent / lossy 划分 | 17 / 11 | 16 / 25 |

两个队列来自多个公开量化来源，压缩程度从接近参考的高 bpw 到激进的低 bpw 都有。bpw（每权重比特数）只当作体积代理而非质量指标：它决定内存占用，实际质量由基准得分与吞吐决定。

### 3.1 下游质量评测

覆盖的基准：编码（HumanEval、LiveCodeBench v6）、指令遵循（IFEval）、工具调用（BFCL v3）、数学推理（GSM8K）、数学与视觉推理（GSM8K-v）、多任务知识（MMLU）；Devstral 队列另加 MATH-500。全部在非思考模式下运行，唯独 GSM8K-v 在支持思考的 Qwen3.6 队列上两种模式都跑。

报告每个基准的得分和一个综合分（归一化得分的无权重平均，越高越好，并与 BF16 参考比较）；单 prompt 的通过/失败结果用于 leapfrog/drop 与路由分析。Qwen 的 MMLU 单独报告，并从 Qwen 综合分中剔除，原因是 prompt 格式伪影而非知识缺陷（附录 A）。所有评测使用 EvalScope 框架，GGUF 模型用 llama.cpp 提供服务（Qwen3.6 用 build b8855，Devstral 用 b7744）。

### 3.2 保真度指标

除非另行说明，KLD 指 next-token 分布上的 $`\mathrm{KL}(p_{\mathrm{BF16}}\,\|\,p_{\mathrm{quant}})`$ 。"仅响应"测量只对响应 token 打分（不含 prompt）；有两种诊断采用带 top-$`k`$ 截断的此形式（附录 B 定义）：表 3 里的验证集变体（保留的指令混合集，附录 D）和逐 prompt 分析（基准的 prompt–回答对）。

PPL 与 KLD 用同版本 llama-perplexity 计算。默认也是主指标为 512-token 上下文的 WikiText，silent zone 的划分以它为准；另外测了 8192 上下文和上述仅响应变体，以检验对上下文长度与语料的敏感度，其余变体只作诊断。结果同时报告全队列与按队列定义的近基线子集（silent zone）。

## 4 沉默区（The Silent Zone）

第一个发现：作者测的每一个保真度指标都有 silent zone，即近基线区域内该指标不再能给下游质量排序。整队列上 KLD/PPL 往往与得分强相关，但信号主要来自已经劣化的激进压缩模型。

对每个队列，作者给出一个描述性的 silent-zone 阈值 $`\tau`$ ：一个 KLD 截断值，低于它时 KLD 与综合质量的区内 Spearman 相关在统计上不显著（ $`p>0.10`$ ），即检测不到单调的 KLD—质量信号。低于 $`\tau`$ 的模型构成 silent zone，高于的为 lossy zone。该阈值是描述性的，且依赖队列与指标。默认 WikiText KLD、512 上下文时，Qwen 的 $`\tau=0.064`$ ，Devstral 的 $`\tau=0.027`$ 。由于 $`\tau`$ 不意图作为通用决策规则，附录 C 用不依赖 KLD 阈值的质量定义重做分析：近基线量化版本是保留了至少 $`99\%`$ BF16 综合分的那些。

![图 1：两个队列上的沉默区塌缩，给出全队列与 silent zone 的 Spearman 相关系数 ρ(KLD, composite score)。左 (a) Qwen3.6-35B-A3B，右 (b) Devstral-Small-2-24B。](images/fig1.png)

### 4.1 沉默区塌缩

图 1 展示两个队列上的塌缩。全队列内 KLD 与综合质量强负相关：Qwen $`\rho=-0.72^{*}`$ ，Devstral $`\rho=-0.86^{*}`$ 。在 silent zone 里，相关降到 Qwen 的 $`+0.00`$ （17 个模型，KLD $`\leq 0.064`$ ）和 Devstral 的不显著 $`-0.24`$ （ $`p=0.36`$ ，16 个模型，KLD $`\leq 0.027`$ ）。所以全队列相关并不意味着 KLD 能对用户通常会比较的近基线模型排序；它主要反映"近基线模型"与"严重劣化模型"之间的分离。

两个队列在架构（MoE vs 稠密）、训练取向（通用 vs 代码）、规模（35B/3B 激活 vs 24B）和发布者上都不同，却出现同样的定性塌缩：人们通常测到的全队列负相关，主要是由明显劣化的低比特量化撑起的；处在或接近基线质量时，基准得分与 KLD 基本不相关。

反过来，lossy zone 一侧相关很强：Qwen $`\rho=-0.80`$ （ $`p=0.003`$ ），Devstral $`\rho=-0.94`$ （ $`p\lt 0.001`$ ），都比对应的全队列数字强。可以说，通常看到的全队列 KLD—质量相关，其实是 lossy zone（2–3 比特、质量明显下滑的模型）"漏"进了队列平均。

**表 2：按区间划分的 Spearman $`\rho(\text{KLD},\text{benchmark score})`$ ，两个队列。 $`{}^{*}\,p\lt 0.05`$ ， $`{}^{\dagger}\,p\lt 0.10`$ 。**

| Benchmark | Qwen silent | Qwen lossy | Qwen full | Devstral silent | Devstral lossy | Devstral full |
|---|---|---|---|---|---|---|
| HumanEval | +0.20 | −0.91\* | −0.19 | −0.14 | −0.81\* | −0.63\* |
| LiveCodeBench | +0.08 | −0.87\* | −0.65\* | −0.20 | −0.96\* | −0.92\* |
| IFEval | +0.18 | −0.07 | −0.26 | −0.10 | −0.87\* | −0.73\* |
| BFCL_v3 | −0.24 | −0.25 | −0.71\* | −0.12 | −0.90\* | −0.75\* |
| GSM8K | +0.11 | −0.61\* | −0.43\* | −0.05 | −0.96\* | −0.89\* |
| GSM8K-v | −0.43† | −0.57† | −0.83\* | −0.14 | −0.88\* | −0.74\* |
| GSM8K-v think | −0.51\* | −0.84\* | −0.83\* | — | — | — |
| MATH-500 | — | — | — | +0.30 | −0.95\* | −0.80\* |
| MMLU | −0.54\* | +0.50 | +0.39\* | −0.22 | −0.98\* | −0.89\* |
| Composite | +0.00 | −0.80\* | −0.72\* | −0.24 | −0.94\* | −0.86\* |

表 2 按基准拆开，说明塌缩是全面的，不由单个基准驱动。每个基准上，仅 lossy zone 就给出很强的负 $`\rho`$ （劣化模型质量确实更差、KLD 确实更高）；而在 silent zone 里，多数基准上符号要么不显著、要么反号。文中称唯一在 $`p\lt 0.05`$ 下仍有可检出 silent-zone 信号的基准是 Qwen GSM8K-v thinking。

### 4.2 塌缩与度量无关

**表 3：沉默区塌缩在 14 种测量变体上都成立，两个队列。**

| Metric variant | Qwen full | Qwen silent | Devstral full | Devstral silent |
|---|---|---|---|---|
| KLD mean wiki c512 | −0.72\* | +0.00 | −0.86\* | −0.24 |
| KLD median wiki c512 | −0.69\* | +0.03 | −0.86\* | −0.24 |
| KLD p90 wiki c512 | −0.71\* | +0.01 | −0.86\* | −0.24 |
| KLD p99 (tail) wiki c512 | −0.75\* | −0.11 | −0.86\* | −0.21 |
| mean $`\Delta\log`$-PPL wiki c512 | −0.68\* | +0.09 | −0.87\* | −0.25 |
| PPL ratio (q/base) wiki c512 | −0.68\* | +0.09 | −0.87\* | −0.25 |
| PPL diff wiki c512 | −0.68\* | +0.09 | −0.87\* | −0.25 |
| top-1 agreement % wiki c512 | +0.70\* | −0.04 | +0.86\* | +0.25 |
| KLD wiki c8k (long context) | −0.72\* | +0.00 | −0.86\* | −0.23 |
| PPL ratio wiki c8k | −0.69\* | +0.09 | −0.86\* | −0.18 |
| top-1 agreement % wiki c8k | +0.69\* | −0.03 | +0.86\* | +0.24 |
| KLD val-wiki c512 | −0.71\* | +0.03 | — | — |
| KLD val-response top-$`k`$=60 | −0.73\* | −0.03 | −0.86\* | −0.21 |
| KLD val-response top-$`k`$=20 | −0.73\* | −0.03 | −0.87\* | −0.21 |

一个自然的质疑是：塌缩可能只是作者所用 KLD 写法的产物。于是作者在涵盖 KLD 聚合、PPL 形式、top-1 一致、上下文长度、校准语料、top-$`k`$ 截断、仅响应测量的 14 种变体上重测。表 3 显示所有变体都保留全队列信号、在 silent zone 塌缩，两个队列上均 $`|\rho|\leq 0.25`$ （ $`p>0.10`$ ）。即使是在任务对齐的验证集上做仅响应 KLD 也是同样的模式，说明塌缩不是 WikiText、上下文长度或聚合方式的人为产物。

### 4.3 逐 prompt 的 KLD 分析

为了给 KLD 最好的机会，作者去掉一切"数据集不完美或不具代表性"的借口，做逐 prompt 实验：不再把 KLD 算成数据集聚合的标量，而是把基准的原始 prompt 喂给模型，在其回答上计算 KLD，再与该基准的通过/失败结果对照。如果 KLD 在 silent zone 里有任何预测力，就应当能认出某个量化模型会在哪些 prompt 上失败。

![图 2：LiveCodeBench 上的逐 prompt KLD 分布，按各模型自身的通过（绿）/ 失败（红）划分，针对 5 个 silent-zone 的 Qwen 量化版本。](images/fig2.png)

作者对 Qwen 队列中 5 个 silent-zone 量化版本在 LCB 上计算逐 prompt KLD，并把每个模型的 prompt 分为通过与失败两组，分布见图 2。确实存在一点点失败预测信号：逐 prompt KLD 的几何平均比（失败/通过）在 1.08 到 1.22 之间（平均升高 $`13\%`$ ）。但这个比值远低于路由或筛选所需的水平。

更强的检验是：在同一 prompt 上，逐 prompt KLD 能否在两个量化模型间做选择。作者把模型 B（ByteShape IQ4_XS-3.93bpw，KLD $`0.069`$ ）分别与五个"干净基线"在 LiveCodeBench 上配对，问：在两者恰好一个通过的 prompt 上，把任务路由给逐 prompt KLD 更低的那个，能否超过一半的时候选中通过者？

表 4 给出的答案是否定的。五个配对上"低 KLD 获胜"的准确率在 $`[42.3\%,49.4\%]`$ ，没有一个达到抛硬币水平。带符号相关 $`\rho(\text{KLD},\text{correctness})`$ 在四个配对中为正（方向反了），第五个基本为零（ $`\rho=-0.01`$ ）。在 BF16 失败的子集（量化版有机会 leapfrog 参考的 prompt）上，准确率进一步降到 $`40.8\%`$ 。

**表 4：LiveCodeBench 分歧 prompt（两者恰好一个通过）上的跨模型挑选器。**

| Pairing (vs. B) | disagrees | wins | $`\rho`$ ($`p`$) |
|---|---|---|---|
| AesSedai-Q5_K_M | 190 | 47.4% | +0.033 (0.53) |
| unsloth-UD-Q5_K_XL | 177 | 44.1% | +0.109 (0.040) |
| mudler-APEX-Balanced | 170 | 42.9% | +0.126 (0.020) |
| bartowski-Q4_K_L | 163 | 42.3% | +0.128 (0.020) |
| unsloth-UD-IQ4_XS | 180 | 49.4% | −0.009 (0.86) |
| BF16-fails (AesSedai-Q5_K_M vs. B) | 71 | 40.8% | +0.159 (0.059) |

结论：逐 prompt KLD 含有微弱的失败信号，却不是有用的选择信号；它既无法可靠指认模型的失败，也无法比随机更好地在模型间路由。

## 5 分歧量与方向

如果 KLD 度量的不是质量，那它究竟度量什么？作者提出一个分解来回答。

设基准有 $`N`$ 个 prompt，参考（BF16）通过 $`N_{p}`$ 个，候选量化模型通过 $`N_{q}`$ 个。定义：(1) leapfrog $`\ell`$ ：量化通过而参考失败的 prompt；(2) drop $`d`$ ：量化失败而参考通过的 prompt；(3) volume $`\text{vol}=\ell+d`$ ：分歧总数；(4) direction $`f=\ell/\text{vol}`$ ：分歧中属于进步的比例。按构造有：

```math
\text{score}_{q}\;=\;\text{score}_{\text{ref}}+\frac{\text{vol}\cdot(2f-1)}{N}\qquad(1)
```

其中 $`\text{score}_{q}`$ 、 $`\text{score}_{ref}`$ 分别是量化模型与 BF16 的基准得分。得分由量化模型翻转了多少 prompt（volume）以及朝哪个方向（ $`2f-1`$ ）决定：volume 控制幅度，direction 控制符号。该恒等式对官方得分为"每 prompt 一个二值结果"的基准严格成立（HumanEval、LCB、IFEval、GSM8K、GSM8K-v、MATH-500），对 BFCL_v3 和 MMLU 只是近似，因为它们的官方分按子类别做宏平均，权重与这里 leapfrog/drop 计数用的逐 prompt 计数不同。

### KLD 度量的是位移，不是方向

**表 5： $`\rho(\text{KLD},\cdot)`$ 对 volume 与方向 $`f`$ 的相关，按基准与区间，两个队列。**

| Benchmark | Qwen silent vol | Qwen silent $`f`$ | Qwen full vol | Qwen full $`f`$ | Devstral silent vol | Devstral silent $`f`$ | Devstral full vol | Devstral full $`f`$ |
|---|---|---|---|---|---|---|---|---|
| HumanEval | +0.51\* | +0.02 | +0.76\* | −0.31 | +0.73\* | +0.35 | +0.91\* | −0.17 |
| LiveCodeBench | +0.50\* | +0.22 | +0.82\* | −0.59\* | — | — | — | — |
| IFEval | +0.42† | +0.17 | +0.67\* | −0.18 | +0.20 | −0.15 | +0.81\* | −0.71\* |
| BFCL_v3 | +0.91\* | −0.14 | +0.96\* | +0.44\* | +0.51\* | +0.17 | +0.84\* | −0.57\* |
| GSM8K | +0.38 | +0.04 | +0.59\* | −0.48\* | +0.58\* | −0.04 | +0.92\* | −0.82\* |
| GSM8K-v | +0.62\* | −0.35 | +0.88\* | −0.81\* | +0.55\* | −0.31 | +0.90\* | −0.77\* |
| GSM8K-v think | +0.66\* | −0.52\* | +0.84\* | −0.83\* | — | — | — | — |
| MATH-500 | — | — | — | — | +0.19 | +0.38 | +0.78\* | −0.80\* |
| MMLU | +0.66\* | −0.27 | +0.72\* | +0.37† | +0.84\* | −0.67\* | +0.98\* | −0.90\* |
| Composite | +0.94\* | −0.14 | +0.97\* | −0.70\* | +0.55\* | −0.41 | +0.92\* | −0.86\* |

表 5 与图 3 在两个队列上展示同一分解。两个队列里，KLD 都稳定追踪分歧 volume：silent zone 内 $`\rho(\text{KLD},\text{volume})`$ 几乎在每个基准上为正，Qwen 的范围 $`\rho\in[+0.38,+0.91]`$ ，综合 $`\rho=+0.94`$ （ $`p\lt 0.001`$ ）。Devstral 的逐基准范围更宽（IFEval 与 MATH-500 两个小幅度例外），综合较弱，为 $`+0.55`$ （ $`p=0.03`$ ）。方向则不同：它与 KLD 的相关在 silent zone 里弱且依任务而异，但在 lossy zone 里变成强负相关，那里大位移与质量劣化耦合在一起。这解释了全队列的 KLD—质量相关：它主要由劣化模型驱动，KLD 既记录了量化模型移动了多远，也记录了这种移动通常有害。在控制 volume 之后，KLD 对综合分的残余信号在两个队列里都达不到显著：Qwen 偏相关 $`\rho=-0.35`$ （ $`p=0.17`$ ），Devstral $`\rho=-0.20`$ （ $`p=0.46`$ ）。

![图 3：silent zone 内各基准上 Spearman ρ(KLD, ·)，volume（蓝）与方向 f（橙）。](images/fig3.png)

### 为什么任务很重要

任务相关的方向信号有个朴素的解读：数学推理常依赖局部决定的 token 选择，小偏差会沿着解题过程累积；代码的正确性更偏结构性，许多 token 层面不同的程序都能实现同一规格，因此偏离 BF16 的 token 分布未必意味着失败。在 BF16 分布与任务更对齐的代码专用模型上，漂移会更一致地有害。

一句话：KLD 度量的是量化模型离参考移动了多远，得分取决于这种移动是否朝有用的方向。

## 6 局限与实践含义

本文是对量化模型选择中保真度指标的研究，并非声称 KLD/PPL 无用。在 lossy zone 里它们仍是有效的粗糙劣化探测器；失效只发生在更窄的场景：用户在近基线量化版本中挑选时，没有观察到可靠的排序信号。

silent-zone 阈值是描述性的、依队列而定：取决于参考模型、量化方法、基准集和 KLD 设置，因此作者不主张把 $`\tau=0.064`$ 或 $`\tau=0.027`$ 当通用决策规则。分析仅限两个模型族，路由研究又集中在 LiveCodeBench。由于近基线区域样本很少（ $`n\approx 16`$ – $`22`$ ），附录 E 中宽大的置信区间反映的是 silent-zone 估计的不确定性，而不是"真实相关恰好为零"的证据。

实践上，保真度指标应当当作诊断而非选模排序标准：高 KLD/PPL 可以标出损坏的模型，但一旦进入近基线，更小的数值并不必然意味着更好的任务质量；下游评测、硬件适配、吞吐与具体负载的约束仍然不可替代。

## 7 结论

作者评估了 KLD 与 PPL 能否在选择量化 LLM 时作为下游质量的代理。两个队列里，KLD 在整个质量范围内看似有预测力，但信号主要来自劣化的低 bpw 变体；在近基线的 silent zone，相关性在不同模型族与度量变体上都塌缩，逐 prompt KLD 也救不了选模。volume–direction 分解说明了原因：KLD 追踪量化模型与参考"多常不一致"，而基准质量取决于这些不一致是帮忙还是添乱。KLD 度量位移而非方向。部署时，保真度指标应当用来过滤损坏的候选，而不是给近基线候选排序。

## 附录 A：Qwen MMLU 的格式伪影

Qwen 的 MMLU 被排除在 Qwen 综合质量分之外，原因是 prompt 格式伪影而非知识不足。MMLU 采用 5-shot prompt，要求模型只输出最终选项。在这个 prompt 下，Qwen3.6 奇怪地不遵从指令：它不输出示例里那样的"仅答案"格式，而是开始在回答里推理。人工检查生成结果显示模型通常知道正确答案，但因输出格式与期望不符，基准的答案抽取常常无法恢复出有效选项，从而被判错。

由于这一行为在 BF16 参考中就已存在，它会压低队列里每个量化版本的绝对 MMLU 得分，并非量化效应。把它算进来会给整队列添上一个由格式引起、与保真度问题无关的大偏移。因此作者单独报告 Qwen MMLU（表 2），把它从 Qwen 综合分里去掉；Devstral 上没有这一伪影，MMLU 保留在其综合分中。

## 附录 B：Top-$`k`$ 与仅响应 KLD 的测量

本附录说明表 3 中 KLD val-response 行所用的两个 KLD 变体：top-$`k`$ 散度和"仅响应"（SFT 风格）测量协议。

### B.1 全词表 KLD

在单个位置上，自回归模型在词表 $`V`$ 上给出 next-token 分布。令 $`p\equiv p_{\mathrm{BF16}}`$ 为 BF16 参考的分布， $`q\equiv p_{\mathrm{quant}}`$ 为候选量化模型在同一上下文下的分布。 $`q`$ 相对 $`p`$ 的 KL 散度为

```math
\mathrm{KL}(p\,\|\,q)\;=\;\sum_{i\in V}p(i)\,\log\frac{p(i)}{q(i)}\qquad(2)
```

当且仅当 $`q\equiv p`$ 时为 $`0`$ ， $`q`$ 把概率质量挪得越多越大。期望按参考分布 $`p`$ 取，所以该度量正是在参考放置质量的地方惩罚量化模型。主指标是 (2) 在所有被打分位置上的均值。

### B.2 Top-$`k`$ KLD

并非所有 next-token 预测同等重要。实际从 LLM 采样时只会用到少数几个候选 token，词表的绝大部分永远不会被抽到；把这些从不被采样的 token 的概率也算进 (2)，度量的是一个与模型实际会生成什么无关的尾部上的一致性。更关心的是量化模型在参考会合理采样的那几个 token 上是否与参考一致。因此作者把测量限制在两个分布各自的 top-$`k`$ token 上并重新归一化。

令 $`\mathcal{S}_{p}`$ 与 $`\mathcal{S}_{q}`$ 分别为 $`p`$ 与 $`q`$ 下概率最高的 $`k`$ 个 token 的下标集合。每一边在各自的支撑集上重新归一化：

```math
\tilde{p}(i)=\frac{p(i)}{Z_{p}},\qquad\tilde{q}(i)=\frac{q(i)}{Z_{q}}\qquad(3)
```

其中 $`Z_{p}=\sum_{j\in\mathcal{S}_{p}}p(j)`$ ， $`Z_{q}=\sum_{j\in\mathcal{S}_{q}}q(j)`$ ；归一化项 $`\log Z_{p}`$ 、 $`\log Z_{q}`$ 在对数空间里计算以保证数值稳定。top-$`k`$ 散度在参考的支撑集 $`\mathcal{S}_{p}`$ 上求和：

```math
\mathrm{KL}_{k}(p\,\|\,q)\;=\;\sum_{i\in\mathcal{S}_{p}}\tilde{p}(i)\,(\log\tilde{p}(i)-\log\tilde{q}(i))\qquad(4)
```

微妙之处在于：当参考里重要的 token $`i\in\mathcal{S}_{p}`$ 不在量化模型自己的 top-$`k`$ 集合里（ $`i\notin\mathcal{S}_{q}`$ ），即量化模型实际上"抛弃"了参考在意的 token。由于 $`\tilde{q}`$ 是在 $`\mathcal{S}_{q}`$ 上归一化的，它给这种 token 的质量为零，于是 $`\log\tilde{q}(i)=-\infty`$ ，相应项乃至整个散度会趋于 $`+\infty`$ 。为保持有限，作者用一个固定的对数概率下限替换这个 $`-\infty`$ ：

```math
\log\tilde{q}(i)=\begin{cases}\log q(i)-\log Z_{q}, & i\in\mathcal{S}_{q},\\ c_{\min}, & i\notin\mathcal{S}_{q},\end{cases}\qquad(5)
```

取 $`c_{\min}=-10`$ 。该下限把缺失 token 的贡献封顶为 $`\tilde{p}(i)\,(\log\tilde{p}(i)-c_{\min})`$ ，所以单个被抛弃的 token 会带来大但有界的惩罚，而不是发散。这个设计有两条性质：

- **精确退化**：当两个 top-$`k`$ 集合相同（ $`\mathcal{S}_{p}=\mathcal{S}_{q}`$ ）时，每一项都用重新归一化的 $`\log\tilde{q}(i)`$ ，(4) 退化为普通的重新归一化 top-$`k`$ KLD。
- **质量搬移敏感**：当支撑集不同时，被下限处理的项会暴露"量化模型把质量挪到参考 top-$`k`$ 之外"的情形，这是只做重新归一化的度量会掩盖的。

除了丢掉无关的尾部质量，top-$`k`$ 限制还有很大的实际好处：B.3 的两遍协议必须缓存参考分布在每个被打分位置上的值，只存 $`k`$ 个 token 而非整张词表，能让占用缩小几个数量级。以 Qwen3.6-35B-A3B 为例，词表 $`|V|=248{,}320`$ ，一个完整的 next-token 分布按 16 位量化对数概率存储约占 $`\approx 485`$ KB/位置；top-$`60`$ 记录（每个 token 一个 32 位索引加一个 32 位对数概率）只要 $`480`$ 字节，约 $`\sim\!1000\times`$ 的缩减， $`k=20`$ 时升到 $`\sim\!3100\times`$ 。在一百万个被打分的响应 token 上，这相当于大约 $`500`$ GB 与不到半 GB 缓存参考 logits 的差别。

同一个逐位置量 (4) 既可以在纯文本语料（如 WikiText）上评估，也可以像下面这样只在响应 token 上评估。作者报告 $`k\in\lbrace 20,40,60\rbrace`$ ，默认存储的支撑是 $`k=60`$ ；较小的 $`k`$ 复用已排序 top-$`60`$ 列表的前缀。

### B.3 仅响应（SFT 风格）KLD

对指令微调模型的评估，关心的是模型"回答"上的散度，而不是它只被当作条件的 prompt 上的散度。对每个位置求平均会用模型根本不必生成的 prompt token 稀释回答区域的信号。仅响应协议只在响应 token 的预测上度量散度，同时让完整 prompt 保留在条件上下文里。

每个语料样本被分词为一个 prompt 后接一个响应，响应是 BF16 的在策略续写（默认）或精选的参考答案。把拼接后的序列写成

```math
x\;=\;\left[\,\underbrace{x_{1},\dots,x_{m}}_{\text{prompt}},\;\underbrace{x_{m+1},\dots,x_{n}}_{\text{response}}\,\right]\qquad(6)
```

样本作为单个序列解码，因此完整 prompt 会填充 KV cache；但散度只在"下一个 token 是响应 token"的位置上评估：位置 $`t`$ 预测 $`x_{t+1}`$ ，所以这个集合是 $`\lbrace m,m+1,\dots,n-1\rbrace`$ 。prompt 位置 $`\lbrace 1,\dots,m-1\rbrace`$ 只提供上下文，不贡献散度项。

该度量在同一语料上分两遍计算。第 1 遍（BF16 参考）在每个被打分的响应位置存下参考的 top-$`k`$ 下标及其全 softmax 对数概率，需要全词表 KLD (2) 时可选地存整个分布。第 2 遍（量化模型）在完全相同的 token 序列上运行候选模型，在每个被打分位置重新计算它自己的 top-$`k`$ ，并对照存下的参考记录按 (4) 评估 $`\mathrm{KL}_{k}(p\,\|\,q)`$ 。对所有样本的所有响应 token 聚合：

```math
\overline{\mathrm{KL}_{k}}\;=\;\frac{1}{N_{\text{resp}}}\sum_{s}\;\sum_{t=m_{s}}^{n_{s}-1}\mathrm{KL}_{k}(p^{(s)}_{t}\,\|\,q^{(s)}_{t})\qquad(7)
```

其中 $`s`$ 索引样本， $`p^{(s)}_{t},q^{(s)}_{t}`$ 是样本 $`s`$ 在位置 $`t`$ 上参考与量化模型的 next-token 分布， $`N_{\text{resp}}=\sum_{s}(n_{s}-m_{s})`$ 为响应 token 总数。结果只反映量化模型在真正需要生成答案处、以真实 prompt 为条件时的表现，即表 3 中报告的 KLD val-response。

## 附录 C：以质量定义的稳健性检验

正文用一个描述性、依队列而定的 KLD 阈值 $`\tau`$ 来标记近基线簇，选取标准是区内相关统计上不显著（ $`p>0.10`$ ）（第 4 节）。本附录确认 silent-zone 塌缩不是该阈值选择的产物。

### C.1 以质量定义的沉默区

作者用一个完全不依赖 KLD 阈值、仅基于下游质量的定义重做分析。令 $`S_{q}`$ 为量化模型 $`q`$ 的综合分， $`S_{\mathrm{BF16}}`$ 为对应 BF16 参考的综合分。给定最大相对质量下降 $`\delta`$ （以小数表示），若

```math
S_{q}\geq(1-\delta)S_{\mathrm{BF16}}\qquad(8)
```

则认为 $`q`$ 为近基线。主要的以质量定义的划分取 $`\delta=0.01`$ ，即相对质量下降至多 $`1\%`$ ，等价于保留了对应 BF16 参考综合分的至少 $`99\%`$ 。该标准不使用 KLD 或任何 KLD—质量相关。按此定义，近基线区有 18 个 Qwen 量化版本和 22 个 Devstral 量化版本，其余 10 个和 19 个分别划入 lossy zone（表 6）。

**表 6：仅按综合分定义的 silent zone。**

| Quantity | Qwen | Devstral |
|---|---|---|
| Full-cohort $`\rho`$ | −0.72\* | −0.86\* |
| *Quality-defined silent zone ($`\geq 99\%`$ of BF16)* | | |
| Near-baseline quants $`n`$ | 18 | 22 |
| KLD range covered | $`\leq 0.094`$ | $`\leq 0.060`$ |
| Silent-zone $`\rho`$ | −0.07 | −0.23 |
| Silent-zone $`p`$ | 0.80 | 0.31 |

### C.2 塌缩依然存在

在这个以质量定义的区间内，KLD—质量相关仍不显著：Qwen $`\rho=-0.07`$ （ $`p=0.80`$ ），Devstral $`\rho=-0.23`$ （ $`p=0.31`$ ），而全队列相关分别为 $`-0.72`$ 和 $`-0.86`$ （均 $`p\lt 0.001`$ ）。因此塌缩不依赖正文使用的基于 KLD 的阈值。在 Qwen 上，以质量定义的区间在 KLD 上也比正文的 silent zone 更宽，覆盖到 $`KLD\leq 0.094`$ （Qwen）和 $`KLD\leq 0.060`$ （Devstral），而 $`\tau`$ 分别为 $`0.064`$ 与 $`0.027`$ 。

### C.3 对质量门槛的敏感性

表 7 把 $`\delta`$ 质量门槛（相对 BF16 的下降）从 $`0.5\%`$ 变到 $`3.0\%`$ 。门槛放宽到 $`1.5\%`$ 为止，两个队列的 KLD—质量相关都保持不显著。继续放宽后，劣化的量化版本进入近基线集合，预期的负相关重新出现：Devstral 在 $`\delta=2.0\%`$ 时达到显著（ $`\rho=-0.41`$ ， $`p=0.04`$ ），Qwen 在 $`\delta=2.5\%`$ 时达到显著（ $`\rho=-0.55`$ ， $`p\lt 0.01`$ ）。这与主结论一致：只有当足够劣化的模型进入比较集时，KLD 才开始提供信息，近基线候选之间则没有。

**表 7：以质量定义的 silent zone 对部署门槛 $`\delta`$ （相对 BF16 的最大下降）的敏感性。 $`n`$ 为近基线量化版本数。塌缩在两个队列上直到 $`\delta=1.5\%`$ 都不显著； $`\delta=1\%`$ 这一操作点在原文中加粗。**

| $`\delta\%`$ | Qwen $`n`$ | Qwen $`\rho`$ | Qwen $`p`$ | Devstral $`n`$ | Devstral $`\rho`$ | Devstral $`p`$ |
|---|---|---|---|---|---|---|
| 0.5 | 14 | +0.11 | 0.71 | 16 | +0.02 | 0.93 |
| **1.0** | 18 | **−0.07** | 0.80 | 22 | **−0.23** | 0.31 |
| 1.5 | 18 | −0.07 | 0.80 | 23 | −0.30 | 0.16 |
| 2.0 | 20 | −0.25 | 0.29 | 25 | −0.41 | 0.04 |
| 2.5 | 24 | −0.55 | 0.00 | 26 | −0.47 | 0.02 |
| 3.0 | 24 | −0.55 | 0.00 | 26 | −0.47 | 0.02 |

### C.4 度量无关性得以保留

在以质量定义的 silent zone 上重复表 3 的各测量变体，得到同样的定性结果（表 8）：KLD 各种聚合、PPL 各种形式、top-1 一致率、长上下文变体、仅响应变体在该区间内全部保持不显著（Qwen $`|\rho|\leq 0.13`$ ；Devstral $`|\rho|\leq 0.25`$ ），确认结论既不特属于某个度量定义，也不依赖 KLD 阈值。

**表 8：以质量定义的 silent zone（综合分 $`\geq 99\%`$ BF16）下的度量无关性。**

| Metric variant | Qwen full | Qwen $`\geq`$ 99% | Devstral full | Devstral $`\geq`$ 99% |
|---|---|---|---|---|
| KLD mean wiki c512 | −0.72\* | −0.07 | −0.86\* | −0.23 |
| KLD median wiki c512 | −0.69\* | −0.04 | −0.86\* | −0.23 |
| KLD p90 wiki c512 | −0.71\* | −0.05 | −0.86\* | −0.23 |
| KLD p99 (tail) wiki c512 | −0.75\* | −0.13 | −0.86\* | −0.21 |
| mean $`\Delta\log`$-PPL wiki c512 | −0.68\* | −0.05 | −0.87\* | −0.25 |
| PPL ratio (q/base) wiki c512 | −0.68\* | −0.05 | −0.87\* | −0.25 |
| PPL diff wiki c512 | −0.68\* | −0.05 | −0.87\* | −0.25 |
| top-1 agreement % wiki c512 | +0.70\* | +0.02 | +0.86\* | +0.24 |
| KLD wiki c8k (long context) | −0.72\* | −0.07 | −0.86\* | −0.22 |
| PPL ratio wiki c8k | −0.69\* | −0.04 | −0.86\* | −0.20 |
| top-1 agreement % wiki c8k | +0.69\* | +0.03 | +0.86\* | +0.24 |
| KLD val-wiki c512 | −0.71\* | −0.04 | — | — |
| KLD val-response top-$`k`$=60 | −0.73\* | −0.06 | −0.86\* | −0.22 |
| KLD val-response top-$`k`$=20 | −0.73\* | −0.06 | −0.87\* | −0.23 |

### C.5 是检验，不是选择方法

以质量定义的区间并不打算作为可操作的选择规则：用户在跑基准之前并不知道下游质量。它只被用作稳健性检验。因此正文仍保留基于 KLD 的 $`\tau`$ ，作为对该塌缩在 KLD 空间中的描述性刻画，而本附录验证在仅用质量的定义下塌缩同样存在。

## 附录 D：内部验证数据集

表 3 中 KLD val-response 行是在内部指令混合集的保留验证切片上计算的，仅用作稳健性检验，主指标仍是 512 上下文的 WikiText KLD。验证切片的目的是检验在更接近指令遵循使用场景的 prompt 分布下，silent-zone 塌缩是否依然存在。

对每个参考模型，作者分别构建验证切片：从覆盖指令遵循、多轮对话、代码生成、数学推理、工具调用和多语言 prompt 的源数据集中做分层抽样。这些切片没有用于训练本研究中的任何量化模型，只用来对相应 BF16 参考计算仅响应 KLD。

**表 9：用于表 3 中 KLD val-response 稳健性检验的内部验证切片。**

| Property | Qwen | Devstral |
|---|---|---|
| Samples (scored) | 1,662 | 1,364 |
| Median prompt length | 174 | 168 |
| Tool-bearing samples (%) | 9.3 | 20.8 |
| Thinking-mode samples (%) | 24.8 | — |

## 附录 E：核心相关系数的置信区间

为估计核心 Spearman 相关的不确定性，作者对量化模型做非参数自助法（bootstrap）：对每个队列与划分，每次重采样从相应集合有放回地抽 $`n`$ 个模型并重算 $`\rho(\mathrm{KLD},\mathrm{composite})`$ 。用 $`B=10{,}000`$ 次重采样、固定随机种子，报告百分位法 $`95\%`$ 置信区间，区间与对应点估计使用同一数据与分区定义。

由于 silent-zone 子集很小，这些区间应当理解为不确定性估计，而不是"真实相关恰好为零"的证据。该分析的目的是检验：强的全队列 KLD—质量关系在近基线区域内是否也得到支持。

**表 10：核心 Spearman 相关的自助法 $`95\%`$ 置信区间（对量化模型做百分位自助区间）。**

| Analysis | Cohort | $`n`$ | $`\rho`$ | 95% CI |
|---|---|---|---|---|
| Full cohort | Qwen | 28 | −0.72 | $`[-0.89,-0.39]`$ |
| Full cohort | Devstral | 41 | −0.86 | $`[-0.95,-0.68]`$ |
| KLD-defined silent zone | Qwen | 17 | +0.00 | $`[-0.53,+0.54]`$ |
| KLD-defined silent zone | Devstral | 16 | −0.24 | $`[-0.63,+0.33]`$ |
| Lossy zone | Qwen | 11 | −0.80 | $`[-1.00,-0.29]`$ |
| Lossy zone | Devstral | 25 | −0.94 | $`[-0.99,-0.81]`$ |
| Quality-defined silent zone | Qwen | 18 | −0.07 | $`[-0.55,+0.47]`$ |
| Quality-defined silent zone | Devstral | 22 | −0.23 | $`[-0.63,+0.29]`$ |
| Volume, silent zone | Qwen | 17 | +0.94 | $`[+0.75,+1.00]`$ |
| Volume, silent zone | Devstral | 16 | +0.55 | $`[+0.01,+0.88]`$ |
| Partial $`\rho`$ controlling for volume | Qwen | 17 | −0.35 | $`[-0.75,+0.32]`$ |
| Partial $`\rho`$ controlling for volume | Devstral | 16 | −0.20 | $`[-0.61,+0.47]`$ |

表 10 支持与正文一致的解读：全队列与 lossy zone 的 KLD—质量区间在两个队列上都排除 0；相比之下，基于 KLD 定义与基于质量定义的两种 silent zone 的 KLD—质量区间都很宽并跨过 0。因此应把 silent-zone 结果理解为"近基线区域内检测不到 KLD—质量排序信号"，而不是"真实相关精确为零"的精确估计。volume 相关保持为正（Qwen 尤其明显），而控制 volume 后的偏相关也跨过 0，这与 volume–direction 的解释一致：KLD 可靠追踪位移量，但它对下游质量的残余排序信号在近基线候选中检测不到。

## 附录 F：完整模型列表

两个队列中的所有量化模型列于表 11 与表 12，按 KLD 排序。所有纳入的量化均为各发布者的官方公开 GGUF 版本。

**表 11：Qwen3.6-35B-A3B 队列（ $`n=28`$ ， $`\tau=0.064`$ ）。**

| Publisher | Model | bpw | KLD | comp | zone |
|---|---|---|---|---|---|
| unsloth | UD-Q5_K_XL | 6.14 | 0.0082 | 0.724 | silent |
| AesSedai | Q5_K_M | 6.06 | 0.0083 | 0.718 | silent |
| mudler | APEX-Balanced | 5.91 | 0.0106 | 0.717 | silent |
| bartowski | Q5_K_L | 5.84 | 0.0110 | 0.720 | silent |
| unsloth | UD-Q4_K_XL | 5.16 | 0.0135 | 0.728 | silent |
| AesSedai | Q4_K_M | 5.11 | 0.0140 | 0.719 | silent |
| mudler | APEX-Quality | 5.26 | 0.0140 | 0.727 | silent |
| bartowski | Q4_K_L | 5.02 | 0.0196 | 0.717 | silent |
| bartowski | Q4_K_M | 4.93 | 0.0208 | 0.722 | silent |
| bartowski | IQ4_XS | 4.34 | 0.0285 | 0.725 | silent |
| unsloth | UD-IQ4_NL | 4.16 | 0.0334 | 0.726 | silent |
| AesSedai | IQ4_XS | 4.06 | 0.0335 | 0.717 | silent |
| unsloth | UD-IQ4_XS | 4.09 | 0.0336 | 0.724 | silent |
| unsloth | UD-Q3_K_XL | 3.89 | 0.0434 | 0.715 | silent |
| mudler | APEX-Compact | 3.99 | 0.0451 | 0.707 | silent |
| ByteShape | IQ4_XS-4.15bpw | 4.15 | 0.0504 | 0.731 | silent |
| ByteShape | Q4_K_S-4.22bpw | 4.22 | 0.0582 | 0.723 | silent |
| ByteShape | IQ4_XS-3.93bpw | 3.93 | 0.0689 | 0.721 | lossy |
| unsloth | UD-IQ3_S | 3.15 | 0.0842 | 0.708 | lossy |
| AesSedai | IQ3_S | 3.13 | 0.0850 | 0.705 | lossy |
| ByteShape | Q4_K_S-3.80bpw | 3.80 | 0.0944 | 0.714 | lossy |
| ByteShape | Q3_K_S-3.39bpw | 3.39 | 0.0985 | 0.705 | lossy |
| mudler | APEX-Mini | 3.30 | 0.0994 | 0.695 | lossy |
| ByteShape | IQ3_S-3.48bpw | 3.48 | 0.1223 | 0.706 | lossy |
| ByteShape | IQ3_S-3.00bpw | 3.00 | 0.1273 | 0.706 | lossy |
| ByteShape | Q3_K_S-2.71bpw | 2.71 | 0.1917 | 0.685 | lossy |
| ByteShape | Q3_K_S-2.69bpw | 2.69 | 0.2092 | 0.674 | lossy |
| ByteShape | IQ2_S-2.17bpw | 2.17 | 0.2733 | 0.654 | lossy |

**表 12：Devstral-Small-2-24B 队列（ $`n=41`$ ， $`\tau=0.027`$ ）。**

| Publisher | Model | bpw | KLD | comp | zone |
|---|---|---|---|---|---|
| unsloth | Q8_0 | 8.50 | 0.0008 | 0.696 | silent |
| unsloth | UD-Q8_K_XL | 9.84 | 0.0009 | 0.700 | silent |
| unsloth | UD-Q6_K_XL | 7.05 | 0.0019 | 0.694 | silent |
| bartowski | Q6_K_L | 6.67 | 0.0025 | 0.695 | silent |
| unsloth | Q6_K | 6.56 | 0.0027 | 0.711 | silent |
| bartowski | Q6_K | 6.56 | 0.0027 | 0.697 | silent |
| bartowski | Q5_K_L | 5.83 | 0.0069 | 0.699 | silent |
| unsloth | Q5_K_M | 5.69 | 0.0070 | 0.690 | silent |
| bartowski | Q5_K_M | 5.69 | 0.0071 | 0.692 | silent |
| unsloth | UD-Q5_K_XL | 5.69 | 0.0072 | 0.692 | silent |
| unsloth | Q5_K_S | 5.53 | 0.0084 | 0.695 | silent |
| bartowski | Q5_K_S | 5.53 | 0.0086 | 0.695 | silent |
| unsloth | UD-Q4_K_XL | 4.92 | 0.0200 | 0.695 | silent |
| bartowski | Q4_K_M | 4.86 | 0.0219 | 0.694 | silent |
| unsloth | Q4_K_M | 4.86 | 0.0222 | 0.696 | silent |
| unsloth | Q4_1 | 5.04 | 0.0266 | 0.697 | silent |
| unsloth | Q4_K_S | 4.60 | 0.0274 | 0.691 | lossy |
| bartowski | IQ4_NL | 4.57 | 0.0278 | 0.685 | lossy |
| unsloth | IQ4_NL | 4.57 | 0.0279 | 0.696 | lossy |
| bartowski | IQ4_XS | 4.33 | 0.0284 | 0.691 | lossy |
| unsloth | IQ4_XS | 4.33 | 0.0286 | 0.697 | lossy |
| unsloth | Q4_0 | 4.58 | 0.0387 | 0.690 | lossy |
| ByteShape | IQ4_XS-4.04bpw | 4.04 | 0.0473 | 0.698 | lossy |
| unsloth | UD-Q3_K_XL | 4.02 | 0.0600 | 0.691 | lossy |
| unsloth | Q3_K_M | 3.89 | 0.0684 | 0.683 | lossy |
| ByteShape | IQ3_S-3.47bpw | 3.47 | 0.1181 | 0.685 | lossy |
| unsloth | Q3_K_S | 3.53 | 0.1260 | 0.663 | lossy |
| ByteShape | IQ3_S-3.19bpw | 3.19 | 0.2062 | 0.672 | lossy |
| unsloth | UD-Q2_K_XL | 3.15 | 0.2579 | 0.636 | lossy |
| unsloth | UD-IQ3_XXS | 3.19 | 0.2592 | 0.655 | lossy |
| ByteShape | IQ3_S-2.96bpw | 2.96 | 0.2733 | 0.658 | lossy |
| unsloth | Q2_K_L | 3.07 | 0.2913 | 0.635 | lossy |
| unsloth | Q2_K | 3.01 | 0.2936 | 0.631 | lossy |
| ByteShape | IQ3_S-2.78bpw | 2.78 | 0.3617 | 0.639 | lossy |
| ByteShape | IQ3_S-2.67bpw | 2.67 | 0.4425 | 0.620 | lossy |
| unsloth | UD-IQ2_M | 2.79 | 0.5013 | 0.613 | lossy |
| ByteShape | IQ2_S-2.43bpw | 2.43 | 0.6525 | 0.572 | lossy |
| ByteShape | IQ2_S-2.34bpw | 2.34 | 0.7991 | 0.536 | lossy |
| unsloth | UD-IQ2_XXS | 2.29 | 1.2795 | 0.348 | lossy |
| unsloth | UD-IQ1_M | 2.04 | 2.7823 | 0.128 | lossy |
| unsloth | UD-IQ1_S | 1.88 | 3.5199 | 0.089 | lossy |
