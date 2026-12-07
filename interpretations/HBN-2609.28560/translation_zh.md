> 中文翻译（意译解读，非逐句直译）：Speculative Evaluation of Stochastic LLMs（HBN）。原文：[arXiv:2609.28560](https://arxiv.org/abs/2609.28560)。本文用自己的话按章节复述原文内容，数字、表格与公式保持与原文一致。

# 随机 LLM 的推测式评测（Speculative Evaluation of Stochastic LLMs）

作者：Qianli Shen、Xiang Li、Ruomeng Ding、Yanxi Chen、Daoyuan Chen、Yaliang Li（Alibaba Group / 新加坡国立大学 / UNC Chapel Hill）。arXiv:2609.28560v1 [stat.ML]，2026 年 9 月 23 日。

## 摘要

评测一个带随机性的大模型很贵：benchmark 分数本质上是用随机 rollout 去估计"期望表现"，而常见的"每题均匀重复 b 次"做法完全不管各题 rollout 方差差别极大。本文问的问题是：在 rollout 总数严格固定的前提下，如何让"整个 benchmark 均值"的方差最小。

作者提出 Speculative Evaluation，核心策略叫 Hierarchical Bayesian Neyman（HBN），其中 pilot 大小与阶段权重在评测前（ex ante）联合选好。流程是：先跑一个很短的均匀 pilot；用层次贝叶斯模型把各题的成功次数汇总起来；再用各题采样方差的后验期望做"正整数的 Neyman 分配"。

为缓解 pilot 阶段的同步屏障，HBN-async 会根据尚未完整的 pilot 反馈，提前"投机式"地执行后续 rollout，并只保留最终分配实际选中的那部分。

实验覆盖 6 个 checkpoint、18 组 benchmark，共 107 个非退化的 benchmark-checkpoint profile。在每题 8 到 64 次 rollout 的预算下，相对 Uniform，方差平均降低 12.8% 到 33.6%，优于事后调参的经验（Empirical）与独立贝叶斯两类基线。真实生成实验把 pilot 同步屏障的代价算了进去，结果显示 HBN-async 能压低这部分开销，使统计上的收益真正转化为实际评测收益。

## 1 引言

把一个随机 LLM 当成 benchmark 来评，本质是个统计估计问题：同一道题多次 rollout 可能给出不同答案，所以分数估计的是期望表现而不是确定值。要量化这种不确定性必须重复生成，但因为成本高，很多工作干脆不做（Blackwell et al., 2024）。即使重复了很多次，不确定性也可能不小。以后文研究的 AIME24 + Qwen3.5-4B 为例：每题 $`b=32`$ 次（AIME 的常见做法），正态参考下的 95% 置信区间半宽仍有 $`1.85`$ 个百分点。均匀评测下标准误只按 $`b^{-1/2}`$ 下降，要把误差条减半大约需要 4 倍 rollout。

自动化研究与自我改进让评测成本和精度变得更关键。AFlow、SICA、Darwin Gödel Machine 这类系统会反复提出并评估对 LLM workflow 或 agent 的改动，评测成了循环里的常驻开销；而候选改动往往只带来很小的提升，评测必须足够精确才能区分真实进步与 rollout 噪声，否则搜索会保留无效改动或丢掉有效改动。增加重复次数能提精度，却会抬高每一轮的成本，因此需要在固定 rollout 预算下做出信息量更大的评测。

由此引出更基础的问题：固定预算能否分配得更高效？Uniform 给每题同样多样本，但各题的 rollout 方差差异很大。对二值结果、通过概率为 $`p_{i}`$ 的题，方差是 $`p_{i}(1-p_{i})`$ ：接近 $`p_{i}=1/2`$ 的题天然噪声大，接近 0 或 1 的题只需少量样本就能估准。若方差已知，经典的 Neyman 分配（Neyman, 1992）会把更多 rollout 压到噪声大的题上，使 benchmark 均值方差最小。可现实中方差未知，而学习方差本身就要消耗预算。好的策略需要在"花多少预算学方差"和"自适应分配带来多少收益"之间做权衡。

沿着可行的两阶段 Neyman 设计（Sukhatme and Tang, 1975；Cai and Rafi, 2024），作者为随机 LLM benchmark 提出 Speculative Evaluation，具体策略是 HBN：先用均匀 pilot 覆盖每道题；再用层次贝叶斯模型汇总这些嘈杂的计数，得到各题"后验期望采样方差"得分；然后用精确的整数 Neyman 分配器分发剩余预算，并保证每题至少还有一次新 rollout。pilot 大小与阶段权重在评测前联合确定；由于后续样本是全新的，可以通过加权估计量无偏地复用 pilot 数据。

统计效率并不自动等于运行效率。要确定最终分配，必须拿到所有 pilot 的奖励，这就是一个同步屏障，会让算力空转。因此作者区分两种执行方式：HBN-sync 等待屏障结束后再派发后续请求；HBN-async 利用部分 pilot 反馈做投机式预分配并提前执行后续请求，最终分配决定哪些请求被保留。未被选中的投机请求确实浪费算力，但提前执行能减少屏障处的空闲，从而提高吞吐与整体评测效率。

所以"投机"出现在两个层面：统计层面，用 pilot 证据去预测哪些题值得多采样，这可以降低估计量方差；系统层面，用部分 pilot 反馈去预测哪些后续请求会被保留并提前执行，这在不改变估计量的前提下，帮助把统计效率转成墙钟效率。

三点贡献：

- 把随机 LLM 评测形式化为"最小化方差的整数分配"问题，给出无偏的两阶段 HBN 策略（含事前 pilot 与权重设计、层次信息共享、精确整数分配）。
- 提出 HBN-async，用部分 pilot 反馈投机执行后续请求，缓解同步屏障，使统计增益能转化为实际运行收益。
- 在 107 个 benchmark-checkpoint profile、每题 8 到 64 的预算下，HBN 相对 Uniform 平均降方差 $`12.8\%`$ 到 $`33.6\%`$ ，在这一指标上优于调参后的经验基线与独立贝叶斯基线；真实生成实验显示 HBN-async 缓解了屏障开销。

## 2 背景

**问题设定。** 固定一个 checkpoint 和含 $`N`$ 道题的 benchmark。第 $`i`$ 题的第 $`t`$ 次 rollout 记为 $`Y_{i,t}\sim\mathrm{Bernoulli}(p_{i})`$ ，在给定通过概率向量 $`\mathbf{p}=(p_{1},\ldots,p_{N})`$ 的条件下彼此独立。目标是 benchmark 均值 $`\mu(\mathbf{p})=N^{-1}\sum_{i=1}^{N}p_{i}`$ 。把 $`\mathbf{p}`$ 称为该 benchmark-checkpoint 对的任务概率 profile。

设每题平均预算为 $`b\in\mathbb{Z}_{\geq 1}`$ 。一个分配 $`\mathbf{n}\in\mathbb{Z}_{\geq 1}^{N}`$ 要满足 $`\sum_{i=1}^{N}n_{i}=Nb`$ 。在该分配下定义 $`\widehat{p}_{i}=n_{i}^{-1}\sum_{t=1}^{n_{i}}Y_{i,t}`$ 与 $`\widehat{\mu}(\mathbf{n})=N^{-1}\sum_{i=1}^{N}\widehat{p}_{i}`$ 。该估计量条件无偏，方差为

```math
\mathrm{Var}\left(\widehat{\mu}\mid\mathbf{p},\mathbf{n}\right)=\frac{1}{N^{2}}\sum_{i=1}^{N}\frac{\sigma_{i}^{2}}{n_{i}},\qquad\sigma_{i}^{2}=p_{i}(1-p_{i}).\qquad(1)
```

因此"神谕"（oracle）分配要解：

```math
\min_{\mathbf{n}\in\mathbb{Z}_{\geq 1}^{N}}\sum_{i=1}^{N}\frac{\sigma_{i}^{2}}{n_{i}}\quad\text{subject to}\quad\sum_{i=1}^{N}n_{i}=Nb.\qquad(2)
```

**神谕 Neyman 分配。** Uniform 取 $`n_{i}=b`$ ，方差为 $`V_{\mathrm{unif}}(\mathbf{p})=(N^{2}b)^{-1}\sum_{i}\sigma_{i}^{2}`$ 。为得到解析基准，先放松整数约束和每题至少一次的下界。若神谕知道 $`\mathbf{p}`$ ，经典 Neyman 分配为 $`n_{i}^{*}=Nb\sigma_{i}/\sum_{j}\sigma_{j}`$ 。对总方差为正的 profile，它相对 Uniform 的方差比为

```math
R_{N}:=\frac{V_{\mathrm{oracle}}}{V_{\mathrm{unif}}}=\frac{(\sum_{i}\sigma_{i})^{2}}{N\sum_{i}\sigma_{i}^{2}}\leq 1.\qquad(3)
```

不等号由 Cauchy-Schwarz 给出。也就是说，题目间的异质性带来降方差空间，但所需的 $`\sigma_{i}`$ 是未知的，实际策略必须先用 pilot 学习，再分配剩余预算。

**两阶段评测。** 沿用基于初步样本的经典可行 Neyman 设计（Sukhatme and Tang, 1975；Cai and Rafi, 2024），本文的两阶段策略要求 $`b\geq 2`$ ，并在每题上花费整数 pilot 预算 $`1\leq m\leq b-1`$ 。令 $`S_{i}=\sum_{t=1}^{m}Y^{(0)}_{i,t}`$ 为第 $`i`$ 题 pilot 的成功次数， $`S=(S_{1},\ldots,S_{N})`$ 为整个 pilot 向量。pilot 决定一个正整数的第二阶段分配 $`\mathbf{L}(S)`$ ，满足 $`\sum_{i=1}^{N}L_{i}(S)=N(b-m)`$ 。分配可以随 pilot 自适应，但第二阶段的 rollout $`Y^{(1)}_{i,t}`$ 是全新的，且在给定 pilot 的条件下独立。

定义两阶段各自的估计量： $`\widehat{\mu}_{0}=(Nm)^{-1}\sum_{i}S_{i}`$ ，以及 $`\widehat{\mu}_{1}=N^{-1}\sum_{i}L_{i}(S)^{-1}\sum_{t=1}^{L_{i}(S)}Y^{(1)}_{i,t}`$ 。只要阶段权重 $`w\in[0,1]`$ 是在目标评测之前就定下的确定值，pilot 就能被无偏地回收利用：

```math
\widehat{\mu}_{w}=w\widehat{\mu}_{0}+(1-w)\widehat{\mu}_{1}.\qquad(4)
```

原因是 pilot 估计量无偏，而续采估计量在给定 pilot 条件下无偏，所以任何事前固定的 $`w`$ 都给出无偏的合并估计。

在这个策略类里，要寻找事前承诺的 $`m`$ 、 $`w`$ 以及只依赖 pilot 的分配规则 $`\mathbf{L}(\cdot)`$ ：

```math
\min_{m\in\mathbb{Z},\ 1\leq m\leq b-1,\ 0\leq w\leq 1,\ \mathbf{L}(\cdot)\ \text{pilot-measurable}}\mathrm{Var}(\widehat{\mu}_{w}\mid\mathbf{p})\quad\text{subject to}\quad\mathbf{L}(S)\in\mathbb{Z}_{\geq 1}^{N},\quad\sum_{i=1}^{N}L_{i}(S)=N(b-m).\qquad(P)
```

这个设计在最终续采分配之前引入了一个同步点。阶段越多，自适应越细，但协调开销越大；第 3.2 节专门处理围绕这个两阶段屏障的执行问题。附录 D 对相关工作做了完整讨论，包括这一选择与经典两阶段设计及近期在线分配方法的关系。

## 3 基于异步层次贝叶斯 Neyman 分配的推测式评测

由于问题 (P) 里的任务概率 profile 未知，作者不去最小化某个具体 profile 下的条件方差，而是最小化"先验平均风险"来选择事前承诺的 pilot 大小与阶段权重。层次贝叶斯模型由此给出 HBN 策略。

### 3.1 统计层面的投机：层次贝叶斯 Neyman 分配

**层次方差估计。** 令 $`\xi\in(0,1)`$ 表示该 benchmark-checkpoint 对的潜在平均成功概率， $`\delta\in(0,1)`$ 表示归一化后的题间离散度。对两者设独立超先验 $`\pi_{\xi}`$ 与 $`\pi_{\delta}`$ ，令 $`\kappa=(1-\delta)/\delta`$ ，并取

```math
p_{i}\mid\xi,\delta\overset{\mathrm{iid}}{\sim}\mathrm{Beta}\left(\xi\kappa,(1-\xi)\kappa\right).\qquad(5)
```

超先验与条件任务模型一起诱导出 $`(\xi,\delta,\mathbf{p})`$ 上的联合层次先验 $`\pi`$ 。这种参数化给出 $`\mathbb{E}[p_{i}\mid\xi,\delta]=\xi`$ ， $`\mathrm{Var}(p_{i}\mid\xi,\delta)=\xi(1-\xi)\delta`$ ，以及期望采样方差 $`\mathbb{E}[p_{i}(1-p_{i})\mid\xi,\delta]=\xi(1-\xi)(1-\delta)`$ 。

推导对任何预先指定的超先验都成立，超先验只影响分配效率，不影响无偏性。文中所有 HBN 分析与实验都用未经调参的参考设置 $`\xi,\delta\overset{\mathrm{ind}}{\sim}\mathrm{Beta}(1,1)`$ ，并且只有 pilot 会更新超参数后验。

对第 2 节的 pilot 计数 $`S=(S_{1},\ldots,S_{N})`$ ，记 $`\mathrm{B}(a,b)`$ 为 Beta 函数。Beta-二项共轭给出超参数后验：

```math
\pi(\xi,\delta\mid S)\propto\pi_{\xi}(\xi)\pi_{\delta}(\delta)\prod_{i=1}^{N}\frac{\mathrm{B}(\xi\kappa+S_{i},(1-\xi)\kappa+m-S_{i})}{\mathrm{B}(\xi\kappa,(1-\xi)\kappa)}.\qquad(6)
```

Neyman 分配依赖的是一次新 rollout 的条件采样方差 $`p_{i}(1-p_{i})`$ 。由于 $`p_{i}`$ 未知，就用它的后验期望：

```math
\widetilde{v}_{i}(S):=\mathbb{E}[p_{i}(1-p_{i})\mid S]=\mathbb{E}_{\xi,\delta\mid S}\left[\frac{(\xi\kappa+S_{i})((1-\xi)\kappa+m-S_{i})}{(\kappa+m)(\kappa+m+1)}\right].\qquad(7)
```

整个向量 $`S`$ 负责更新共享的超参数，而 $`S_{i}`$ 提供该题自己的证据。因此即使某题 pilot 全对或全错， $`\widetilde{v}_{i}(S)`$ 仍然为正。

**后验 Neyman 分配。** 看完完整 pilot 后，最小化后验期望方差，在放松整数与下界的情形下得到 $`L_{i}\propto\sqrt{\widetilde{v}_{i}(S)}`$ 。实际评测时求解的是

```math
\mathbf{L}^{\mathrm{B}}(S)\in\arg\min_{L_{i}\in\mathbb{Z}_{\geq 1},\ \sum_{i}L_{i}=N(b-m)}\sum_{i=1}^{N}\frac{\widetilde{v}_{i}(S)}{L_{i}}.\qquad(8)
```

做法是从 $`L_{i}=1`$ 出发，把剩下的每个 rollout 依次分给"边际方差下降"最大的题，边际下降量为 $`\Delta_{i}(L_{i})=\widetilde{v}_{i}(S)/[L_{i}(L_{i}+1)]`$ 。这些增益随 $`L_{i}`$ 递减，所以贪心得到的就是精确的整数最优解，同时保持预算总量，并保证每题都有新 rollout。

**联合选择 pilot 与权重。** 对固定的 $`\mathbf{p}`$ ，pilot 估计量与续采估计量不相关：给定 pilot 时 $`\widehat{\mu}_{1}`$ 的条件均值是非随机量 $`\mu(\mathbf{p})`$ 。因此对任何固定的 $`(m,w)`$ 和续采规则 $`\mathbf{L}`$ ，条件方差精确为

```math
\mathrm{Var}(\widehat{\mu}_{w}\mid\mathbf{p})=w^{2}A_{m}(\mathbf{p})+(1-w)^{2}B_{m}(\mathbf{p};\mathbf{L}),
```

```math
A_{m}(\mathbf{p})=\frac{1}{N^{2}m}\sum_{i}p_{i}(1-p_{i}),\qquad B_{m}(\mathbf{p};\mathbf{L})=\frac{1}{N^{2}}\mathbb{E}_{S\mid\mathbf{p}}\left[\sum_{i}\frac{p_{i}(1-p_{i})}{L_{i}(S)}\right].\qquad(9)
```

HBN 只用 $`(b,N)`$ 和参考先验 $`\pi`$ 事前选定 $`(m,w)`$ 。记 $`\overline{v}_{\pi}=\mathbb{E}_{\pi}[p_{i}(1-p_{i})]`$ 。对每个候选 pilot，定义去掉公共因子 $`N^{-2}`$ 的先验平均方差质量：

```math
A_{\pi,m}=\frac{N\overline{v}_{\pi}}{m},\qquad B_{\pi,m}=\mathbb{E}_{S\sim\pi}\left[\sum_{i=1}^{N}\frac{\widetilde{v}_{i}(S)}{L_{i}^{\mathrm{B}}(S)}\right].\qquad(10)
```

期望同时覆盖超参数、任务概率和 pilot 结果。相对先验平均的 Uniform 风险，Bayes 风险为

```math
\mathcal{R}_{\pi,N}(b,m,w)=\frac{b}{N\overline{v}_{\pi}}\left\lbrace w^{2}A_{\pi,m}+(1-w)^{2}B_{\pi,m}\right\rbrace .\qquad(11)
```

对每个整数 $`m`$ ，Bayes 最优权重与最小风险有闭式：

```math
w_{\pi,m}^{*}=\frac{B_{\pi,m}}{A_{\pi,m}+B_{\pi,m}},\qquad\mathcal{R}_{\pi,N}^{*}(b,m)=\frac{b}{N\overline{v}_{\pi}}\frac{A_{\pi,m}B_{\pi,m}}{A_{\pi,m}+B_{\pi,m}}.\qquad(12)
```

在整数 $`m=1,\ldots,b-1`$ 上最小化 $`\mathcal{R}_{\pi,N}^{*}(b,m)`$ 选出 $`m_{\mathrm{B}}^{*}`$ ，再令 $`w_{\mathrm{B}}^{*}=w_{\pi,m_{\mathrm{B}}^{*}}^{*}`$ 。两者都在参考先验下离线确定，不依赖任何目标评测的结果。完整的统计流程见附录 A 的算法 1。

### 3.2 系统层面的投机：异步预分配

HBN 在统计上引入了唯一一个同步点：只有当每个 pilot 奖励都到手，续采分配才能最终确定。对同一套统计流程，有两种执行方案。HBN-sync：先执行全部 pilot 请求，等所有奖励返回，计算最终分配，再派发续采请求；这个屏障会让 worker 在等待 pilot 长尾时空闲。HBN-async：利用部分 pilot 反馈，提前投机执行续采请求，不改变统计设计，也不改变最终分配规则。

在屏障之前的某个时刻 $`t`$ ，第 $`i`$ 题已有 $`n_{i}(t)\leq m`$ 个已打分的 pilot rollout 和 $`S_{i}(t)`$ 个成功，且至少有一题满足 $`n_{i}(t)\lt m`$ 。把 $`S(t)`$ 与 $`\mathbf{n}(t)`$ 记为对应向量。把式 (7) 中公共的计数 $`m`$ 换成各题自己的计数 $`n_{i}(t)`$ ，就得到用于预分配的临时后验；在这个分布下套用式 (7) 得到部分分配得分：

```math
\widetilde{v}_{i}^{(t)}=\mathbb{E}_{\xi,\delta\mid S(t),\mathbf{n}(t)}\left[\frac{(\xi\kappa+S_{i}(t))((1-\xi)\kappa+n_{i}(t)-S_{i}(t))}{(\kappa+n_{i}(t))(\kappa+n_{i}(t)+1)}\right].\qquad(13)
```

把 $`\widetilde{v}_{i}^{(t)}`$ 代入式 (8) 得到临时分配 $`\mathbf{L}^{\mathrm{B},(t)}`$ ，随着 pilot 奖励陆续到达而更新。如果生成延迟与结果有关，这个调度信号可以对成本敏感。一旦所有指定的 pilot 奖励都到齐，它就恢复为与 HBN-sync 相同的最终分配规则，没有按完成时间做选择。

这些部分量为 HBN-async 的请求队列管理提供在线信号。规则按优先级如下：

1. **Pilot 优先。** 所有 pilot 请求先于任何续采请求提交，待处理的 pilot 准入总是优先。
2. **按分配门控续采。** 对第 $`i`$ 题的第 $`\ell`$ 个续采请求，令 $`r_{i,\ell}^{(t)}=\ell/L_{i}^{\mathrm{B},(t)}`$ 。只有 $`r_{i,\ell}^{(t)}\leq 1`$ 的请求才进入队列，按 $`r_{i,\ell}^{(t)}`$ 递增排序，并用确定性规则打破平局。部分更新会刷新待处理队列，但不取消已在执行的工作。
3. **固定 ID 回收。** pilot 与续采的结果都按执行前固定好的请求 ID 回收。即使同一题的另一个请求更早完成，也不能顶替指定 ID，因为这种替换会引入与延迟相关的选择偏差。

当所有 pilot 奖励就绪后，部分构造退化为正式的 $`\mathbf{L}^{\mathrm{B}}(S)`$ 。对每道题，路由器复用前 $`L_{i}^{\mathrm{B}}(S)`$ 个续采请求，补交前缀中缺失的请求，对多余的工作：已完成的丢弃，排队中的取消，运行中的中止。在第 2 节的条件独立假设下，无偏性保持不变。异步执行方案见附录 A 的算法 2。

## 4 实验

实验把统计效率与执行成本分开看。第 4.2 节在固定的经验任务概率 profile 上评估估计量方差；第 4.3 节用真实推理测量生成与协调开销，并通过耦合奖励让 HBN-sync 与 HBN-async 得到完全相同的最终分配；最后把重放得到的方差比与实测运行时间结合，做"方差等价成本"的对比。

### 4.1 Benchmark 与 rollout 数据

**模型与 benchmark。** 取 6 个 checkpoint 与 18 组 benchmark 的完整网格，共 108 个 benchmark-checkpoint 对。checkpoint 为 Qwen2.5-3B、7B、32B（Qwen Team, 2025）与 Qwen3.5-4B、9B、27B（Qwen Team, 2026）。benchmark 包括：AIME 2024-2026、HMMT（Dekoninck et al., 2026）、MATH-100（Hendrycks et al., 2021）；GPQA Diamond 的生物、化学、物理分区，MMLU Science，SuperGPQA Science；一个 100 题的纯文本 HLE 子集；以及 LiveCodeBench 的 easy/medium/hard 分区（仅取 2024 年 3 月 30 日之后发布的题）。各组合计 1,418 道题，组的大小 $`N\in\lbrace 19,30,86,93,100\rbrace `$ 。

**Rollout 语料与任务概率 profile。** 对每个"题目-checkpoint"组合独立采样 $`K=1024`$ 个回复，共 8,712,192 条回复。令 $`Y_{ik}\in\lbrace 0,1\rbrace `$ 表示第 $`i`$ 题第 $`k`$ 次 rollout 按该 benchmark 的评分规则是否正确，附录 B.1 记录了 rollout 与评分协议。对每个 benchmark-checkpoint 对，估计 $`\widehat{p}_{i}^{(K)}=K^{-1}\sum_{k=1}^{K}Y_{ik}`$ 。108 个向量 $`\widehat{\mathbf{p}}^{(K)}`$ 各自估计了对应对的任务概率 profile。GPQA Diamond Biology + Qwen2.5-3B 的 profile 是退化的：每个 $`\widehat{p}_{i}^{(K)}`$ 非 0 即 1，在这个固定经验 profile 下评测方差为零，Uniform 归一化比值没有定义。因此剔除这一对，保留 107 个 profile。

### 4.2 方差降低与稳健性

这一节回答两个问题：

- RQ1：HBN 在不同预算下是否比 Uniform 降低评测方差？
- RQ2：贝叶斯正则化与层次信息共享是否改善分配？

**实验设计。** 固定 107 个保留下来的 profile，预算取 $`b\in\lbrace 8,16,32,64\rbrace `$ 。对每个 profile 和每个候选策略，平均 8192 次独立 pilot 抽样，续采方差用式 (9) 解析计算。指标是 Uniform 归一化方差，在每个预算上对各 profile 等权平均，Uniform 对应 100%。Oracle 知道 profile 并求解精确的正整数 Neyman 问题，它是不可部署的全信息基准，不是真正的竞争者。重放与随机种子细节见附录 B.4。

**A1：平均方差收益随预算上升。** 表 1 显示，HBN 在每个测试预算下都优于 Uniform，平均归一化方差从 $`b=8`$ 的 87.2% 降到 $`b=64`$ 的 66.4%，预算越大平均统计收益越大。Oracle 仍低得多（40.7% 到 39.3%），说明若完全知道任务概率还能进一步受益；HBN 只能从有限的 pilot 中推断分配得分。

HBN 在几乎所有 profile 上都降低方差，但并非全部。附录 C 给出了 HBN 收益的分布以及唯一的不利 profile，其中 HBN 的方差最多比 Uniform 高 $`2.4\%`$ 。

**A2：贝叶斯正则化与层次共享改善了实测分配。** 为检验这两个机制，把 HBN 与两个消融变体 EN、IBN 比较。三者共用同样的两阶段估计量和精确整数续采分配器，且各自有独立的 pilot-权重设计，因为改变分配得分也会改变"从 pilot 学习"与"分配续采样本"之间的平衡。

- **Tuned Empirical Neyman（EN）**：去掉贝叶斯正则化与层次信息共享，使用经验 pilot 得分 $`S_{i}(m-S_{i})/[m(m+1)]`$ ，并在每个预算下用相同任务数的 profile 事后选择 $`(m,w)`$ 。
- **Tuned Independent Bayesian Neyman（IBN）**：保留贝叶斯正则化但去掉层次共享，使用独立的 $`\mathrm{Beta}(\alpha,\alpha)`$ 先验。它在每个匹配先验下设计 $`(m,w)`$ ，只在各 profile 之上、每个预算事后选择 $`\alpha`$ 。

两个对照都是在评测 profile 上回顾性地选最优设计，得到的是所搜索候选上的"后见之明包络"。这样做有意避免把比较绑到某个随意的默认值上，同时让消融变体拥有相对 HBN 的信息优势。HBN 则固定参考超先验 $`\xi,\delta\sim\mathrm{Beta}(1,1)`$ ，只用 $`(N,b)`$ 事前选 $`(m,w)`$ ，不使用目标评测结果，只有后验和续采分配随 pilot 自适应。HBN 设计与基线实现细节见附录 B.2、B.3。

| 预算 | Oracle | Tuned EN | Tuned IBN | HBN |
|---|---|---|---|---|
| $`b=8`$ | 40.7% | 94.3% | 89.6% | 87.2% |
| $`b=16`$ | 39.9% | 92.6% | 81.9% | 80.1% |
| $`b=32`$ | 39.5% | 91.9% | 74.2% | 73.0% |
| $`b=64`$ | 39.3% | 91.5% | 67.0% | 66.4% |

表 1：107 个 benchmark-checkpoint profile 上的平均 Uniform 归一化方差（Uniform = 100%，越低越好）。EN 与 IBN 使用后见之明调参，HBN 使用事前设计。

表 1 显示，在每个预算上，平均方差从 Tuned EN 到 Tuned IBN 再到 HBN 依次降低，HBN 即便是事前承诺设计，也胜过两条后见之明包络。

即使事后调参，EN 也只能降 $`5.7\%`$ 到 $`8.5\%`$ 。原因是 pilot 全败或全对时它的得分为零，而真实方差可能为正；当其他题得分为正时，这类题通常只拿到强制的 1 次新 rollout。更长的 pilot 能减少这种"假零"，但会压缩续采预算，调 $`(m,w)`$ 无法消除这个权衡。

IBN 的正 $`\alpha`$ 避免了零得分，缓解了这个问题，归一化方差为 $`89.6\%`$ 到 $`67.0\%`$ 。但它的独立先验不在题目之间共享 pilot 信息：每个预算只调一个 $`\alpha`$ ，调整的是整体收缩强度，而不是每个 profile 自己的潜在均值与离散度。HBN 从完整 pilot 中推断这些共享量，让各题互相借力。这一机制与它的优势相符，不过比较的是完整设计，并没有单独隔离"信息共享"这一项。

除消融外，作者还把 TS-Neyman（Morikawa et al., 2026）改造到本文的 Bernoulli 设定作为外部基线。即使对该基线做后见之明调参，HBN 在四个预算上的平均 Uniform 归一化 MSE 也都更低（附录 C.3）。

### 4.3 计算量、系统开销与实际收益

第 4.2 节的方差收益必须与两项成本对照：生成非均匀工作负载的成本，以及等待 pilot 反馈的成本。系统层面的问题是：具体的异步实现能否把 pilot 屏障压得足够小，使得算上执行成本后统计收益依然成立。基于第 3.2 节定义的 HBN-sync 与 HBN-async，研究三个问题：

- RQ3：HBN 额外引入多少计算？
- RQ4：HBN-async 能否通过投机预分配缓解 pilot 同步点的影响？
- RQ5：投机式评测何时带来明确的实际收益？

**实验设计。** 沿用同样的 107 个 profile 与预算 $`b\in\lbrace 8,16,32,64\rbrace `$ ，共 428 个 profile-预算设置。每个 worker 用 8 张 H20 GPU 做生成，三种策略共用并发上限 $`C=256`$ 个未完成请求（每个副本 32 个）。提示词与模型设置沿用 rollout 语料的冻结配置。

为在相同统计分配下比较同步与异步执行，作者把两者的 pilot 奖励耦合起来。若用生成答案的真实奖励，各次运行的 pilot 结果通常不同，续采分配也就不同，执行策略的效果就与分配变化混在一起。因此给每个逻辑请求 ID 指派一个固定的 Bernoulli 奖励（概率为 $`\widehat{p}_{i}^{(K)}`$ ），在各执行策略之间共享，并且只在对应的真实生成完成时才揭晓。于是 HBN-sync 与 HBN-async 拿到相同的 pilot 奖励并选出相同的最终续采 ID。这样控制了分配决策，同时保留真实生成与执行成本，实际回复长度在不同运行间仍可能不同。Benchmark 判分与代码执行延迟不计入。

Uniform 让全部 $`Nb`$ 个均匀分配的请求从一开始就可调度，在同样的并发限制下与 HBN-sync、HBN-async 比较。每个"profile-预算"设置每种策略有一次成功的测量，共 1,284 次策略执行。作者在每个预算上汇总 107 个 profile 的执行成本，关注的是所评估工作负载整体的聚合行为，这些测量不能反映单个设置内的重复运行变异。此外还测了 428 次 Uniform 执行，其预算取向下取整的"方差等价"预算，用于下面的收益-成本对比。执行与记账细节见附录 B.5。

**A3：有用计算与浪费的投机计算。** HBN 相对 Uniform 的计算可拆成两部分：被接受的 rollout 的估计有用 FLOPs，记为 $`F^{\mathrm{useful}}`$ ；被丢弃或运行中被中止请求的浪费 FLOPs，记为 $`F^{\mathrm{waste}}`$ 。两者之和为估计的实际计算量 $`F`$ 。这个分解对 HBN-sync 与 HBN-async 都适用。

第一部分是任务分配带来的有用计算变化：HBN 改变了被接受 rollout 在各题之间的分布，而各题的生成成本不同，总数 $`Nb`$ 不变。第二部分只出现在 HBN-async：预分配的 rollout 没被最终分配选中所造成的投机浪费，包括已完成但被丢弃的和运行中被中止的请求。由于 Uniform 的实际计算全部有用，记账恒等式为

```math
F_{\mathrm{HBN}}-F_{\mathrm{Uniform}}=\left(F^{\mathrm{useful}}_{\mathrm{HBN}}-F_{\mathrm{Uniform}}\right)+F^{\mathrm{waste}}_{\mathrm{HBN}}.\qquad(14)
```

这里 HBN 指任一执行方案；对 HBN-sync， $`F^{\mathrm{waste}}_{\mathrm{HBN}}=0`$ 。表 2 报告了 HBN-async 的这一分解。有用计算相对 Uniform 在汇总口径上增加 2.00% 到 5.62%，而浪费的投机计算占 Uniform 计算量的比例从 $`b=8`$ 的 2.23% 降到 $`b=64`$ 的 0.026%。因此在较大预算下，额外计算主要落在被接受的生成上，尽管被接受 rollout 的数量完全相同。

| $`b`$ | 额外 rollout（相对 Uniform） | 有用 FLOPs（相对 Uniform） | 浪费 FLOPs（相对 Uniform） | 实际 FLOPs（相对 Uniform） |
|---|---|---|---|---|
| 8 | +2.89% | +2.00% | +2.23% | +4.23% |
| 16 | +0.98% | +3.03% | +0.51% | +3.54% |
| 32 | +0.25% | +4.41% | +0.073% | +4.49% |
| 64 | +0.077% | +5.62% | +0.026% | +5.64% |

表 2：HBN-async 在各预算下、107 个 profile 上的计算量。"额外 rollout"为实际 rollout 数相对 Uniform 的相对增幅。FLOPs 按附录 B.5 的方法估计。有用、浪费、实际 FLOPs 三列分别对应式 (14) 的右端第一项、第二项与左端，每个预算下按 profile 求和后除以 Uniform 的总 FLOPs。

**A4：预分配降低了观测到的执行开销。** 尽管有浪费的 FLOPs，HBN-async 在每个测试预算下，相对 HBN-sync 都同时降低了实际时间与按有用 FLOPs 归一化的时间。

| $`b`$ | 实际时间 vs. Uniform：HBN-sync | HBN-async | $`\Delta`$ | 有用 FLOPs 归一化时间 vs. Uniform：HBN-sync | HBN-async | $`\Delta`$ |
|---|---|---|---|---|---|---|
| 8 | +33.73% | +11.15% | $`22.57\%`$ | +30.48% | +8.45% | $`22.03\%`$ |
| 16 | +16.47% | +2.85% | $`13.61\%`$ | +13.39% | +0.14% | $`13.25\%`$ |
| 32 | +13.38% | +5.49% | $`7.89\%`$ | +9.27% | +1.33% | $`7.94\%`$ |
| 64 | +11.10% | +6.56% | $`4.54\%`$ | +5.61% | +1.38% | $`4.23\%`$ |

表 3：各预算下、107 个 profile 的系统时间。各策略列给出相对 Uniform 的百分比增幅，由同一预算下全部 107 个 profile 的总时间之比算得；需要时按 profile 做有用 FLOPs 归一化。 $`\Delta`$ 表示 HBN-sync 与 HBN-async 的差，单位为百分点。

为了更好地评估 pilot 屏障带来的执行开销，作者近似地按有用计算差异调整运行时间。否则时间差可能只反映接受的生成量不同，而不是执行效率不同。对策略 $`p`$ 与 profile $`j`$ 、固定预算，有用 FLOPs 归一化时间为 $`\widetilde{T}_{p,j}=T_{p,j}F^{\mathrm{useful}}_{\mathrm{Uniform},j}/F^{\mathrm{useful}}_{p,j}`$ ，即把实测时间重新缩放到该设置下 Uniform 的有用计算量。对每个 profile-预算设置分别归一化，再在每个预算下对 107 个 profile 等权平均。浪费的计算仍包含在运行时间里，但不计入这一调整中的有用 FLOPs。

表 3 表明，在每个预算下，HBN-async 相对 HBN-sync 同时降低了实际与归一化开销，尽管有投机浪费。归一化前后的 $`\Delta`$ 相近，说明这一降幅在扣除有用计算差异后依然存在。差距在 $`b=8`$ 最大，随预算增大而缩小。

当 $`b\geq 16`$ 时，HBN-async 的平均有用 FLOPs 归一化时间比 Uniform 高出不到 1.4%。因此在该硬件和并发配置下，投机执行把剩余的归一化系统开销压到了大预算下可以忽略的程度。在 $`b=8`$ 时，剩余开销仍有 8.45%。直观上，小预算下等待最后几个 pilot 奖励可能占运行时间的很大比例，而可用来掩盖等待的续采计算又相对较少；预算越大，续采计算越多，可与 pilot 重叠，并把剩余同步成本摊到更长的运行上，相对开销就很小。

**A5：足够的统计收益与远超并发上限的总 rollout 预算。** 令 $`r_{j,b}`$ 为表 1 重放得到的 HBN 的 Uniform 归一化方差。按 Uniform 的 $`1/b`$ 方差缩放，其"连续等价预算" $`b/r_{j,b}`$ 在这些重放比值下与 HBN 的方差相当。其"取整等价预算" $`b^{\downarrow}_{j,b}=\lfloor b/r_{j,b}\rfloor`$ 把该值向下取整成可执行的整数，使 Uniform 的方差不低于 HBN。作者在这个预算下重新实测 Uniform，生成与并发设置不变。

| $`b`$ | 平均等价 rollout 预算：连续 | 取整 | 取整 / 连续 | 实际时间 vs. Uniform：取整等价 Uniform | HBN-async | $`\Delta`$ |
|---|---|---|---|---|---|---|
| 8 | 9.37 | 8.87 | 94.63% | +3.79% | +11.15% | $`-7.36\%`$ |
| 16 | 20.88 | 20.39 | 97.66% | +13.64% | +2.85% | $`+10.79\%`$ |
| 32 | 47.04 | 46.56 | 98.98% | +27.95% | +5.49% | $`+22.46\%`$ |
| 64 | 107.22 | 106.75 | 99.56% | +42.81% | +6.56% | $`+36.25\%`$ |

表 4：107 个 profile 上实测的收益-成本对比。平均预算按任务数加权。预算比表示向下取整后实际执行的预算占连续等价预算的比例： $`\sum_{j}N_{j}b^{\downarrow}_{j,b}/\sum_{j}N_{j}(b/r_{j,b})`$ ，以百分数表示。时间增幅以原预算 Uniform 的总时间为分母；HBN-async 数值来自表 3。 $`\Delta`$ 为取整等价 Uniform 减 HBN-async，单位为百分点。

在 $`b\geq 16`$ 时，取整等价 Uniform 比原预算 Uniform 多用 13.64% 到 42.81% 的总时间，而 HBN-async 只多 2.85% 到 6.56%（表 3）。因此即使取整对 Uniform 有利，HBN-async 在聚合口径上仍保有明显的时间优势。取整去掉的连续 rollout 预算在 $`b=8`$ 为 5.37%，到 $`b=64`$ 降为 0.44%。

在 $`b=8`$ 时，HBN-async 比取整等价 Uniform 更慢，有两个原因限制了收益。第一，统计收益较小，取整又进一步削减了对照组的额外预算：它只保留了连续方差匹配所要求的额外 rollout 的 63.36%。第二，较小的总预算 $`Nb`$ 相对并发上限 $`C=256`$ 提供的续采计算更少，让生成与 pilot 屏障重叠的机会更少，所以 HBN-async 仍保留 8.45% 的有用 FLOPs 归一化开销（表 3）。这些因素叠加，使得这一对比里没有明确的整体收益。

表 4 中优势随预算拉大，是统计与系统效应共同作用的结果。统计上，非均匀分配的机会取决于任务概率 profile，而较大的预算让 HBN 能更充分地利用这一机会，从而在实验中得到更大的平均方差降幅。系统上，增大 $`b`$ 会让总 rollout 预算 $`Nb`$ 相对固定并发上限 $`C`$ 变大，提供更多可与 pilot 重叠的续采计算，降低残余屏障延迟的相对影响。因此，当 profile 提供足够大的分配空间、预算也足以既在统计上利用它又摊薄同步开销时，投机式评测最有益。在本文实验设置下，这一对比在 $`b\geq 16`$ 时显示出明确收益。

## 5 结论与局限

Speculative Evaluation 把层次贝叶斯分配与异步预分配结合，用来改进随机 LLM 评测。HBN 通过层次信息共享和事前设计的 pilot-权重来降低方差；HBN-async 在存在投机浪费的情况下缓解 pilot 屏障。在 107 个 benchmark-checkpoint profile 上，两者结合在本文设置下于 $`b\geq 16`$ 取得明确的聚合收益。仍存在几点局限：

- **统计范围。** 假设结果条件独立且服从 Bernoulli。profile 结构与先验设错会影响效率，也不保证每个 profile 都有收益。
- **系统范围。** 耦合的合成奖励控制了 HBN 两种执行方案间的最终分配，但无法再现"答案对错与生成延迟"在同一道题内的相关性，且计时不含 benchmark 判分。实际收益还取决于生成与判分成本以及并发度。
- **计时精度。** 由于真实生成成本高，每个策略在每个 profile-预算设置下只测了一次。报告的时间收益是在所测硬件与并发下的聚合观察，单个设置内的重复运行变异仍未量化。

后续工作可以把框架扩展到非二值或相关的结果，并研究在生成成本异质、判分反馈真实存在情形下的成本感知分配。

## 附录 A 完整算法

附录 A 给出两个算法的伪代码，这里用文字复述其步骤。

**算法 1：基于 HBN 分配的推测式评测。** 输入：任务 $`1{:}N`$ 、每题整数预算 $`b\geq 2`$ 、参考超先验 $`\pi_{\xi}=\pi_{\delta}=\mathrm{Beta}(1,1)`$ 以及 rollout 过程 $`\mathrm{Rollout}(i)`$ ；输出：无偏估计 $`\widehat{\mu}_{w}`$ 。

1. 离线设计：按式 (12) 在可行 pilot 大小上最小化，联合选出 $`(m,w)\leftarrow(m_{\mathrm{B}}^{*},w_{\mathrm{B}}^{*})`$ ，不使用任何目标结果。
2. 阶段 1（均匀 pilot）：并行地对每题抽取 $`Y^{(0)}_{i,1:m}\leftarrow\mathrm{Rollout}(i)`$ ，并令 $`S_{i}\leftarrow\sum_{t=1}^{m}Y^{(0)}_{i,t}`$ 。
3. 后验更新与精确整数分配：同步（这是唯一的同步点），按式 (6) 计算 $`\pi(\xi,\delta\mid S)`$ ，按式 (7) 计算 $`\widetilde{v}_{i}(S)`$ 。令所有 $`L_{i}\leftarrow 1`$ （保证每题至少一次新 rollout）。当 $`\sum_{i}L_{i}`$ 小于 $`N(b-m)`$ 时，重复：取 $`k\leftarrow\arg\max_{i}\widetilde{v}_{i}(S)/[L_{i}(L_{i}+1)]`$ （边际下降最大的题），令 $`L_{k}\leftarrow L_{k}+1`$ 。
4. 阶段 2（自适应续采）：并行地对每题抽取全新的 $`Y^{(1)}_{i,1:L_{i}}\leftarrow\mathrm{Rollout}(i)`$ 。
5. 无偏聚合：由两阶段数据构造 $`\widehat{\mu}_{0}`$ 与 $`\widehat{\mu}_{1}`$ ，按式 (4) 返回 $`\widehat{\mu}_{w}`$ ，即回收了 pilot。

**算法 2：HBN-async，投机预分配与固定 ID 回收。** 输入：任务、预算 $`b\geq 2`$ 、参考先验 $`\pi`$ 、并发上限 $`C`$ 与 $`\mathrm{Rollout}(i)`$ ；输出：基于最终 HBN 分配的估计 $`\widehat{\mu}_{w}`$ 。

1. 离线设计与 pilot 提交：与算法 1 一样固定 $`(m,w)`$ ；在执行前固定好 pilot ID 与续采 ID $`(i,\ell)`$ ；初始化已打分 pilot 计数 $`n_{i}\leftarrow 0`$ 、成功数 $`S_{i}\leftarrow 0$ 与结果存储；先提交全部 pilot 请求（任何时候最多 $`C`$ 个活跃请求），再考虑续采请求。
2. 部分 pilot 投机：当仍有 pilot 奖励未到时循环。每收到一个完成事件，就按指定 ID 存储结果；若它是第 $`i`$ 题的 pilot 奖励，则更新 $`n_{i}`$ 与 $`S_{i}`$ ；若所有 pilot 奖励都已齐备则跳出；否则按式 (13) 计算部分得分 $`\widetilde{v}_{i}^{(t)}`$ ，用精确整数分配器算出 $`(L_{i}^{\mathrm{B},(t)})_{i=1}^{N}`$ ，把待处理续采刷新为满足 $`\ell\leq L_{i}^{\mathrm{B},(t)}`$ 且尚未提交的 ID，按 $`\ell/L_{i}^{\mathrm{B},(t)}`$ 递增排序（确定性打破平局），已在运行和已完成的续采保持不动。每次循环末尾，用空闲容量先填待处理的 pilot，再填符合条件的续采。
3. 最终分配与回收：用完整 pilot 按式 (8) 算出 $`(L_{i}^{\mathrm{B}}(S))_{i=1}^{N}`$ ，设必需的续采 ID 集合 $`\mathcal{I}\leftarrow\lbrace(i,\ell):1\leq\ell\leq L_{i}^{\mathrm{B}}(S)\rbrace`$ 。保留 $`\mathcal{I}`$ 中已完成的结果与正在运行的请求；丢弃已完成的多余结果，取消排队中的多余请求，中止运行中的多余请求；在并发限制下补交 $`\mathcal{I}`$ 中缺失的 ID；等待每个必需 ID 完成，绝不用更早完成的多余结果顶替。
4. 聚合：由 pilot 结果构造 $`\widehat{\mu}_{0}`$ ，由 $`\mathcal{I}`$ 中的 ID 构造 $`\widehat{\mu}_{1}`$ ，返回 $`\widehat{\mu}_{w}=w\widehat{\mu}_{0}+(1-w)\widehat{\mu}_{1}`$ 。

## 附录 B 实验与实现细节

### B.1 Rollout 生成与评分

所有回复都用 vLLM 0.23.0 生成：温度 $`0.6`$ ，top-$`p=0.95`$ ，不做 top-$`k`$ 截断，token 上限 16,384，bfloat16 推理；模型上下文上限 32,768 token，关闭 prefix caching。Qwen2.5 使用非思考模式；Qwen3.5 使用思考模式，思考 token 最多 8,192（含在总上限内）。使用 master seed 42，并为每个请求确定性地派生种子。

每个生成 worker 含 8 张 96 GB 的 NVIDIA H20 GPU，每张 GPU 托管一个常驻的 tensor-parallel-size-1 副本，由一个路由进程把请求动态分发给 8 个副本。GPU 显存利用率上限为 0.9。Qwen2.5-3B/7B/32B 与 Qwen3.5-4B/9B/27B 的引擎序列上限分别为 256/192/128 与 128/128/64。

提示词、答案抽取与评分因 benchmark 而异：数学题用归一化的数值或符号匹配，选择题用选项抽取。HLE 使用 CAIS 的 judge 提示，judge 为固定的 Qwen3.6-35B-A3B checkpoint（非思考模式，温度为零）。LiveCodeBench 的程序在独立的 CPU worker 上、网络隔离且资源受限的环境里对照测试用例评测。

整个 108 对语料的生成大约需要 411 个有效 model-job 小时，相当于把所有模型级任务依次放在一个独立的 8 卡 H20 worker 上跑 17.1 天。该估计不含评分，也不是精确的 GPU 小时数，因为一些任务同时使用了多个 8 卡 worker。

### B.2 HBN 设计与数值实现

对每个候选 pilot，HBN 估计式 (10) 中的续采质量 $`B_{\pi,m}`$ ，用式 (12) 得到闭式最优权重，并比较得到的 Bayes 风险。它遍历完整可行网格 $`m=1,\ldots,b-1`$ ，所有选中的解都位于搜索范围内部。它在层次参考先验下平均 8 组独立的、每组 8192 次的抽样，在每组内对各候选 pilot 使用公共随机数。采用张量积 Gauss-Legendre 求积， $`\xi`$ 与 $`\delta`$ 每个维度各取 16 阶。在线的完整 pilot 与部分 pilot 后验更新用同一套求积网格；后验权重在对数域用 log-beta 计算与 log-sum-exp 归一化。表 5 给出得到的事前调度。

| $`N`$ | $`b=8`$ | $`b=16`$ | $`b=32`$ | $`b=64`$ |
|---|---|---|---|---|
| 19 | $`(4,0.49)`$ | $`(6,0.35)`$ | $`(10,0.29)`$ | $`(17,0.24)`$ |
| 30 | $`(4,0.48)`$ | $`(6,0.35)`$ | $`(10,0.29)`$ | $`(16,0.22)`$ |
| 86 | $`(4,0.48)`$ | $`(6,0.35)`$ | $`(10,0.28)`$ | $`(16,0.22)`$ |
| 93 | $`(4,0.48)`$ | $`(6,0.35)`$ | $`(10,0.29)`$ | $`(16,0.22)`$ |
| 100 | $`(4,0.48)`$ | $`(6,0.35)`$ | $`(10,0.28)`$ | $`(16,0.22)`$ |

表 5：参考先验下选出的事前 HBN 设计。每个格子给出任务数 $`N`$ 、平均预算 $`b`$ 对应的 $`(m_{\mathrm{B}}^{*},w_{\mathrm{B}}^{*})`$ 。权重显示到小数点后两位，实验使用全精度值，选择过程不使用任何目标对的结果。

### B.3 基线得分与调参

对 $`\alpha>0`$ ，独立贝叶斯 Neyman（IBN）使用

```math
\widetilde{v}_{i}^{\mathrm{IBN}}=\frac{(S_{i}+\alpha)(m-S_{i}+\alpha)}{(m+2\alpha)(m+2\alpha+1)}.\qquad(15)
```

它是匹配先验 $`p_{i}\overset{\mathrm{iid}}{\sim}\mathrm{Beta}(\alpha,\alpha)`$ 下 $`p_{i}(1-p_{i})`$ 的后验期望。 $`\alpha\downarrow 0`$ 的分配规则极限就是经验 Neyman（EN）：

```math
\widetilde{v}_{i}^{\mathrm{EN}}=\frac{S_{i}(m-S_{i})}{m(m+1)}.\qquad(16)
```

相对于插值（plug-in）的 Bernoulli 方差，因子 $`m/(m+1)`$ 对所有题相同，所以不改变分配。

每种方法都把非负得分交给第 3.1 节的"边际增益递减"分配器：从每题一次续采开始，精确地分完剩余预算。若 EN 得分全为零，则续采退化为均匀分配。

EN 用评测 profile 为每个 $`(N,b)`$ 选 $`(m,w)`$ ；IBN 在每个候选先验下设计 $`(m,w)`$ ，再用评测 profile 在每个预算上选 $`\alpha`$ 。

**按任务概率 profile 汇总的 EN 设计。** 用 $`j`$ 索引保留的 profile，令 $`\mathcal{J}_{N}=\lbrace j:N_{j}=N\rbrace`$ 。五种任务数 $`N\in\lbrace 19,30,86,93,100\rbrace `$ 分别含 $`5,24,6,6,66`$ 个 profile。对 profile $`j`$ ，记 $`v_{ji}=\widehat{p}_{ji}^{(K)}(1-\widehat{p}_{ji}^{(K)})`$ ， $`V_{j}=\sum_{i}v_{ji}`$ 。对每个 $`b`$ 和每个 $`m=1,\ldots,b-1`$ ，从固定的任务概率 profile 抽 8192 个 pilot 向量，按式 (16) 构造 EN 得分，并计算精确的续采分配 $`\mathbf{L}_{j}^{\mathrm{EN}}(S;m,b)`$ 。由此估计

```math
C_{j,b,m}^{\mathrm{EN}}=\mathbb{E}_{S\mid\widehat{\mathbf{p}}_{j}^{(K)}}\left[\frac{1}{V_{j}}\sum_{i=1}^{N}\frac{v_{ji}}{L_{ji}^{\mathrm{EN}}(S;m,b)}\right],\qquad\overline{C}_{N,b,m}^{\mathrm{EN}}=\frac{1}{|\mathcal{J}_{N}|}\sum_{j\in\mathcal{J}_{N}}C_{j,b,m}^{\mathrm{EN}}.\qquad(17)
```

由于 pilot 对每个 profile 的 Uniform 归一化方差的贡献是 $`bw^{2}/m`$ ，组均值候选目标为

```math
\mathcal{R}_{N,b}^{\mathrm{EN}}(m,w)=b\left\lbrace \frac{w^{2}}{m}+(1-w)^{2}\overline{C}_{N,b,m}^{\mathrm{EN}}\right\rbrace .\qquad(18)
```

不需要对权重做网格搜索。对每个候选 $`m`$ ，最小化权重与风险为

```math
w_{N,b,m}^{\mathrm{EN}}=\frac{\overline{C}_{N,b,m}^{\mathrm{EN}}}{m^{-1}+\overline{C}_{N,b,m}^{\mathrm{EN}}},\qquad\mathcal{R}_{N,b}^{\mathrm{EN},*}(m)=b\frac{m^{-1}\overline{C}_{N,b,m}^{\mathrm{EN}}}{m^{-1}+\overline{C}_{N,b,m}^{\mathrm{EN}}},\qquad(19)
```

然后选使风险最小的整数 $`m`$ ，严格平局时取较小的 pilot。这样为每个 $`(N,b)`$ 得到一个 $`(m,w)`$ 调度，表 6 给出所选调度。

| $`N`$ | $`b=8`$ | $`b=16`$ | $`b=32`$ | $`b=64`$ |
|---|---|---|---|---|
| 19 | $`(6,0.718)`$ | $`(14,0.814)`$ | $`(27,0.764)`$ | $`(53,0.728)`$ |
| 30 | $`(6,0.726)`$ | $`(14,0.835)`$ | $`(29,0.869)`$ | $`(59,0.887)`$ |
| 86 | $`(6,0.685)`$ | $`(13,0.722)`$ | $`(27,0.740)`$ | $`(54,0.735)`$ |
| 93 | $`(6,0.710)`$ | $`(13,0.755)`$ | $`(27,0.771)`$ | $`(51,0.707)`$ |
| 100 | $`(6,0.702)`$ | $`(14,0.804)`$ | $`(28,0.797)`$ | $`(55,0.779)`$ |

表 6：Tuned EN 针对每个任务数与预算事后选出的 $`(m,w)`$ 。权重显示到小数点后三位，重放使用全精度值。

**IBN 的内层匹配先验设计。** 正的先验强度网格为

```math
\mathcal{A}=\lbrace0.01,0.02,\ldots,0.20,0.25,0.50,1.00\rbrace.
```

对每个 $`\alpha\in\mathcal{A}`$ ，内层设计把 $`p_{i}\overset{\mathrm{iid}}{\sim}\mathrm{Beta}(\alpha,\alpha)`$ ，此时 $`\overline{v}_{\alpha}=\mathbb{E}[p_{i}(1-p_{i})]=\alpha/[2(2\alpha+1)]`$ 。对每个 $`(\alpha,N,b,m)`$ （ $`m=1,\ldots,b-1`$ ）估计

```math
A_{\alpha,N,m}=\frac{N\overline{v}_{\alpha}}{m},\qquad B_{\alpha,N,b,m}=\mathbb{E}_{S\sim\pi_{\alpha}}\left[\sum_{i=1}^{N}\frac{\widetilde{v}_{i}^{\mathrm{IBN}}(S)}{L_{i}^{\mathrm{IBN}}(S;m,b)}\right].\qquad(20)
```

期望用 8 组独立重复、每组 8192 个先验预测面板来估计。Beta-Bernoulli 的 pilot 路径通过等价的 Pólya 瓮预测分布生成，从而同时对 $`\mathbf{p}`$ 与 $`S`$ 积分。在一组重复内，公共均匀随机数让不同 pilot 大小的路径嵌套，并在不同 $`\alpha`$ 之间复用。

与 HBN 一样，匹配先验的权重与风险有闭式：

```math
w_{\alpha,N,b,m}^{\mathrm{IBN}}=\frac{B_{\alpha,N,b,m}}{A_{\alpha,N,m}+B_{\alpha,N,b,m}},\qquad\mathcal{R}_{\alpha,N,b}^{\mathrm{IBN},*}(m)=\frac{b}{N\overline{v}_{\alpha}}\frac{A_{\alpha,N,m}B_{\alpha,N,b,m}}{A_{\alpha,N,m}+B_{\alpha,N,b,m}}.\qquad(21)
```

对每个 $`(\alpha,N,b)`$ ，选使风险最小的整数 $`m`$ （严格平局取较小的 $`m`$ ），并保留其闭式权重。

**IBN 的外层后见选择。** 随后把这 23 个匹配先验调度分别在每个保留 profile 上重放。对 profile $`j`$ 、预算 $`b`$ 与强度 $`\alpha`$ ，令 $`\widehat{r}_{j,b,\alpha}`$ 为对 8192 个独立 pilot 向量平均后的 Uniform 归一化方差。表中显示的 IBN 在每个预算上单独选：

```math
\alpha_{b}^{*}\in\arg\min_{\alpha\in\mathcal{A}}\widehat{r}_{b,\alpha},\qquad\widehat{r}_{b,\alpha}=\frac{1}{107}\sum_{j=1}^{107}\widehat{r}_{j,b,\alpha},\qquad(22)
```

严格平局取较小的 $`\alpha`$ 。选出的强度在 $`b=8,16,32,64`$ 上分别为 $`\alpha_{b}^{*}=0.13,0.13,0.12,0.11`$ ，这些就是表 1 所用的 IBN 设置。

### B.4 方差评估协议

设计与重放使用互不相同的确定性随机种子命名空间。对每个 benchmark-checkpoint 对、预算与候选策略，重放平均 8192 个独立 pilot 向量，然后按式 (9) 解析评估续采贡献，不模拟第二阶段的 Bernoulli 结果。EN 的候选 pilot 在设计时共享嵌套路径。在 IBN 重放中，同一 profile 与预算下所有 $`\alpha`$ 候选共享一条直到最大所选 pilot 的嵌套 Bernoulli 路径，以降低外层比较里的 Monte Carlo 噪声。分配平局按任务序号决定；EN 得分全零时续采用均匀分配。表 1 中全部 107 个保留 profile 权重相等。

### B.5 系统执行与成本核算

**冻结的工作负载与奖励协议。** 第 4.3 节的系统研究使用 107 个保留 profile、全部四个预算，以及表 5 的全精度事前 HBN 设计。为在相同统计分配下比较执行方案，作者耦合了它们的 pilot 奖励：由生成答案得到的奖励可能在不同运行间改变 pilot 与最终分配。以概率 $`\widehat{p}_{i}^{(K)}`$ 的 Bernoulli 奖励按逻辑请求 ID 固定，并在各执行策略间共享，只在真实生成完成之后才揭晓。这使 HBN-sync 与 HBN-async 拿到相同的 pilot 奖励与最终续采 ID，同时测量真实的生成时间，不含 benchmark 判分延迟。有用 FLOPs 的差异同时反映任务分配与随调度而变的回复长度。

**服务与计时。** 使用附录 B.1 的生成配置，每个 worker 有 8 个常驻的单 GPU 副本。公共路由器对每个副本最多允许 32 个未完成请求，总窗口为 256；它把符合条件的请求分给负载最轻的副本，并随着完成事件到来补充容量。

主计时器在初始派发之前启动，在所有正式选中的请求 ID 都已完成且奖励就绪时结束。依赖 pilot 的后验推断、整数分配和在线队列管理都计入。模型加载、预热、事前设计、静态求积设置与策略之间的重置不计。策略之间会排空未完成的工作并清除请求与缓存状态，同时保留已加载的模型。

**执行策略。** 执行策略遵循第 3.2 节与算法 2。HBN-async 在后台计算临时分配，从先验出发，并用最近可得的部分 pilot 快照更新；生成进行期间可以跳过中间快照。精确整数分配器采用阈值搜索，再做边际增益修正。

**取整等价 Uniform 的测量。** 对 428 个 profile-预算设置中的每一个，由未取整的 HBN 重放比值得出 $`b^{\downarrow}_{j,b}=\lfloor b/r_{j,b}\rfloor`$ 并全新执行一次 Uniform（包括整数预算没变的设置）。保留提示词、生成设置、8 个副本、并发上限、冻结的 Bernoulli 奖励协议与"结果就绪"的计时定义。每次执行恰好接受 $`N_{j}b^{\downarrow}_{j,b}`$ 个 rollout。表 4 中的时间增幅是 $`\sum_{j}T_{\mathrm{U},j}(b^{\downarrow}_{j,b})/\sum_{j}T_{\mathrm{U},j}(b)-1`$ ，分母用原始 Uniform 测量。

**Rollout 与 token 记账。** 在原预算下，每个策略恰好接受 $`Nb`$ 个 rollout。实际 rollout 数是被接受的 rollout 加上"完成后被丢弃"与"运行中被中止"的请求。表 2 的额外 rollout 百分比，是 HBN-async 实际数减去 Uniform 实际数后的总和，除以同一预算内 Uniform 实际数的总和。Uniform 的实际数与被接受数一致。每个运行中被中止的请求算作一次 rollout。对已完成的请求记录 prompt 与 completion 的 token 数；对被中止的请求记录取消前观察到的 prompt 与已生成 token；排队中被取消、没有观察到模型计算的请求对计算估计贡献为零。在 vLLM 报告首个输出之前取消，可能掩盖已执行的计算，因此被中止的计算与总浪费都只是可观察的下界。

**感知序列长度的 FLOP 代理。** 设 $`P_{r}`$ 与 $`C_{r}`$ 为请求 $`r`$ 的 prompt 长度与观测到的 completion 长度，记 $`Q_{r}=P_{r}+C_{r}`$ 。其成本估计为

```math
\widehat{F}_{r}=2\theta_{\mathrm{core}}Q_{r}+2\theta_{\mathrm{head}}C_{r}+2ad_{\mathrm{attn}}Q_{r}(Q_{r}+1).\qquad(23)
```

这里一次乘加算两次 FLOP； $`\theta_{\mathrm{core}}`$ 是存储的文本核心参数量，不含输入 embedding、输出头、视觉与多 token 预测模块； $`\theta_{\mathrm{head}}`$ 是输出投影的规模（权重共享时取 embedding 矩阵大小）； $`a`$ 是全注意力层数； $`d_{\mathrm{attn}}`$ 是 query 头数乘以头维度。这些数来自 checkpoint 权重与模型配置，系数见表 7。

| Checkpoint | $`\theta_{\mathrm{core}}/10^{9}`$ | $`\theta_{\mathrm{head}}/10^{9}`$ | $`a`$ | $`d_{\mathrm{attn}}`$ |
|---|---|---|---|---|
| Qwen2.5-3B | 2.774774 | 0.311165 | 36 | 2048 |
| Qwen2.5-7B | 6.525622 | 0.544997 | 28 | 3584 |
| Qwen2.5-32B | 31.206741 | 0.778568 | 64 | 5120 |
| Qwen3.5-4B | 3.570052 | 0.635699 | 8 | 4096 |
| Qwen3.5-9B | 6.919566 | 1.017119 | 8 | 4096 |
| Qwen3.5-27B | 24.353202 | 1.271398 | 16 | 6144 |

表 7：FLOP 代理的系数。参数量以十亿为单位显示并经四舍五入；注意力宽度不必等于模型隐藏维度。

第一项把文本核心的工作量近似为每 token 与参数量成正比，第二项计入输出投影，第三项近似序列上的因果 query-key 与 attention-value 运算。作者没有显式计入 GDN 递归状态更新，其对总 FLOPs 的估计贡献在所评估的 Qwen3.5 模型与预算上很小。这个解析代理近似的是模型计算量，而不是硬件执行成本。

对被接受的请求按式 (23) 求和得到 $`F^{\mathrm{useful}}`$ ；对"完成后被丢弃"的请求用其完整观测长度、对"运行中被中止"的请求用记录的部分长度求和，得到 $`F^{\mathrm{waste}}`$ 。表 2 中的有用与实际 FLOPs 增幅是同一预算下总成本之比。浪费 FLOPs 一列用 HBN-async 的浪费计算除以 Uniform 的有用 FLOPs（它等于 Uniform 的实际 FLOPs）。由于分母相同，有用计算增幅与浪费计算贡献相加就是实际计算增幅。相反，时间是在每个 profile-预算设置内按第 4.3 节的方式分别归一化，再在每个预算下对 107 个 profile 等权平均。残余开销是平均时间之比减一，等价于 $`\sum_{j}\widetilde{T}_{\text{HBN-async},j}/\sum_{j}T_{\mathrm{Uniform},j}-1`$ ，而不是该预算下各 profile 比值的均值，这样每个工作负载自己模型相关的参考时间都被保留了下来。

## 附录 C 补充实验结果

### C.1 各 profile 的方差收益与失效边界

这一节补充第 4.2 节，回答：HBN 的收益在多大范围内成立，又会在哪里吃亏？

**收益很普遍，仅有一个小的不利角落情形。** 图 1 显示平均收益并不是由少数几个 profile 带来的。要求 Monte Carlo 估计加 $`1.96`$ 个标准误仍低于 1，则 HBN 在 $`b=8,16,32,64`$ 上分别在 107/107、106/107、106/107、107/107 个 profile 上优于 Uniform。

![图 1：HBN 在 107 个 benchmark-checkpoint 任务概率 profile 上的 Uniform 归一化方差分布。点是单个 profile，箱体为四分位距与中位数，菱形为均值，虚线为 Uniform。](images/fig1_variance_distribution.png)

唯一出现不利结果的 profile 是 MATH-100 + Qwen3.5-4B：在 $`b=16`$ 与 $`b=32`$ 上，HBN 的平均方差比分别为 $`1.024`$ 与 $`1.004`$ （相对 Uniform）。这个 profile 高度集中在两端，100 道题中有 96 道落在 $`[0.2,0.8]`$ 之外。尽管它的整数 Oracle 比约为 $`0.774`$ ，说明有可观的分配空间，但短 pilot 难以可靠地对各题方差排序。HBN 仍会按这些带噪声的后验差异重新分配，由此产生的错配反而会损害表现。即便在最差情形下，HBN 也至多比 Uniform 差 $`2.4\%`$ 。所以观察到的方差收益是广泛的，但不是对每个 profile 的保证：仅有分配空间并不足以保证有限的 pilot 能够利用它。附录 C.2 给出了 AIME24 + Qwen3.5-4B 的补充案例。

### C.2 Profile 案例：AIME24 + Qwen3.5-4B

这里把 AIME24 + Qwen3.5-4B 作为一个异质的任务概率 profile 来研究。在它的 30 道题中， $`33.3\%`$ 满足 $`\widehat{p}_{i}^{(K)}\lt 0.2`$ ， $`36.7\%`$ 满足 $`\widehat{p}_{i}^{(K)}>0.8`$ ，另有四道题落在经验端点上。

![图 2：联合设计的 HBN 策略下的 AIME24-Qwen3.5-4B。四个面板依次为 (a) 经验任务概率分布，(b) 正态参考半宽，(c) 解析的固定 profile 方差比，(d) $`b=32`$ 时来自 200,000 次精确 Bernoulli 重复的抽样密度。 $`b=32`$ 时 HBN 使用事前承诺的 $`(m,w)=(10,0.286)`$ ；Oracle 是全信息整数 Neyman 分配。](images/fig2_aime24_qwen35_4b.png)

对这个 profile，HBN 的方差比从 $`b=8`$ 的 $`0.937`$ 降到 $`b=64`$ 的 $`0.801`$ ，而 Oracle 比几乎持平，在 $`0.655`$ 到 $`0.644`$ 之间。在 $`b=32`$ 时，HBN 为 $`0.842`$ ，Uniform 为 1，Oracle 为 $`0.646`$ 。图 2(d) 证实三种估计量都以真值为中心，在固定权重估计量下 HBN 比 Uniform 更窄。

### C.3 一个顺序式后验采样基线

**动机与改造。** 受 TS-Neyman（Morikawa et al., 2026）启发，作者为与 HBN 相同的固定 profile Bernoulli 估计问题构造了一个顺序式后验采样基线。TS-Neyman 用后验采样得到的边际方差下降指标来分配每一次新观测。作者保留这一原则，但把观测模型和目标权重改成适合本文设定的形式，所得基线称为 Bernoulli TS-Neyman。

原方法使用正态工作模型与各层方差的逆 $`\chi^{2}`$ 后验。这里结果是二值的，所以改用对各题成功概率的独立 $`\mathrm{Beta}(\alpha,\alpha)`$ 工作先验。Beta-Bernoulli 共轭给出每题采样方差 $`\widetilde{p}_{i}(1-\widetilde{p}_{i})`$ 的后验样本。每道题是一个等权的层，新的独立 Bernoulli 观测像主重放那样从固定 profile 抽取。

**顺序分配与估计量。** 先对每题收集 $`m_{0}`$ 个观测，并把全部 $`Nm_{0}`$ 个观测计入总预算 $`Nb`$ 。总共观测 $`t`$ 次之后，令 $`n_{i}(t)`$ 与 $`S_{i}(t)`$ 为第 $`i`$ 题的观测数与成功数。每一步在各题之间独立地抽取

```math
\widetilde{p}_{i}(t)\sim\mathrm{Beta}(\alpha+S_{i}(t),\alpha+n_{i}(t)-S_{i}(t)),
```

并选择

```math
i_{t+1}\in\arg\max_{i}\frac{\widetilde{p}_{i}(t)(1-\widetilde{p}_{i}(t))}{n_{i}(t)(n_{i}(t)+1)}.\qquad(24)
```

公共的目标权重因子 $`N^{-2}`$ 在指标中被约掉。严格平局按任务序号打破，对被选中的题观测一个新结果，更新其后验，重复直到 $`t=Nb`$ 。最终估计为 $`\widehat{\mu}_{\mathrm{TS}}=N^{-1}\sum_{i}S_{i}(Nb)/n_{i}(Nb)`$ ，包含初始观测。由于结果也会影响之后的样本数，该估计量在有限预算下不一定无偏，所以评估的是均方误差（MSE），而不只是方差。

**对齐的重放与后见搜索。** 使用与第 4.2 节相同的 107 个固定 profile 与预算 $`b\in\lbrace 8,16,32,64\rbrace `$ 。对每个 profile 与候选，模拟 8192 条完整自适应轨迹，在可行时记录轨迹上的四个预算点。HBN 解析地评估续采方差，而 TS 需要模拟交错的分配与观测序列。在每个 profile 内，TS 的各候选使用公共随机数。

搜索 $`\alpha\in\lbrace 0.01,0.02,\ldots,0.20,0.25,0.50,1.00\rbrace `$ （与 IBN 的正先验网格一致），并联合搜索 $`m_{0}\in\lbrace 2,5,10\rbrace `$ （TS-Neyman 论文所考察的热启动取值）。在 $`b=8`$ 时 $`m_{0}=10`$ 不可行，被排除。对每个 profile $`j`$ ，用其解析 Uniform MSE $`V_{\mathrm{U},j}(b)=\sum_{i}p_{ji}(1-p_{ji})/(N_{j}^{2}b)`$ 去归一化经验 MSE，并对 107 个 profile 等权平均。每个预算上，后见包络选出使这一平均最小的统一 $`(\alpha,m_{0})`$ 。HBN 的参考方差等于其 MSE（因为估计量无偏）。选择与报告用的是同一批重放，因此 TS 包络可能因 Monte Carlo 选择噪声而偏乐观。

**结果。** 表 8 报告了遍历全部 23 个先验强度与可行热启动的搜索结果。在 TS 享有后见选择的前提下，HBN 在全部四个预算上的平均 Uniform 归一化 MSE 仍更低，差距为 0.79 到 1.97 个百分点。选出的先验强度很小（ $`\alpha=0.04`$ 到 $`0.07`$ ），偏好端点集中的任务概率。

这一等 rollout 数的比较没有计入 TS 的顺序反馈开销。被评估的 TS 策略中，每次分配决策依赖于前一次观测，当奖励只有在 rollout 完成之后才可得时，这限制了并发生成。HBN 则把这种依赖集中在 pilot 边界，使投机式预分配能让生成与反馈收集重叠。批量或异步的 TS 可以放松这种顺序依赖，但那会改变这里评估的策略。

| $`b`$ | $`\alpha`$ | $`m_{0}`$ | TS-Neyman | HBN | $`\Delta`$ (pp) |
|---|---|---|---|---|---|
| 8 | 0.07 | 5 | 88.60% | 87.25% | 1.35 |
| 16 | 0.06 | 2 | 82.09% | 80.12% | 1.97 |
| 32 | 0.06 | 2 | 74.72% | 73.03% | 1.69 |
| 64 | 0.04 | 10 | 67.22% | 66.44% | 0.79 |

表 8：Bernoulli TS-Neyman 后见包络与 HBN 的对比。MSE 为 107 个 profile 上的平均 Uniform 归一化 MSE（越低越好）。每个预算选一个统一的 $`(\alpha,m_{0})`$ ； $`\Delta`$ 为 TS 减 HBN，单位为百分点。

## 附录 D 相关工作

**分配与自适应采样。** 神谕分配 $`n_{i}\propto\sigma_{i}`$ 就是 Neyman 分配（Neyman, 1992），而不等概率抽样下的逆概率估计可追溯到 Horvitz 和 Thompson（1952）。基于初步方差估计的可行两阶段 Neyman 设计同样是经典做法：Sukhatme 与 Tang（1975）用固定的初步样本在比例分配与估计的 Neyman 分配之间择优，Cai 与 Rafi（2024）则表明，小而固定的 pilot 带来的分配噪声可能使插值（plug-in）Neyman 分配不如均衡分配。

许多近期的未知方差方法转而在线更新分配。现代主动测量构造无偏的逐轮估计（Hamilton et al., 2025）；TS-Neyman 用后验采样的边际方差下降做顺序分层模型评估，并报告了插值规则在稀疏 pilot 下的严重失效（Morikawa et al., 2026）。若干相近的分析强调的是大预算下的最终行为：Cai 与 Rafi（2024）固定 pilot，让主波趋于无穷；TS-Neyman 证明了随顺序预算增大而收敛到 Neyman 目标并渐近最优；EST-IVWE 在总预算意义下达到神谕速率，仅差低阶项（Lee et al., 2026）。这些结果与本文的操作性目标互补：每题 $`b=8`$ 到 $`64`$ 次目标模型 rollout，此时短 pilot 只能提供有限的题目级证据。在线策略可随反馈到达而自适应，但其并行执行必须处理延迟反馈与在途请求。本文的两阶段设计在一个完整 pilot 之后就固定续采分配，把屏障之前的执行留给投机。

**重复的随机 LLM 评测。** ReliableEval 把保持提示语义的扰动视为评测随机性的来源，并用矩方法分析需要多少次重复才能得到稳定结论（Lior et al., 2025）。更直接相关的是 Saha et al.（2026）与 Lee et al.（2026），他们研究针对 LLM-as-a-judge 打分向量的分配，而本文是从目标模型的 rollout 估计一个固定 benchmark 的均值。Saha et al. 为单个 judge 最小化最差坐标（ $`\ell_{\infty}`$ ）误差，得到神谕分配 $`n_{i}\propto\sigma_{i}^{2}`$ ；其未知方差方法 ROBIN-HOOD 先做均匀热身，再逐轮用方差的置信上界来分配。Lee et al. 把向量问题扩展到多 judge、成本异质与一般的 $`\ell_{p}`$ 误差；在单个等成本 judge 且 $`p=2`$ 时，其神谕退化为 Neyman 分配 $`n_{i}\propto\sigma_{i}`$ 。本文设定则以低预算 Bernoulli rollout 估计固定 benchmark 的均值，并对 pilot 证据做跨题的层次汇总。

**主动与代理辅助的模型评测。** Active Testing 与 Active Surrogate Estimators 通过挑选要标注的样本并修正由此产生的自适应样本来降低标注成本（Kossen et al., 2021；Kossen et al., 2022）。Factorized Active Querying 用历史上的"模型-问题"因子选出问题子集，并用增广的逆概率估计量在统计保证下恢复固定题库的准确率（Wu et al., 2026）。Approximate Neyman Allocation 借助代理语义熵对有限输入池分层，并按代理 Neyman 权重在各层分配目标标签（Liu et al., 2026）；代理生成不计入所报告的目标标签预算，也没有可回收的、需要付费的目标 pilot。MultiPPI 则在昂贵测量与多个更便宜且相关的自动评分器或代理之间分配预算（Cowen-Breen et al., 2026）。tinyBenchmarks 与 Efficient Benchmarking 一类的 benchmark 压缩方法缩小被评测的题集本身，或采用由粗到细的评测（Polo et al., 2024；Perlitz et al., 2024）。这些方法改变的是查询哪些题目或测量来源；本文则保留固定估计目标里的每一道题，只改变每题对目标模型的重复次数。

**自适应推理与训练算力。** 相邻的一类工作把重复生成视为用来改进模型输出的算力，而不是估计模型性能的手段。Strategic Scaling 把跨查询的测试时分配写成 bandit 问题，在固定生成预算下最大化最终答对的查询比例（Zuo and Zhu, 2026）。在训练侧，VIGOR 逐步把 RLVR 的 rollout 分配给组内奖励方差高的样本，因为这种方差决定训练信号的强弱（Jiang et al., 2026）。这些方法与本文都利用了"额外 rollout 的回报不均匀"这一点，但它们的目标是答案质量或学习进度，本文的目标则是无偏的固定 benchmark 均值的精度。
