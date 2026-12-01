# 中文翻译：Beyond Accuracy: How Quantization Affects Coding Agents（超越准确率：量化如何影响编程智能体）

> 本文为 arXiv:2611.02368 的中文翻译，原文遵循 CC BY 4.0 许可。
> 原文链接：https://arxiv.org/abs/2611.02368
> 作者：Areej Mehboob（Traversaal AI）、Muhammad Ali Shafique（Kansas State University）、Muhammad Usman Qadeer（Traversaal AI）、Hamza Farooq（Traversaal AI）
> 发表于 SLMs for Agentic Systems 研讨会，巴黎，2026。

## 摘要

智能体越来越多地被用于编程任务，但大语言模型（LLM）的推理成本限制了它们的运行场景。量化可以缩小模型体积，但其对"会执行并修改程序"的编程智能体的影响仍缺乏研究。我们在 OJBench 编程题上，对 Qwen2.5-Coder-Instruct（7B、14B、32B）和 Devstral-Small-2507（24B），比较了 BF16 与 4 比特 AWQ、GPTQ，共跑三个随机种子。我们没有在任何一个编程智能体上检测到统计显著的准确率损失。然而，最终准确率可能掩盖了显著的行为变化：AWQ 使 Qwen-7B 的一次性（one-shot）解题数从 17 降到 0，同时基于循环的解题数从 10 升到 25。Qwen-32B 的所有成功解答都用到了工具，而 Devstral 很少发出有效的执行器调用。失败模式同样不同：Qwen-32B 产生的编译错误远多于较小的 Qwen 模型，且量化后略有上升；而 Devstral 的失败则显著地从运行时错误转向错误答案和超时。这些发现表明，评估编程智能体的量化鲁棒性，除了最终准确率之外，还应考察解题轨迹、工具使用和失败模式。

## 1 引言

大语言模型（Jaech et al., 2024; Team et al., 2025）越来越多地被用于智能体式编程系统，这类系统超越了单次文本生成。这些智能体可以调用执行工具、检查程序输出，并经过多步修改自己的解答（Hong et al., 2025; Guo et al., 2024; Lai et al., 2023; Chen et al., 2024）。这种交互改变了编程能力的评估方式：一个最初产生错误程序的模型，在获得执行反馈后仍可能得到正确解答。OJBench（Wang et al., 2025）等近期基准为研究这种行为提供了具有挑战性的环境。OJBench 包含竞赛级编程题，相比典型的面试风格基准，更强调推理和代码正确性。

要高效部署这些智能体仍然具有挑战，因为反复的 LLM 推理和工具交互会增加计算和内存成本。量化是降低这些成本的常用手段（Frantar et al., 2023; Xiao et al., 2023; Liu et al., 2024）。尤其是 AWQ 和 GPTQ 这类仅权重量化方法，可以在保留高精度激活的同时大幅降低模型存储。然而，推理性能可能对低比特量化敏感，特别是在困难任务上，微小扰动就可能影响多步生成（Liu et al., 2025）。现有研究大多基于单次模型输出来评估这一影响。编程智能体则是另一种情形，因为量化不仅可能影响生成的程序，还会影响工具调用、迭代修改以及最终的失败模式。

这一区别引出一个重要问题：相近的最终准确率是否意味着量化后的编程智能体与其全精度版本行为相似？我们的结果表明并非如此。量化可以保持最终准确率，却改变解题轨迹、工具使用模式和终端失败模式。如果只用最终得分评估编程智能体，这些效应就被隐藏了。据我们所知，本文是首个针对执行反馈编程智能体中 4 比特仅权重量化的实证研究。我们评估了 Qwen2.5-Coder-Instruct（Hui et al., 2024）7B、14B、32B 三个规模的 BF16、AWQ 和 GPTQ 版本，以及 Devstral-Small-2507（Mistral AI, 2025）。所有模型均使用 vLLM，配合 OpenAI 兼容的工具模式和一个 Python 执行工具，在 OJBench 上用三个随机种子评估。我们研究三个研究问题：

RQ1：端到端的编程智能体性能对 4 比特量化的鲁棒性如何？

RQ2：端到端准确率是否掩盖了编程智能体解题轨迹的变化？

RQ3：量化是否不仅改变了智能体失败的频率，还改变了失败的方式？

**表 1：** Qwen-2.5-Coder 与 Devstral-Small-2507 智能体（vLLM，OpenAI 兼容工具模式）在 OJBench 上的表现，以 3 个种子的 均值±标准差 给出。较深的底色标记每个模型家族中整体准确率最佳者，较浅的标记次佳者。整体准确率基于 Easy 和 Medium 两个划分（115 道题）；Hard 划分因所有模型得分均为 0% 而被排除。

| 模型 | 精度 | Easy (%) | Medium (%) | Overall (%) |
|---|---|---|---|---|
| Qwen-2.5-Coder-7B | BF16 | 21.29±1.6 | 1.69±0.7 | 7.83±0.9 |
| | AWQ | 20.37±1.6 | 1.27±0.0 | 7.25±0.5 |
| | GPTQ | 18.52±3.2 | 1.27±0.0 | 6.67±1.0 |
| Qwen-2.5-Coder-14B | BF16 | 30.56±2.8 | 2.53±1.3 | 11.30±0.0 |
| | AWQ | 26.85±1.6 | 1.27±0.0 | 9.28±0.5 |
| | GPTQ | 26.85±8.9 | 2.11±0.7 | 9.86±2.7 |
| Qwen-2.5-Coder-32B | BF16 | 32.41±1.6 | 5.48±3.2 | 13.91±2.3 |
| | AWQ | 25.93±5.8 | 3.80±0.0 | 10.72±1.8 |
| | GPTQ | 30.56±0.0 | 2.11±0.7 | 11.01±0.5 |
| Devstral-Small-2507 | BF16 | 11.11±2.8 | 1.69±0.7 | 4.64±1.3 |
| | AWQ | 15.74±8.5 | 1.69±0.7 | 6.09±2.6 |
| | GPTQ | 13.89±2.8 | 1.69±0.7 | 5.51±1.3 |

## 2 相关工作

近期关于编程智能体的工作，通过引入程序执行与迭代修改，把单次代码生成加以扩展。自我调试（self-debugging）方面的研究表明，LLM 能够利用执行反馈来识别并修正生成程序中的错误（Chen et al., 2024）。现有评估涵盖：通过 DSBC 评估真实数据科学任务（Kadiyala et al., 2025），自动程序修复（Puvvadi et al., 2025），AppWorld 这类交互式应用环境（Trivedi et al., 2024），通过 SWE-PolyBench 评估多语言仓库级任务（Rashid et al., 2025），以及通过 OJBench 评估竞赛级编程（Wang et al., 2025）。

AWQ（Lin et al., 2024）和 GPTQ（Frantar et al., 2023）是广泛使用的 4 比特仅权重量化方法。以往的单次生成研究表明，量化通常能保持推理性能，不过较小的模型和较难的任务退化更大（Liu et al., 2025）。然而，这些研究没有考察量化如何影响能够执行并修改自身输出的编程智能体。我们通过提出以下问题来填补这一空白：执行循环是否能吸收量化引入的误差？当智能体可以运行自己的代码时，单次生成设定下观察到的"规模—鲁棒性"顺序是否仍然成立？

## 3 实验设置

本节描述在基于执行的智能体工作流中，评估 BF16 与 AWQ/GPTQ 4 比特量化模型在竞赛编程任务上表现所用的设置。

### 3.1 数据集：OJBench

我们在 OJBench（Wang et al., 2025）上评估。该基准包含 232 道竞赛级题目，来自中国国家信息学奥林匹克（NOI）和国际大学生程序设计竞赛（ICPC）。OJBench 支持 Python 和 C++ 两种语言的解答；我们只使用 Python，因此所有解答都以 Python 编写、执行和评判。我们使用全部 115 道 Easy 和 Medium 题目，因为所有模型—精度配置在 Hard 上得分均为 0%。三个种子的评估使每个配置有 345 个"题目—种子"观测。

### 3.2 评估设置

**模型与量化。** 我们评估 7B、14B、32B 的 Qwen2.5-Coder-Instruct（Hui et al., 2024），这些规模涵盖了模型大小可能与量化相互作用的范围；另外还有面向智能体的 24B 模型 Devstral-Small-2507（Mistral AI, 2025）作为跨家族对比。每个模型分别以 BF16 运行，以及通过 llmcompressor（AI and vLLM Project, 2024）用 AWQ（Lin et al., 2024）和 GPTQ（Frantar et al., 2023）生成 W4A16 变体（256 条校准样本，最大序列长度 1,024）。

**智能体框架。** 每个模型用 vLLM 部署，在多轮执行反馈循环中使用 OpenAI 兼容的工具模式，工具调用从生成文本中解析。智能体只有一个工具 python_executor(code, stdin)。它编写代码，在题目样例上测试，读取反馈并修改，每道题最多进行五次工具调用。所有运行均使用核采样（温度 $`0.6`$ ，top-$`p`$ 为 $`0.9`$ ）、 $`32{,}768`$ token 的上下文以及三个种子。完整的提示词和循环见附录 A.3 与 A.4。

**评估指标。** 准确率是最终程序通过所有官方 OJBench 测试用例的比例。每次失败的尝试被归入一个终端类别：Invalid Return（IR；运行时异常）、Wrong Answer（WA）、Time Limit Exceeded（TLE）、Compilation Error（CE）或 Memory Limit Exceeded（MLE）。我们还记录每题的工具调用次数，区分一次性解题（无工具调用）与基于循环的解题（至少一轮执行）。由于每种精度都在相同的题目和种子上评估，结果是配对的；我们对 345 个配对观测使用精确双侧 McNemar 检验，其中 $`b`$ 和 $`c`$ 分别是仅由前一种精度解出、仅由后一种精度解出的不一致对，显著性阈值为 $`p\lt 0.05`$ 。对于行为指标，我们对解题路径和工具使用率使用 Fisher 精确检验，对失败分布使用卡方检验。由于每项分析涉及八组 BF16 与量化模型的比较，我们还报告 Holm 校正后的 $`p`$ 值。由于同一题目的三个种子存在相关性，我们另外把每道题目视为一个单元：报告基于 115 道题目的聚类 bootstrap 得到的 95% 置信区间（20,000 次重采样，同一题的三个种子一起保留），以及在每道题内部交换精度标签的置换检验所得的 $`p`$ 值。

![图 1：各智能体在 BF16、AWQ、GPTQ 下的失败类别分布。类别：IR（Invalid Return）、WA（Wrong Answer）、TLE（Time Limit Exceeded）、CE（Compilation Error）、MLE（Memory Limit Exceeded）。计数为 Easy+Medium 划分（115 道题、3 个种子）上的每种子平均值。子图：(a) Qwen-2.5-Coder-7B，(b) Qwen-2.5-Coder-14B，(c) Qwen-2.5-Coder-32B，(d) Devstral-Small-2507。](images/fig1_failure_dist.png)

## 4 实证发现

我们研究仅权重量化如何影响执行反馈智能体在 OJBench 上的 Python 编程表现，涉及 BF16、AWQ 和 GPTQ 三种 4 比特精度。表 1 给出准确率，图 1 给出失败模式分布，附录 A.2 给出配对检验和工具使用统计。

### RQ1：端到端的编程智能体性能对 4 比特量化的鲁棒性如何？

我们评估把 BF16 权重替换为 W4A16 的 AWQ 或 GPTQ 是否会改变执行反馈智能体的最终编程准确率。我们比较了 Qwen-2.5-Coder 各规模和 Devstral-Small-2507 的准确率，并配合表 3 中的配对统计检验。这可以确定：在完整的智能体执行过程之后，量化引入的扰动是否仍然可见，以及这种效应在不同量化方法和模型配置之间是否一致。由于我们进行了八组 BF16 对量化模型的比较，因此采用 Holm 校正；又由于同一题目的三个种子相关，我们也以每道题为一个单元重复了分析。在两种分析下，都没有任何比较显示出统计显著的准确率损失。Qwen-32B 的下降最大，两种量化器下都约为 3 个点，但校正后（AWQ 的 $`p_{\mathrm{Holm}}=0.21`$ ）或在题目层面（ $`p=0.051`$ ）都未达到显著。

**发现：** 量化对所有智能体的最终准确率影响有限。Qwen-2.5-Coder-32B 的下降最大，但未达到统计显著。

### RQ2：端到端准确率是否掩盖了编程智能体解题轨迹的变化？

我们分析成功的轨迹，包括一次性解题数、执行循环解题数、工具使用率和平均执行器调用次数（表 4 和表 5）。跨精度来看，Qwen-7B 表现出最明显的行为转变：一次性解题数从 BF16 下的 17 降到 AWQ 下的 0 和 GPTQ 下的 3（AWQ：17 $`\rightarrow`$ 0；GPTQ：17 $`\rightarrow`$ 3），而基于循环的解题数从 BF16 下的 10 升至 AWQ 下的 25 和 GPTQ 下的 20（AWQ：10 $`\rightarrow`$ 25；GPTQ：10 $`\rightarrow`$ 20）。把每道题视为一个单元时，这一转变依然显著，并且在两种精度都解出的题目上也成立。Devstral 则朝相反方向变化，有效工具使用率从 BF16 下的 8.7% 降到 GPTQ 下的 1.2%（GPTQ：8.7% $`\rightarrow`$ 1.2%），此时全部 19 个成功解答都是一次性的。Qwen 模型的畸形工具调用很少见，但 Devstral 的大多数工具调用不符合工具模式，这使其记录到的工具使用率偏低；量化仍然降低了它尝试使用工具的频率（AWQ：42.0% $`\rightarrow`$ 27.0%；GPTQ：42.0% $`\rightarrow`$ 21.4%）。Qwen 各模型在 BF16 下彼此也不同：Qwen-32B 在 71.3% 的题目上使用工具，且没有一次性解题；而 Qwen-14B 在 31.6% 的题目上使用工具，其 21 个一次性解题与 18 个循环解题接近均衡。这些结果既显示了模型特有的解题策略，也显示了量化下行为稳定性的不同水平。

**发现：** 各模型表现出不同的工具使用机制，但量化并不会均匀地保持这些机制。Qwen-32B 仍依赖循环，Qwen-14B 保持相对均衡，Qwen-7B 转向基于循环的解题，而 Devstral 在 GPTQ 下几乎完全变成一次性解题。

### RQ3：量化是否不仅改变了智能体失败的频率，还改变了失败的方式？

我们比较不同精度设置下的终端失败类别（IR / WA / TLE / CE / MLE），并使用带 Holm 校正的卡方检验，检验各失败分布是否与 BF16 不同（表 2）。对 Qwen-7B，AWQ 使失败略微偏离 Wrong Answer、偏向 Invalid Return（WA： $`65.0\rightarrow 59.7`$ ；IR： $`21.7\rightarrow 29.0`$ ，均为每种子平均）。这表明即使最终准确率变化不大，量化也可能改变终端失败的类型。对更大的模型，模式有所不同。Qwen-32B 的编译错误明显多于较小的 Qwen 模型，且 CE 在量化下略有上升。Devstral 则呈现另一种模式：量化后 Invalid Return 减少，但 Wrong Answer 和 Time Limit Exceeded 增多。这是最明显的变化，且在两种量化器下均统计显著。

**发现：** 量化会以因模型而异的方式重塑失败分布，而不是产生某种统一的失败模式。

## 5 结论

我们在 OJBench 上评估了执行反馈编程智能体中的 4 比特仅权重量化，在 Qwen2.5-Coder（7B、14B、32B）和 Devstral-Small-2507 上比较了 BF16、AWQ 和 GPTQ。量化使检查点存储减少约 $`3.4\times`$ ，并且在多重比较校正后，对任何智能体都没有造成统计显著的准确率损失，尽管 Qwen-32B 表现出一致的名义下降。更重要的是，相近的最终准确率可能隐藏巨大的行为变化：Qwen-7B 在量化后从一次性解题强烈转向基于循环的解题，而 Qwen-32B 仍然完全依赖循环。量化还以因模型而异的方式改变终端失败分布。这些结果表明，应当通过准确率、解题轨迹、工具使用和失败模式来评估量化后的编程智能体，而不能仅看最终准确率。

**局限与未来工作。** 我们的研究只涉及一个竞赛级基准、一种执行反馈脚手架和 W4A16 量化，且解题语言为 Python。由于 OJBench 难度较高，绝对解题数不多，因此我们强调在题目层面成立的效应。把这一分析扩展到其他基准、语言和比特宽度，以及延迟和内存等端到端效率指标，是自然的下一步。在这些限制之内，4 比特量化对于执行反馈编程智能体看起来是可行的，但其可靠性应当放在完整的智能体工作流中评估。

## 致谢

作者使用 Claude Opus 5.5 辅助语言和格式处理。所有内容均经作者审阅，作者对最终稿件负责。

## 参考文献

以下为原文参考文献（保留英文）。

- AI and vLLM Project (2024). LLM Compressor.
- Chen et al. (2024). X. Chen, M. Lin, N. Schärli, D. Zhou. Teaching large language models to self-debug. ICLR.
- Frantar et al. (2023). E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. GPTQ: accurate post-training quantization for generative pre-trained transformers. arXiv:2210.17323.
- Guo et al. (2024). S. Guo et al. DS-Agent: automated data science by empowering large language models with case-based reasoning. arXiv:2402.17453.
- Hong et al. (2025). S. Hong et al. Data Interpreter: an LLM agent for data science. Findings of ACL 2025, pp. 19796–19821.
- Hui et al. (2024). B. Hui et al. Qwen2.5-Coder technical report. arXiv:2409.12186.
- Jaech et al. (2024). A. Jaech et al. OpenAI o1 system card. arXiv:2412.16720.
- Kadiyala et al. (2025). R. M. R. Kadiyala et al. DSBC: data science task benchmarking with context engineering. arXiv:2507.23336.
- Lai et al. (2023). Y. Lai et al. DS-1000: a natural and reliable benchmark for data science code generation. ICML, pp. 18319–18345.
- Lin et al. (2024). J. Lin et al. AWQ: activation-aware weight quantization for LLM compression and acceleration. arXiv:2306.00978.
- Liu et al. (2024). R. Liu et al. IntactKV: improving large language model quantization by keeping pivot tokens intact. arXiv:2403.01241.
- Liu et al. (2025). R. Liu et al. Quantization hurts reasoning? an empirical study on quantized reasoning models. arXiv:2504.04823.
- Mistral AI (2025). Upgrading agentic coding capabilities with the new Devstral models. https://mistral.ai/news/devstral-2507/
- Puvvadi et al. (2025). M. Puvvadi et al. Coding agents: a comprehensive survey of automated bug fixing systems and benchmarks. IEEE CSNT 2025, pp. 680–686.
- Rashid et al. (2025). M. S. Rashid et al. SWE-PolyBench: a multi-language benchmark for repository level evaluation of coding agents. arXiv:2504.08703.
- Team et al. (2025). K. Team et al. Kimi k1.5: scaling reinforcement learning with LLMs. arXiv:2501.12599.
- Trivedi et al. (2024). H. Trivedi et al. AppWorld: a controllable world of apps and people for benchmarking interactive coding agents. arXiv:2407.18901.
- Wang et al. (2025). Z. Wang et al. OJBench: a competition level code benchmark for large language models. arXiv:2506.16395.
- Xiao et al. (2023). G. Xiao et al. SmoothQuant: accurate and efficient post-training quantization for large language models. ICML, pp. 38087–38099.

## 附录 A

### A.1 错误分析

**表 2：** 智能体提交中失败类型的分布。IR：Invalid Return，WA：Wrong Answer，TLE：Time Limit Exceeded，CE：Compilation Error，MLE：Memory Limit Exceeded。计数为 Easy+Medium 划分（115 道题、3 个种子）上的每种子平均值。 $`p`$ 是检验失败分布是否与 BF16 不同的卡方检验，基于三个种子的总数计算；MLE 因计数极小而不参与检验。 $`p_{\mathrm{Holm}}`$ 为对八组比较做 Holm 校正后的值。

| 模型 | 精度 | IR | WA | TLE | CE | MLE | $`p`$ | $`p_{\mathrm{Holm}}`$ |
|---|---|---|---|---|---|---|---|---|
| Qwen-2.5-Coder-7B | BF16 | 21.7 | 65.0 | 17.0 | 1.3 | 0.7 | – | – |
| | AWQ | 29.0 | 59.7 | 15.0 | 2.3 | 0.7 | 0.17 | 0.84 |
| | GPTQ | 23.3 | 66.0 | 15.0 | 2.0 | 1.0 | 0.81 | 1.00 |
| Qwen-2.5-Coder-14B | BF16 | 15.3 | 66.3 | 18.0 | 2.0 | 0.3 | – | – |
| | AWQ | 13.0 | 69.0 | 17.0 | 4.3 | 1.0 | 0.34 | 1.00 |
| | GPTQ | 21.0 | 61.3 | 18.7 | 2.0 | 0.7 | 0.35 | 1.00 |
| Qwen-2.5-Coder-32B | BF16 | 6.7 | 63.7 | 15.0 | 13.3 | 0.3 | – | – |
| | AWQ | 7.7 | 66.7 | 10.7 | 17.7 | 0.0 | 0.24 | 0.97 |
| | GPTQ | 5.7 | 58.7 | 16.7 | 20.7 | 0.7 | 0.13 | 0.75 |
| Devstral-Small-2507 | BF16 | 53.3 | 44.7 | 7.0 | 4.7 | 0.0 | – | – |
| | AWQ | 37.3 | 51.0 | 10.0 | 9.0 | 0.7 | 0.002 | 0.011 |
| | GPTQ | 39.3 | 51.7 | 14.3 | 3.3 | 0.0 | 0.001 | 0.009 |

### A.2 统计检验与解题路径

**表 3：** BF16 与量化模型之间的精确双侧 McNemar 检验，基于配对的逐题结果（同一题目、同一种子；每组比较 345 对）。 $`b`$ = 仅 BF16 解出的题目数； $`c`$ = 仅量化模型解出的题目数。 $`p_{\mathrm{Holm}}`$ 为对八组比较做 Holm 校正后的值。32B/AWQ 的比较在校正前显著（ $`p=0.027`$ ，加粗），校正后不显著；校正后没有任何比较显著。最后三列把每道题视为一个单元： $`\Delta`$ 为 BF16 减去量化模型的准确率（百分点），95% 置信区间来自对 115 道题的聚类 bootstrap， $`p_{\mathrm{prob}}`$ 来自题内置换检验。题目层面的分析得出相同结论：在 $`\alpha=0.05`$ 下没有任何比较显著，不过 32B/AWQ 的结果处于边缘（其置信区间刚好不含零， $`p=0.051`$ ）。

| 模型 | 方案 | $`b`$ | $`c`$ | $`p`$ | $`p_{\mathrm{Holm}}`$ | $`\Delta`$ | 95% CI | $`p_{\mathrm{prob}}`$ |
|---|---|---|---|---|---|---|---|---|
| Qwen-2.5-Coder-7B | AWQ | 8 | 6 | 0.79 | 1.00 | 0.58 | [−1.74, 3.19] | 0.82 |
| | GPTQ | 8 | 4 | 0.39 | 1.00 | 1.16 | [−0.87, 3.19] | 0.42 |
| Qwen-2.5-Coder-14B | AWQ | 9 | 2 | 0.065 | 0.46 | 2.03 | [0.00, 4.06] | 0.094 |
| | GPTQ | 9 | 4 | 0.27 | 1.00 | 1.45 | [−0.58, 3.48] | 0.27 |
| Qwen-2.5-Coder-32B | AWQ | 16 | 5 | **0.027** | 0.21 | 3.19 | [0.58, 6.09] | 0.051 |
| | GPTQ | 18 | 8 | 0.076 | 0.46 | 2.90 | [−0.29, 6.38] | 0.13 |
| Devstral-Small-2507 | AWQ | 7 | 12 | 0.36 | 1.00 | −1.45 | [−3.48, 0.58] | 0.27 |
| | GPTQ | 8 | 11 | 0.65 | 1.00 | −0.87 | [−3.48, 1.45] | 0.65 |

（表头分组：前五列"配对（345 对）"，后三列"题目层面（115 道题）"。）

**表 4：** 各智能体的工具使用与解题路径，为 3 个种子的总计（345 次尝试）。"Used tool"（使用工具）指至少有一次有效执行器调用的题目占比。"Tried tool"（尝试工具）还包括模型发出了不符合所提供工具模式的工具调用的尝试（例如 JSON 损坏，或把工具写成代码里的 Python 函数）。"Malformed"（畸形）指所有工具调用中不符合模式的占比（种子均值）。 $`\dagger`$ 标记在 Holm 校正后与 BF16 显著不同的"尝试工具"比率。"One-shot"（一次性）解题使用零次工具调用；"loop"（循环）解题则经过了至少一轮"执行—检查"。

| 模型 | 精度 | Used tool (%) | Tried tool (%) | Malformed (%) | Mean calls | One-shot solves | Loop solves |
|---|---|---|---|---|---|---|---|
| Qwen-2.5-Coder-7B | BF16 | 66.7 | 70.1 | 3.8 | 2.26 | 17 | 10 |
| | AWQ | 73.9 | 82.9† | 5.9 | 2.29 | 0 | 25 |
| | GPTQ | 69.0 | 71.9 | 3.4 | 1.90 | 3 | 20 |
| Qwen-2.5-Coder-14B | BF16 | 31.6 | 31.6 | 0.0 | 1.21 | 21 | 18 |
| | AWQ | 26.7 | 26.7 | 0.0 | 1.01 | 17 | 15 |
| | GPTQ | 34.8 | 35.9 | 0.8 | 1.55 | 17 | 17 |
| Qwen-2.5-Coder-32B | BF16 | 71.3 | 71.6 | 0.1 | 3.07 | 0 | 48 |
| | AWQ | 63.8 | 64.3 | 0.4 | 2.69 | 0 | 37 |
| | GPTQ | 67.0 | 69.6 | 0.9 | 3.15 | 0 | 38 |
| Devstral-Small-2507 | BF16 | 8.7 | 42.0 | 76.9 | 0.11 | 13 | 3 |
| | AWQ | 8.4 | 27.0† | 69.3 | 0.09 | 17 | 4 |
| | GPTQ | 1.2 | 21.4† | 96.5 | 0.01 | 19 | 0 |

**表 5：** 对表 4 中行为指标的 Fisher 精确检验，BF16 对量化模型。"解题路径"检验在已解题目中一次性/循环的比例是否与 BF16 不同；"工具使用"检验至少有一次执行器调用的题目占比是否与 BF16 不同。 $`p_{\mathrm{Holm}}`$ 为在每个指标内部对八组比较做 Holm 校正后的值。校正后显著的结果以粗体标出。这些检验把每次运行视为独立，因此 $`p`$ 值只是近似的。在题目层面，Qwen-7B 的解题路径转变在 AWQ（ $`p=0.005`$ ）和 GPTQ（ $`p=0.022`$ ）下均显著。在两种精度都解出的题目上，AWQ 下每一个 BF16 一次性解题都变成了循环解题（8 题中的 8 题， $`p=0.008`$ ），GPTQ 下为 8 题中的 7 题（ $`p=0.070`$ ），后者单独看未达到显著。

| 模型 | 方案 | 解题路径 $`p`$ | 解题路径 $`p_{\mathrm{Holm}}`$ | 工具使用 $`p`$ | 工具使用 $`p_{\mathrm{Holm}}`$ |
|---|---|---|---|---|---|
| Qwen-2.5-Coder-7B | AWQ | < 0.001 | < 0.001 | 0.045 | 0.29 |
| | GPTQ | < 0.001 | 0.003 | 0.57 | 1.00 |
| Qwen-2.5-Coder-14B | AWQ | 1.00 | 1.00 | 0.18 | 0.90 |
| | GPTQ | 0.82 | 1.00 | 0.42 | 1.00 |
| Qwen-2.5-Coder-32B | AWQ | 1.00 | 1.00 | 0.042 | 0.29 |
| | GPTQ | 1.00 | 1.00 | 0.25 | 0.99 |
| Devstral-Small-2507 | AWQ | 1.00 | 1.00 | 1.00 | 1.00 |
| | GPTQ | 0.086 | 0.51 | < 0.001 | < 0.001 |

![图 2：各智能体在 OJBench（Easy+Medium，115 道题）上的整体准确率，为 3 个种子的均值，误差线为一个标准差。AWQ 下的 32B 智能体是校正前唯一与 BF16 有差异的比较（配对 McNemar，标记 $`\ast`$ ，p=0.027，Holm 校正后不显著）；对八组比较做 Holm 校正后，没有任何差距具有统计显著性。](images/fig2_accuracy.png)

### A.3 编程智能体执行提示词

下面是用于在解题过程中指导编程智能体的系统提示词。它通过代码执行验证，引导智能体完成结构化的"编写—测试—修复"工作流。（提示词原文保持英文。）

```text
You are a competitive programming assistant. Solve problems step-by-step:
1. Read the problem carefully
2. Write Python code to solve it
3. Create test input from the problem's examples
4. Call python_executor tool to test your code with the test input
5. Check if the output matches expected output
6. If wrong, fix the code and call python_executor again
7. Once correct, return your final solution in a Python code block
Input reading patterns:
  - int(input()) for single number
  - map(int, input().split()) for multiple numbers on one line
Always test your code before giving the final answer!
```

python_executor(code, stdin) 工具并未在提示词文本中描述。它通过聊天模板的 OpenAI 兼容工具模式提供给模型，工具调用从生成文本中解析。工具描述为："Execute Python code with optional stdin input. Use this to test your solution before giving the final answer."（执行 Python 代码，可选 stdin 输入。在给出最终答案之前用它测试你的解答。）30 秒的执行超时和五次调用的预算由测试框架强制执行，不会事先告知模型。当达到预算时，模型会收到一条额外的用户消息："You have reached the maximum number of tool calls. Please provide your final solution in a Python code block now."（你已达到工具调用次数上限。请现在在 Python 代码块中给出你的最终解答。）

### A.4 算法

每一轮由一次模型生成构成。如果生成中不含工具调用，则将其作为最终答案。否则，生成中的每个工具调用都会被执行，其输出截断到 2,000 个字符后追加到对话中。工具调用预算 $`K`$ 是每轮检查一次而非每次调用检查一次，因此包含多个调用的一轮可能使总数超过 $`K`$ ；这种情况出现在大约 10% 的题目尝试中。达到预算时，会再提示模型一次以给出其最终解答。如果累积的对话超过 32,768 token 的上下文上限，则在生成前丢弃最旧的 assistant 和 tool 消息。

**算法 1：** 带工具反馈的执行引导编程智能体

```text
输入：提示词数据集 D，模型 M，Python 执行器 E，工具调用预算 K=5
输出：每道题的最终解答和工具调用次数
 1: for each prompt x in D do
 2:   messages <- [system prompt, x]
 3:   tool_calls <- 0
 4:   final_response <- empty
 5:   for turn = 1, ..., K+1 do
 6:     若超出上下文预算，裁剪最旧的 assistant 和 tool 消息
 7:     由模型 M 基于 messages 生成响应 r
 8:     从 r 的文本中解析工具调用 T
 9:     if T 为空 then
10:       final_response <- r
11:       跳出循环
12:     end if
13:     for each call t in T do
14:       tool_calls <- tool_calls + 1
15:       用执行器 E 执行 t，并将输出截断到 2,000 个字符
16:       将 r 和执行结果追加到 messages
17:     end for
18:     if tool_calls >= K then
19:       追加一条请求最终解答的用户消息
20:       由模型 M 基于 messages 生成 final_response
21:       跳出循环
22:     end if
23:   end for
24:   if final_response 为空 then
25:     final_response <- 最后一个 r；若没有成功的生成，则为错误信息
26:   end if
27:   保存包含元数据和 tool_calls 的结果
28: end for
```
