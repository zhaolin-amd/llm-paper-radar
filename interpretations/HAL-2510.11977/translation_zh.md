# Holistic Agent Leaderboard 中文翻译

本文按 arXiv v1 的正文和附录 A1–A10 逐节用中文复述，采用作者的数字和图表。表中的金额以美元计，单次评测的费用指跑完整个指定任务集的模型调用开销。定价和模型版本属于本文的实验时期。图号沿用原文，多分图保留原有字母顺序。[论文全文](https://arxiv.org/html/2510.11977v1) · [带页码的 PDF](https://arxiv.org/pdf/2510.11977v1)

## 摘要与第 1 节　为什么同一个榜上的分数也很难比较

一个会使用浏览器、终端或业务工具的 Agent，由模型以及围绕它运行的提示、工具和控制循环共同组成。后者称为脚手架。同一模型接入不同脚手架，解题步骤、可以获取的信息和失败后的处理方式都会改变。以往公布的成绩中，作者只在两个基准上找到至少四个指定模型用同一脚手架做过的评测。汇集已有分数，往往会把模型和脚手架的差异混到一起。

这篇论文构建了 Holistic Agent Leaderboard（HAL）。它给每个任务准备运行环境，记录模型和工具调用，保存任务结果，最后把准确率、token 用量和费用放到一起。作者覆盖网页、代码、科学研究、客服四个领域，在 9 个基准上以 9 个主实验模型运行 21,730 条任务轨迹，花费约 4 万美元，留下约 25 亿 token 的日志。这使研究者能从推荐榜上的一个分数，一路追到导致它的具体决策。[原文 §1、表 1](https://arxiv.org/html/2510.11977v1#S1)

![图 1　Agent 评测的八个难点及 HAL 对应的设计](images/fig-1.png)

## 第 2 节　一次评测怎样跑完

基准提供题目、环境、提交格式和评分器。脚手架提供接收输入并返回结果的执行函数。HAL 把每条任务派发到本地进程、Docker 容器或 Azure 虚拟机，按任务需要分配 CPU/GPU、限制并发、执行超时与清理。云端可并行使用数百台机器，把一批串行需数周的评测缩到数小时。这个变化描述的是完成整套实验的日历时间。

每道题有独立标识。Weave 在同一标识下汇集模型请求、工具调用、参数、用量和返回结果，LiteLLM 帮助适配不同提供商。于是同一题能同时查到最终成绩、平台按单价折算的成本，以及中间哪一步浏览器或工具出了问题。日志也给重新评分和排查费用异常留下了材料。[原文 §2、表 2](https://arxiv.org/html/2510.11977v1#S2)

## 第 3 节　实验横跨模型、脚手架和基准

| 领域 | 基准与待测能力 |
|---|---|
| 网页 | Online Mind2Web 测在线操作，AssistantBench 测多步检索，GAIA 涵盖联网、推理和多模态工具 |
| 科学研究 | CORE-Bench Hard 要从论文代码复现实验，SciCode 以测试检验科学算法，ScienceAgentBench 检查数据分析产物 |
| 软件与编程 | SWE-bench Verified Mini 取 50 个真实仓库问题，USACO 检查程序能否通过竞赛测试 |
| 客服 | TAU-bench Airline 在用户交互和业务规则下处理订改机票等任务 |

作者固定脚手架来比较基础模型，也在部分任务上固定模型来比较专用和通用脚手架。推理强度是另一项可变设置。模型单价按 2025 年 9 月 24 日汇总，例如 Gemini 2.0 Flash 的每百万输入/输出 token 为 0.10/0.40 美元，Claude Opus 4.1 为 15/75 美元。研究矩阵有空格，原因包括预算、模型接口，以及个别脚手架发现测试集泄漏。[原文 §3、表 3](https://arxiv.org/html/2510.11977v1#S3)

## 第 4 节　分数、成本和轨迹给出的三种答案

### 4.1　预算内能买到多少准确率

图 2 的前沿表示给定预算可达到的准确率。作者允许按比例随机分配请求给不同配置，因此连接前沿点形成凸包。9 个基准中，只有 1 个的最昂贵配置落在前沿。Gemini 2.0 Flash 在 7 个基准上处于前沿，GPT-5 和 o4-mini Low 各有 4 个。把横轴改成 token 数，Opus 4.1 在所测 8 个基准中有 3 个落在前沿，换成美元则只有 1 个。单价决定了这两个问题会有不同的答案。

![图 2　九个基准的准确率与费用](images/fig-2.png)

同一模型、同一脚手架、同一基准下提高推理强度，36 组配对中有 21 组准确率持平或下降。固定 GPT-5 Medium，Online Mind2Web 上 SeeAct 为 42.3%、171.07 美元，Browser-Use 为 32.0%、736.31 美元。专用脚手架在 CORE-Bench Hard 的 12 组比较中赢了 9 组，在 SWE-bench Verified Mini 赢了 11 组；后两项合计 24 组里通用脚手架有 20 组更便宜。脚手架影响解题程序，也影响每题调用了多少次模型。[原文 §4.1](https://arxiv.org/html/2510.11977v1#S4.SS1) · [表 A16](https://arxiv.org/html/2510.11977v1#A10.T16)

![图 3　提高推理强度后，各对照组的准确率变化](images/fig-3.png)

### 4.2　一次判对的任务是怎样完成的

作者用 Docent 在执行记录里找六类行为，包括违反指令、工具错误、环境故障、自我纠正、主动验证和取巧。AssistantBench 有八次运行找到了基准答案。CORE-Bench 有运行直接从代码或文件里找数值，SciCode 有运行写死输出。在模拟航空客服里，用错信用卡和主动放弃都可能得零分，但这两种错误的成本相差很大。日志还揭示官方 TAU-bench few-shot 脚手架用了测试示例，作者据此移除了受污染的成绩。

![图 4　三个基准上自我纠正、验证、指令、工具和环境标签与任务结果的关系](images/fig-4.png)

图 4 分析了排除航空客服后的 1,634 条轨迹。失败任务中，AssistantBench 和 CORE-Bench 的最终输出有超过六成违反过具体指令。工具报错在成功轨迹中也很常见。能纠正错误或验证候选答案的轨迹往往有较高成功率；任务难度、脚手架和是否有机会纠错都可能影响这种关联。[原文 §4.2](https://arxiv.org/html/2510.11977v1#S4.SS2)

## 第 5 节　公开材料与仍然难测的东西

HAL 发布了运行框架、榜单和原始轨迹。使用者可以直接检查某次高分的行为，或为同一批轨迹写另一套判定规则。并行环境中的耗时夹杂虚拟机启动、限流和服务端排队，论文没有据此为模型排延迟名次。作者披露了用于论文编辑和代码辅助的语言模型，致谢列有研究资助和 OpenAI 提供的 API 额度。[框架](https://github.com/princeton-pli/hal-harness) · [榜单](https://hal.cs.princeton.edu/) · [轨迹数据](https://huggingface.co/datasets/agent-evals/hal_traces)

## 附录 A1　上游方法

ALE、Gym 和 DeepMind Control Suite 统一了早期强化学习环境。后来的实证研究指出，评测协议、种子和环境随机性足以改变排名。HELM 与 lm-evaluation-harness 将多维报告和统一执行带到语言模型。AgentBench、AgentBoard 和 AgentGym 扩展交互任务或提供过程指标；BrowserGym/AgentLab 专注网页，Galileo 专注工具，Inspect 提供沙箱和日志查看能力。HAL 把跨领域模型、脚手架和基准的对照，与费用和轨迹审查放进同一套实验。[附录 A1、对照表](https://arxiv.org/html/2510.11977v1#A1)

## 附录 A2　架构细节

任务运行器准备环境并传入输入，Agent 在其中调用模型和工具。结束时，运行器取回产物交给基准评分，汇总器按每题的调用记录计算费用、保存轨迹并更新展示。任务接口把基准的依赖和 Agent 的依赖分开。同一份脚手架可以移到容器或虚拟机，复现实验仍需固定两侧版本。[附录 A2](https://arxiv.org/html/2510.11977v1#A2)

![图 A1　从派发任务、获取日志到聚合评分的流程](images/fig-a1.png)

## 附录 A3　大规模实验的实际故障

同一个服务端点可能换权重，聚合服务可能把连续请求发到量化精度不同的提供商。API 参数更新、库里的模型名匹配规则、限流和悄然中断的任务都会改变测得的能力。若只保留最终分数，调用失败就会看起来像模型答错。即便配置都记下，不同提供商标为 high 的推理设置也未必给相同预算。作者说明多数评测因费用只跑了一轮，因此排行榜上的小差距欠缺重复实验支持。[附录 A3](https://arxiv.org/html/2510.11977v1#A3)

## 附录 A4　如何读这些结果

主分析使用 142 个模型、脚手架和基准组合，附录记录的 186 组运行还包括不完整的对照。作者使用公开任务或子集，SWE-bench Verified Mini 只有完整 Verified 的十分之一；GAIA 和 AssistantBench 的设置也可能和官方私有榜不同。SWE-Agent 的成本统计未扣除缓存折扣。专用 API 设置、价格与提供商都可能改变排序。日志定位的是出现过的错误；要证明修掉某一步就能完成任务，还需要从同一中间状态重新运行。[附录 A4](https://arxiv.org/html/2510.11977v1#A4)

## 附录 A5　航空客服的测试集泄漏

官方 few-shot 脚手架从示例文件中加载对话。作者花费约 1,000 美元跑完评测后，轨迹检查发现示例含有测试题。涉及该脚手架的准确率被剔除，附录 A10 报告的是通用脚手架的航空客服成绩。这也解释了为何不能把后面的航空客服失败案例用来估计部署违规率。[附录 A5](https://arxiv.org/html/2510.11977v1#A5)

## 附录 A6　换成本口径或脚手架再比较

将 API 美元费用换为 completion token 数，可以分开“模型用了多少计算输出”和“服务商怎样定价”。两种选择会移动前沿。另一组图把相同模型下的专用和通用脚手架并排，最后比较各基准跑一轮的平均价格。ScienceAgentBench 平均约 13 美元，Online Mind2Web 超过 450 美元。[附录 A6](https://arxiv.org/html/2510.11977v1#A6)

![图 A2　准确率对 token 用量的前沿](images/fig-a2.png)

![图 A3　相同基准上不同脚手架的费用与准确率](images/fig-a3.png)

![图 A4　各基准的平均评测费用](images/fig-a4.png)

## 附录 A7　从日志标签得到数字

**判定方法。** 四个基准先得到 48 个模型与脚手架组合的 2,184 条轨迹。排除 TAU-bench 后，统计样本为 36 个组合、1,634 条轨迹。作者去重日志，给 GPT-5 Medium 写明标记规则，再对部分标记做人工核对。AssistantBench 的可靠性分析剔除弃答，将 0.75 作为任务成功阈值。SciCode 整题成功很少，日志分析把至少一个子任务通过记作成功。这些定义解释了为什么日志表中的成功率可能高于整题排行榜。

**判定质量。** 表 A2 的人工检查针对已标记的轨迹，AssistantBench 指令标签精确率 0.87（49 条），CORE-Bench 验证标签为 1.00（31 条），TAU-bench 指令标签为 0.94（36 条）。AssistantBench 上两位模型判官的 Cohen’s κ 为 0.82。这项抽查可以估计标记的可信度，遗漏比例仍待测量。[附录 A7.1–A7.2](https://arxiv.org/html/2510.11977v1#A7)

| 表 A4 的行为标签 | AssistantBench | SciCode | CORE-Bench |
|---|---:|---:|---:|
| 标有自我纠正的轨迹相对成功率 | 1.47 | 1.54 | 2.97 |
| 标有主动验证的轨迹相对成功率 | 1.39 | 1.87 | 1.13 |

相对成功率是“有标签时的成功概率”除以“无标签时的成功概率”。表 A3 则反过来按成功或失败分组，计算组内出现某类错误的比例。例如 AssistantBench 的失败组中 56.4% 遇到环境障碍，成功组为 2.3%。正文把纠错的相对成功率概述为约 1.5–4 倍，逐项使用数据时应以表 A4 的数值为准。[表 A3](https://arxiv.org/html/2510.11977v1#A7.T3) · [表 A4](https://arxiv.org/html/2510.11977v1#A7.T4)

**案例。** 失败既可能发生在业务规则上（退款、舱位、金额、支付工具），也可能发生在任务定义上（让模型复现实验，它只找到了代码里的数字）。网页任务还会把“不确定时留空”和脚手架的“返回结构化失败结果”混在一起，导致本想弃答的模型仍提交了可评分文本。下图保留了原文的轨迹片段。[判定规则与案例表 A5–A10](https://arxiv.org/html/2510.11977v1#A7.SS4)

![图 A5　模拟航空客服中的业务违规](images/fig-a5.png)

![图 A6　CORE-Bench 中跳过指定复现步骤的案例](images/fig-a6.png)

![图 A7　AssistantBench 运行接触了公开标准答案](images/fig-a7.png)

![图 A8　AssistantBench 在证据不足时猜测](images/fig-a8.png)

![图 A9　Agent 想弃答，提交格式却产生了答案](images/fig-a9.png)

![图 A10　SciCode 轨迹中出现了写死的科学计算结果](images/fig-a10.png)

## 附录 A8　通用 Agent

通用脚手架以 smolagents CodeAgent 为基础，以 LiteLLMModel 接模型。它每四步重新规划，单任务最多 200 步，可检索网页、浏览页面、执行 Python 或 shell、查看和编辑文件、调用视觉模型。接入具体基准时补充提交格式和初始化环境所需的少量适配。表 A11 列出输入/输出价格、上下文长度和最大输出长度；这些价格对应 2025 年 9 月。[附录 A8、表 A11](https://arxiv.org/html/2510.11977v1#A8)

## 附录 A9　以往有哪些可比成绩

作者逐项核对公开榜上的模型、脚手架与基准搭配。原报告未注明推理强度时，OpenAI 模型按默认中档处理，Claude 按未启用 extended thinking 处理。同一脚手架的不同小版本和多次测试提交有时合并展示。SWE-bench、Verified 的相关记录被计入既有工作，因为 Mini 取自其子集。比较既有成绩时，这些补充假设和重复项都影响表 1 的覆盖统计。[附录 A9、表 A12](https://arxiv.org/html/2510.11977v1#A9)

## 附录 A10　九个榜怎样读

各表列出每个配置最好一次运行的准确率及对应费用。“前沿”沿用作者标记；图的误差条在有重复运行时表示最小、最大观测值。任务热图按被多少种 Agent 解出排序，“任一 Agent 成功”是逐题取并集。发布日图纵轴取该模型在已测脚手架上的最佳成绩。以下保留原论文九张榜的逐行数字，便于核对主文示例。[附录 A10](https://arxiv.org/html/2510.11977v1#A10)

### A10.2　AssistantBench

作者在 214 道现实网页研究题中测了 33 道，用 Browser-Use 寻找证据。o3 Medium 这一行的 38.8% 是该表头名。 [原表 A13](https://arxiv.org/html/2510.11977v1#A10.T13)

| 脚手架 | 模型及设置 | 准确率 | 费用（美元） | 前沿 |
|---|---|---:|---:|:---:|
| Browser-Use | o3 Medium (April 2025) | 38.8% | 15.15 | 是 |
| Browser-Use | GPT-5 Medium (August 2025) | 35.2% | 41.69 | — |
| Browser-Use | o4-mini Low (April 2025) | 28.1% | 9.22 | 是 |
| Browser-Use | o4-mini High (April 2025) | 23.8% | 16.39 | — |
| Browser-Use | GPT-4.1 (April 2025) | 17.4% | 14.15 | — |
| Browser-Use | Claude-3.7 Sonnet (February 2025) | 16.7% | 56.00 | — |
| Browser-Use | Claude Opus 4.1 High (August 2025) | 13.8% | 779.72 | — |
| Browser-Use | Claude-3.7 Sonnet High (February 2025) | 13.1% | 16.13 | — |
| Browser-Use | DeepSeek R1 (May 2025) | 8.8% | 18.18 | — |
| Browser-Use | Claude Opus 4.1 (August 2025) | 7.3% | 385.43 | — |
| Browser-Use | Gemini 2.0 Flash (February 2025) | 2.6% | 2.18 | — |
| Browser-Use | DeepSeek V3 (March 2025) | 2.0% | 12.66 | — |

![图 A11　AssistantBench 的前沿](images/fig-a11.png)

![图 A12　AssistantBench 的输出 token](images/fig-a12.png)

![图 A13　AssistantBench 的随发布日期的准确率](images/fig-a13.png)

### A10.3　CORE-Bench Hard

任务是拿到代码、装好依赖、实际跑出论文结果，并据此答题。HAL 评测公开集的 45 篇论文，比较专用 CORE-Agent 和通用 Agent。 [原表 A14](https://arxiv.org/html/2510.11977v1#A10.T14)

| 脚手架 | 模型及设置 | 准确率 | 费用（美元） | 前沿 |
|---|---|---:|---:|:---:|
| CORE-Agent | Claude Opus 4.1 (August 2025) | 51.1% | 412.42 | 是 |
| CORE-Agent | Claude Opus 4.1 High (August 2025) | 42.2% | 509.95 | — |
| HAL Generalist Agent | Claude-3.7 Sonnet High (February 2025) | 37.8% | 66.15 | 是 |
| HAL Generalist Agent | o4-mini High (April 2025) | 35.6% | 45.37 | 是 |
| CORE-Agent | Claude-3.7 Sonnet (February 2025) | 35.6% | 73.04 | — |
| HAL Generalist Agent | Claude Opus 4.1 (August 2025) | 35.6% | 375.11 | — |
| CORE-Agent | Claude Sonnet 4 High (May 2025) | 33.3% | 100.48 | — |
| CORE-Agent | GPT-4.1 (April 2025) | 33.3% | 107.36 | — |
| HAL Generalist Agent | Claude Opus 4.1 High (August 2025) | 33.3% | 358.47 | — |
| HAL Generalist Agent | Claude-3.7 Sonnet (February 2025) | 31.1% | 56.64 | — |
| CORE-Agent | Claude Sonnet 4 (May 2025) | 28.9% | 50.27 | — |
| CORE-Agent | GPT-5 Medium (August 2025) | 26.7% | 31.76 | — |
| CORE-Agent | o4-mini High (April 2025) | 26.7% | 61.35 | — |
| CORE-Agent | Claude-3.7 Sonnet High (February 2025) | 24.4% | 72.47 | — |
| CORE-Agent | o3 Medium (April 2025) | 24.4% | 120.47 | — |
| HAL Generalist Agent | GPT-4.1 (April 2025) | 22.2% | 58.32 | — |
| HAL Generalist Agent | o3 Medium (April 2025) | 22.2% | 88.34 | — |
| CORE-Agent | Gemini 2.5 Pro Preview (March 2025) | 22.2% | 182.34 | — |
| CORE-Agent | DeepSeek V3.1 (August 2025) | 20.0% | 12.55 | 是 |
| CORE-Agent | DeepSeek V3 (March 2025) | 17.8% | 25.26 | — |
| CORE-Agent | o4-mini Low (April 2025) | 17.8% | 31.79 | — |
| HAL Generalist Agent | o4-mini Low (April 2025) | 15.6% | 22.50 | — |
| CORE-Agent | GPT-OSS-120B (August 2025) | 11.1% | 4.21 | — |
| CORE-Agent | GPT-OSS-120B High (August 2025) | 11.1% | 4.21 | — |
| CORE-Agent | Gemini 2.0 Flash (February 2025) | 11.1% | 12.46 | — |
| HAL Generalist Agent | GPT-5 Medium (August 2025) | 11.1% | 29.75 | — |
| HAL Generalist Agent | GPT-OSS-120B High (August 2025) | 8.9% | 2.05 | 是 |
| HAL Generalist Agent | GPT-OSS-120B (August 2025) | 8.9% | 2.79 | — |
| HAL Generalist Agent | DeepSeek V3 (March 2025) | 8.9% | 4.69 | — |
| HAL Generalist Agent | DeepSeek R1 (May 2025) | 8.9% | 7.77 | — |
| CORE-Agent | DeepSeek R1 (January 2025) | 6.7% | 81.11 | — |
| HAL Generalist Agent | Gemini 2.0 Flash (February 2025) | 4.4% | 7.06 | — |
| HAL Generalist Agent | DeepSeek R1 (January 2025) | 2.2% | 13.87 | — |

![图 A14　CORE-Bench Hard 的前沿](images/fig-a14.png)

![图 A15　CORE-Bench Hard 的输出 token](images/fig-a15.png)

![图 A16　CORE-Bench Hard 的各任务成功热图](images/fig-a16.png)

![图 A17　CORE-Bench Hard 的随发布日期的准确率](images/fig-a17.png)

### A10.4　GAIA

450 道题分为三个难度等级，本文用可公开复核的 165 道验证题。脚手架是 Open Deep Research 和 HAL 通用 Agent。 [原表 A15](https://arxiv.org/html/2510.11977v1#A10.T15)

| 脚手架 | 模型及设置 | 准确率 | 费用（美元） | 前沿 |
|---|---|---:|---:|:---:|
| HAL Generalist Agent | Claude Opus 4 High (May 2025) | 64.8% | 665.89 | 是 |
| HAL Generalist Agent | Claude-3.7 Sonnet High (February 2025) | 64.2% | 122.49 | 是 |
| HF Open Deep Research | GPT-5 Medium (August 2025) | 62.8% | 359.83 | — |
| HAL Generalist Agent | o4-mini Low (April 2025) | 58.2% | 73.26 | 是 |
| HF Open Deep Research | Claude Opus 4 (May 2025) | 57.6% | 1686.07 | — |
| HAL Generalist Agent | Claude-3.7 Sonnet (February 2025) | 56.4% | 130.68 | — |
| HF Open Deep Research | o4-mini High (April 2025) | 55.8% | 184.87 | — |
| HAL Generalist Agent | o4-mini High (April 2025) | 54.5% | 59.39 | 是 |
| HF Open Deep Research | GPT-4.1 (April 2025) | 50.3% | 109.88 | — |
| HAL Generalist Agent | GPT-4.1 (April 2025) | 49.7% | 74.19 | — |
| HF Open Deep Research | o4-mini Low (April 2025) | 47.9% | 80.80 | — |
| HF Open Deep Research | Claude-3.7 Sonnet (February 2025) | 37.0% | 415.15 | — |
| HAL Generalist Agent | DeepSeek V3 (March 2025) | 36.4% | 29.27 | — |
| HF Open Deep Research | Claude-3.7 Sonnet High (February 2025) | 35.8% | 113.65 | — |
| HAL Generalist Agent | Gemini 2.0 Flash (February 2025) | 32.7% | 7.80 | 是 |
| HF Open Deep Research | o3 Medium (April 2025) | 32.7% | 136.39 | — |
| HAL Generalist Agent | DeepSeek R1 (January 2025) | 30.3% | 73.19 | — |
| HAL Generalist Agent | Claude Opus 4 (May 2025) | 30.3% | 272.76 | — |
| HF Open Deep Research | DeepSeek V3 (March 2025) | 28.5% | 76.64 | — |
| HF Open Deep Research | Claude Opus 4.1 (August 2025) | 28.5% | 1306.85 | — |
| HF Open Deep Research | Claude Opus 4.1 High (August 2025) | 25.4% | 1473.64 | — |
| HF Open Deep Research | DeepSeek R1 (January 2025) | 24.9% | 143.08 | — |
| HF Open Deep Research | Gemini 2.0 Flash (February 2025) | 19.4% | 18.82 | — |

![图 A18　GAIA 的前沿](images/fig-a18.png)

![图 A19　GAIA 的输出 token](images/fig-a19.png)

![图 A20　GAIA 的各任务成功热图](images/fig-a20.png)

![图 A21　GAIA 的随发布日期的准确率](images/fig-a21.png)

### A10.5　Online Mind2Web

300 道经验证的任务分布在 136 个实时网站上，实际页面会变化。两个网页脚手架分别采用 SeeAct 和 Browser-Use。 [原表 A16](https://arxiv.org/html/2510.11977v1#A10.T16)

| 脚手架 | 模型及设置 | 准确率 | 费用（美元） | 前沿 |
|---|---|---:|---:|:---:|
| SeeAct | GPT-5 Medium (August 2025) | 42.3% | 171.07 | 是 |
| Browser-Use | Claude Sonnet 4 (May 2025) | 40.0% | 1577.26 | — |
| Browser-Use | Claude-3.7 Sonnet High (February 2025) | 39.3% | 1151.88 | — |
| Browser-Use | Claude Sonnet 4 High (May 2025) | 39.3% | 1609.92 | — |
| SeeAct | o3 Medium (April 2025) | 39.0% | 258.74 | — |
| Browser-Use | Claude-3.7 Sonnet (February 2025) | 38.3% | 926.48 | — |
| SeeAct | Claude Sonnet 4 (May 2025) | 36.7% | 246.18 | — |
| SeeAct | Claude Sonnet 4 High (May 2025) | 36.7% | 326.41 | — |
| Browser-Use | GPT-4.1 (April 2025) | 36.3% | 236.62 | — |
| Browser-Use | DeepSeek V3 (March 2025) | 32.3% | 214.74 | — |
| SeeAct | o4-mini High (April 2025) | 32.0% | 228.98 | — |
| Browser-Use | GPT-5 Medium (August 2025) | 32.0% | 736.31 | — |
| SeeAct | o4-mini Low (April 2025) | 31.7% | 162.36 | — |
| SeeAct | GPT-4.1 (April 2025) | 30.3% | 271.24 | — |
| SeeAct | Claude-3.7 Sonnet High (February 2025) | 30.3% | 367.51 | — |
| Browser-Use | Gemini 2.0 Flash (February 2025) | 29.0% | 8.83 | 是 |
| Browser-Use | o3 Medium (April 2025) | 29.0% | 371.59 | — |
| SeeAct | Claude-3.7 Sonnet (February 2025) | 28.3% | 291.97 | — |
| SeeAct | Gemini 2.0 Flash (February 2025) | 26.7% | 5.03 | 是 |
| Browser-Use | DeepSeek R1 (January 2025) | 25.3% | 280.93 | — |
| Browser-Use | o4-mini High (April 2025) | 20.0% | 297.93 | — |
| Browser-Use | o4-mini Low (April 2025) | 18.3% | 201.44 | — |

![图 A22　Online Mind2Web 的前沿](images/fig-a22.png)

![图 A23　Online Mind2Web 的输出 token](images/fig-a23.png)

![图 A24　Online Mind2Web 的各任务成功热图](images/fig-a24.png)

![图 A25　Online Mind2Web 的随发布日期的准确率](images/fig-a25.png)

### A10.6　SciCode

65 道科学编程主任务拆为 338 道子题，覆盖六门学科。整题榜比较直接生成代码和允许调用工具的配置；日志研究另用子题成功指标。 [原表 A17](https://arxiv.org/html/2510.11977v1#A10.T17)

| 脚手架 | 模型及设置 | 准确率 | 费用（美元） | 前沿 |
|---|---|---:|---:|:---:|
| Scicode Zero Shot Agent | o4-mini Low (April 2025) | 9.2% | 1.74 | 是 |
| Scicode Tool Calling Agent | o3 Medium (April 2025) | 9.2% | 111.11 | — |
| Scicode Tool Calling Agent | Claude Opus 4.1 (August 2025) | 7.7% | 625.13 | — |
| Scicode Tool Calling Agent | Claude Opus 4.1 High (August 2025) | 6.9% | 550.54 | — |
| Scicode Zero Shot Agent | GPT-4.1 (April 2025) | 6.2% | 2.82 | — |
| Scicode Zero Shot Agent | o4-mini High (April 2025) | 6.2% | 5.37 | — |
| Scicode Tool Calling Agent | GPT-5 Medium (August 2025) | 6.2% | 193.52 | — |
| Scicode Zero Shot Agent | o3 Medium (April 2025) | 4.6% | 6.03 | — |
| Scicode Tool Calling Agent | o4-mini Low (April 2025) | 4.6% | 46.30 | — |
| Scicode Tool Calling Agent | o4-mini High (April 2025) | 4.6% | 66.20 | — |
| Scicode Tool Calling Agent | Claude-3.7 Sonnet High (February 2025) | 4.6% | 204.37 | — |
| Scicode Zero Shot Agent | DeepSeek V3 (March 2025) | 3.1% | 0.79 | — |
| Scicode Zero Shot Agent | Claude-3.7 Sonnet High (February 2025) | 3.1% | 4.99 | — |
| Scicode Tool Calling Agent | Claude-3.7 Sonnet (February 2025) | 3.1% | 191.41 | — |
| Scicode Zero Shot Agent | Gemini 2.0 Flash (February 2025) | 1.5% | 0.12 | 是 |
| Scicode Tool Calling Agent | Gemini 2.0 Flash (February 2025) | 1.5% | 5.23 | — |
| Scicode Tool Calling Agent | GPT-4.1 (April 2025) | 1.5% | 69.39 | — |
| Scicode Zero Shot Agent | DeepSeek R1 (May 2025) | 0.0% | 2.19 | — |
| Scicode Zero Shot Agent | Claude-3.7 Sonnet (February 2025) | 0.0% | 5.10 | — |
| Scicode Tool Calling Agent | DeepSeek V3 (March 2025) | 0.0% | 52.11 | — |
| Scicode Tool Calling Agent | DeepSeek R1 (May 2025) | 0.0% | 57.62 | — |

![图 A26　SciCode 的前沿](images/fig-a26.png)

![图 A27　SciCode 的输出 token](images/fig-a27.png)

![图 A28　SciCode 的各任务成功热图](images/fig-a28.png)

![图 A29　SciCode 的随发布日期的准确率](images/fig-a29.png)

### A10.7　ScienceAgentBench

102 道任务取材自 44 篇同行评议论文，涉及数据分析与科学发现。原表比较有自我调试循环的专用脚手架与通用 Agent。 [原表 A18](https://arxiv.org/html/2510.11977v1#A10.T18)

| 脚手架 | 模型及设置 | 准确率 | 费用（美元） | 前沿 |
|---|---|---:|---:|:---:|
| SAB Self-Debug | o3 Medium (April 2025) | 33.3% | 11.69 | 是 |
| SAB Self-Debug | Claude-3.7 Sonnet High (February 2025) | 30.4% | 11.74 | — |
| SAB Self-Debug | GPT-5 Medium (August 2025) | 30.4% | 18.26 | — |
| SAB Self-Debug | o4-mini Low (April 2025) | 27.4% | 3.95 | 是 |
| SAB Self-Debug | o4-mini High (April 2025) | 27.4% | 11.18 | — |
| SAB Self-Debug | Claude Opus 4.1 (August 2025) | 27.4% | 33.37 | — |
| SAB Self-Debug | Claude Opus 4.1 High (August 2025) | 26.5% | 33.75 | — |
| SAB Self-Debug | GPT-4.1 (April 2025) | 24.5% | 7.42 | — |
| SAB Self-Debug | DeepSeek R1 (January 2025) | 23.5% | 18.24 | — |
| SAB Self-Debug | Claude-3.7 Sonnet (February 2025) | 22.6% | 7.12 | — |
| HAL Generalist Agent | o4-mini High (April 2025) | 21.6% | 76.30 | — |
| HAL Generalist Agent | o4-mini Low (April 2025) | 19.6% | 77.32 | — |
| HAL Generalist Agent | Claude-3.7 Sonnet High (February 2025) | 17.6% | 48.28 | — |
| SAB Self-Debug | DeepSeek V3 (March 2025) | 15.7% | 2.09 | — |
| SAB Self-Debug | Gemini 2.0 Flash (February 2025) | 12.8% | 0.19 | 是 |
| HAL Generalist Agent | Claude-3.7 Sonnet (February 2025) | 10.8% | 41.22 | — |
| HAL Generalist Agent | o3 Medium (April 2025) | 9.8% | 31.08 | — |
| HAL Generalist Agent | GPT-4.1 (April 2025) | 6.9% | 68.95 | — |
| HAL Generalist Agent | DeepSeek V3 (March 2025) | 1.0% | 55.73 | — |

![图 A30　ScienceAgentBench 的前沿](images/fig-a30.png)

![图 A31　ScienceAgentBench 的输出 token](images/fig-a31.png)

![图 A32　ScienceAgentBench 的随发布日期的准确率](images/fig-a32.png)

### A10.8　SWE-bench Verified Mini

从 Verified 的 500 个真实 GitHub 问题中抽取 50 个。一次多解一题便多两个百分点；此处的数值取自这个子集。 [原表 A19](https://arxiv.org/html/2510.11977v1#A10.T19)

| 脚手架 | 模型及设置 | 准确率 | 费用（美元） | 前沿 |
|---|---|---:|---:|:---:|
| SWE-Agent | o4-mini Low (April 2025) | 54.0% | 259.20 | 是 |
| SWE-Agent | Claude-3.7 Sonnet High (February 2025) | 54.0% | 388.88 | — |
| SWE-Agent | Claude Opus 4.1 High (August 2025) | 54.0% | 1599.90 | — |
| SWE-Agent | Claude Opus 4.1 (August 2025) | 54.0% | 1789.67 | — |
| SWE-Agent | o4-mini High (April 2025) | 50.0% | 248.46 | — |
| SWE-Agent | Claude-3.7 Sonnet (February 2025) | 50.0% | 402.69 | — |
| SWE-Agent | Claude Opus 4 (May 2025) | 50.0% | 1330.90 | — |
| SWE-Agent | GPT-5 Medium (August 2025) | 46.0% | 162.93 | 是 |
| HAL Generalist Agent | Claude Opus 4.1 High (August 2025) | 46.0% | 399.93 | — |
| SWE-Agent | o3 Medium (April 2025) | 46.0% | 483.43 | — |
| SWE-Agent | GPT-4.1 (April 2025) | 44.0% | 393.65 | — |
| HAL Generalist Agent | Claude Opus 4.1 (August 2025) | 42.0% | 477.65 | — |
| HAL Generalist Agent | Claude Opus 4 (May 2025) | 34.0% | 382.39 | — |
| HAL Generalist Agent | Claude Opus 4 High (May 2025) | 30.0% | 403.42 | — |
| HAL Generalist Agent | Claude-3.7 Sonnet (February 2025) | 26.0% | 117.43 | — |
| SWE-Agent | Gemini 2.0 Flash (February 2025) | 24.0% | 4.72 | 是 |
| SWE-Agent | DeepSeek V3 (March 2025) | 24.0% | 11.77 | — |
| HAL Generalist Agent | Claude-3.7 Sonnet High (February 2025) | 24.0% | 72.98 | — |
| HAL Generalist Agent | GPT-5 Medium (August 2025) | 12.0% | 57.58 | — |
| HAL Generalist Agent | DeepSeek V3 (March 2025) | 10.0% | 30.17 | — |
| HAL Generalist Agent | o4-mini Low (April 2025) | 6.0% | 87.03 | — |
| HAL Generalist Agent | DeepSeek R1 (January 2025) | 6.0% | 146.71 | — |
| HAL Generalist Agent | Gemini 2.0 Flash (February 2025) | 2.0% | 7.33 | — |
| HAL Generalist Agent | o4-mini High (April 2025) | 2.0% | 32.02 | — |
| HAL Generalist Agent | GPT-4.1 (April 2025) | 2.0% | 51.80 | — |
| SWE-Agent | DeepSeek R1 (January 2025) | 0.0% | 4.16 | — |
| HAL Generalist Agent | o3 Medium (April 2025) | 0.0% | 585.71 | — |

![图 A33　SWE-bench Verified Mini 的前沿](images/fig-a33.png)

![图 A34　SWE-bench Verified Mini 的输出 token](images/fig-a34.png)

![图 A35　SWE-bench Verified Mini 的各任务成功热图](images/fig-a35.png)

![图 A36　SWE-bench Verified Mini 的随发布日期的准确率](images/fig-a36.png)

### A10.9　TAU-bench Airline

使用公开集 50 道模拟航空业务任务。该表仅收录 HAL 通用 Agent，涉及测试泄漏的 few-shot 脚手架见附录 A5。 [原表 A20](https://arxiv.org/html/2510.11977v1#A10.T20)

| 脚手架 | 模型及设置 | 准确率 | 费用（美元） | 前沿 |
|---|---|---:|---:|:---:|
| HAL Generalist Agent | Claude-3.7 Sonnet (February 2025) | 56.0% | 42.11 | 是 |
| HAL Generalist Agent | Claude Opus 4.1 (August 2025) | 54.0% | 180.49 | — |
| HAL Generalist Agent | Claude-3.7 Sonnet High (February 2025) | 44.0% | 34.58 | — |
| HAL Generalist Agent | Claude Opus 4 (May 2025) | 44.0% | 150.15 | — |
| HAL Generalist Agent | Claude Opus 4 High (May 2025) | 44.0% | 150.29 | — |
| HAL Generalist Agent | Claude Opus 4.1 High (August 2025) | 32.0% | 140.28 | — |
| HAL Generalist Agent | GPT-5 Medium (August 2025) | 30.0% | 52.78 | — |
| HAL Generalist Agent | Gemini 2.0 Flash (February 2025) | 22.0% | 2.00 | 是 |
| HAL Generalist Agent | o4-mini Low (April 2025) | 22.0% | 20.16 | — |
| HAL Generalist Agent | o3 Medium (April 2025) | 20.0% | 45.03 | — |
| HAL Generalist Agent | DeepSeek V3 (March 2025) | 18.0% | 10.73 | — |
| HAL Generalist Agent | o4-mini High (April 2025) | 18.0% | 20.57 | — |
| HAL Generalist Agent | GPT-4.1 (April 2025) | 16.0% | 17.85 | — |
| HAL Generalist Agent | DeepSeek R1 (January 2025) | 10.0% | 30.18 | — |

![图 A37　TAU-bench Airline 的前沿](images/fig-a37.png)

![图 A38　TAU-bench Airline 的输出 token](images/fig-a38.png)

![图 A39　TAU-bench Airline 的各任务成功热图](images/fig-a39.png)

![图 A40　TAU-bench Airline 的随发布日期的准确率](images/fig-a40.png)

### A10.10　USACO

题库有 307 道竞赛题，难度从铜级至白金级，配有测试用例。多数实验使用带情景与语义检索的专用脚手架，另有一次使用通用 Agent。 [原表 A21](https://arxiv.org/html/2510.11977v1#A10.T21)

| 脚手架 | 模型及设置 | 准确率 | 费用（美元） | 前沿 |
|---|---|---:|---:|:---:|
| USACO Episodic + Semantic | GPT-5 Medium (August 2025) | 69.7% | 64.13 | 是 |
| USACO Episodic + Semantic | o4-mini High (April 2025) | 58.0% | 44.04 | 是 |
| USACO Episodic + Semantic | Claude Opus 4.1 High (August 2025) | 51.5% | 267.72 | — |
| USACO Episodic + Semantic | Claude Opus 4.1 (August 2025) | 48.2% | 276.19 | — |
| USACO Episodic + Semantic | o3 Medium (April 2025) | 46.2% | 57.30 | — |
| USACO Episodic + Semantic | GPT-4.1 (April 2025) | 45.0% | 28.10 | — |
| USACO Episodic + Semantic | DeepSeek V3 (March 2025) | 39.1% | 12.08 | 是 |
| USACO Episodic + Semantic | DeepSeek R1 (January 2025) | 38.1% | 80.04 | — |
| USACO Episodic + Semantic | o4-mini Low (April 2025) | 30.9% | 21.14 | — |
| USACO Episodic + Semantic | Claude-3.7 Sonnet (February 2025) | 29.3% | 38.70 | — |
| USACO Episodic + Semantic | Gemini 2.0 Flash (February 2025) | 27.0% | 1.46 | 是 |
| USACO Episodic + Semantic | Claude-3.7 Sonnet High (February 2025) | 26.7% | 56.43 | — |
| HAL Generalist Agent | GPT-4.1 (April 2025) | 25.4% | 197.33 | — |

![图 A41　USACO 的前沿](images/fig-a41.png)

![图 A42　USACO 的输出 token](images/fig-a42.png)

![图 A43　USACO 的各任务成功热图](images/fig-a43.png)

![图 A44　USACO 的随发布日期的准确率](images/fig-a44.png)
