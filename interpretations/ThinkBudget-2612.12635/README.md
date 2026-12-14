# ThinkBudget — Quantized Models That Think Too Long: A Think-Budget Remedy for Speedup Dilution

arXiv:2612.12635 · Wenwu Fan, Yizhe Yang, Sihao Wang, Juan Chen, Chengguang Zou, Liangsheng Zhu（华为 Computing Product Line）· cs.LG, cs.AI, cs.CL · 2026-12-08
[abs](https://arxiv.org/abs/2612.12635) · [pdf](https://arxiv.org/pdf/2612.12635v1) · 代码：论文未给 · 许可：CC BY-NC-ND 4.0

一句话：W4A4 量化的推理模型会在难题上多想很多 token，每 token 的加速被"稀释"（speedup dilution）；论文把原因定位为"终止延迟"：在该从思考转向回答的位置上，思考结束标记被量化噪声挤出了 top-k。解法是两个部署侧控制，不重训、不改权重：Think-Budget（思考 token 到预算 B 就强制发出结束标记的 vLLM logit processor）加 No-Rep（提示里要求不要复核、得出结论立刻作答）。Qwen3.6-27B W4A4 的 GPQA 上 token 降 23.6%，正确数 162 到 173/198（BF16 是 172）；DeepSeek-V4-Flash W4A4 的 AIME2026 上 token 降 43.4%，准确率 92.22 到 95.55，估计解码加速 1.77x（按长度比换算，非实测计时）。

## 导航

| 角度 | 文件 | 内容 |
|---|---|---|
| A. 中文精读 | [reading.org](reading.org) | 选择性伴读，骨架段意译，附复算与压力测试 |
| B. 原理故事 | [paper.org](paper.org) | 问题 / 机制 / 药方 / 数字 / 博导审稿 / 打折清单 |
| C. paper-river 溯源 | [zh](../../paper-river/ThinkBudget-2612.12635.org) · [en](../../paper-river/ThinkBudget-2612.12635_en.org) | 倒读：s1、overthinking、Lotfi、Alimaskina、Lian、RTAQ 到本文 |
| E. 中文翻译（全文复述） | [translation_zh.md](translation_zh.md) | 6 节全覆盖（无附录），4 张图，表格与公式照录；CC BY-NC-ND，所以是复述不是逐句翻译 |
| 图片 | [images/](images/) | 4 张，自 PDF 裁剪 |

radar 数据：[data/summarized/2026-12-08.json](../../data/summarized/2026-12-08.json)；digest：[2026-12-08](../../digests/2026-12-08.md) PTQ 板块第 4 条；周榜 [20261207-20261213](../../snapshots/weekly/20261207-20261213.md) 有收录。

## Radar-native 分析 (D)

radar 已有摘要和评分，以下在其基础上展开；resolver 输出见 `uv run python scripts/resolve_paper.py 2612.12635`。

**Triage 状态**：未 accept / reject，未进 seeds。radar 评分 composite 8/10（topic_relevance 4、practicality 4，bucket = ptq，hard_gate = False）。

**对 radar 摘要的更正**（对照全文）
- 摘要写 "largest model tested: Qwen3-27B"，论文里是 **Qwen3.6-27B**；而且实验里更大的是 DeepSeek-V4-Flash（引言写 284B 参数，MoE；论文说其路由专家用 MXFP4，占全部权重的 94.3%）。对 hard_gate（<7B）没有影响。
- scorer reason 写"缺少明确的 MMLU/GSM8K 等标准 benchmark 数字"，不准确：表 6 报了 MMLU（1000 题）和 MMLU-Pro（700 题）；确实没有 GSM8K 和 PPL。
- 摘要里的 "24-43%" 和 "1.31-1.77x" 与正文一致（我复算：9,924/7,578 = 1.31，17,672/10,009 = 1.77）。但这是 token 数换算的估计，论文明确说不是端到端计时。

**核心结论（已对照正文）**
- 长度的结论比准确率的结论硬：TN 在所有任务、所有构建上都缩短 token（GPQA 14.9% 到 32.8%，AIME 32.7% 到 43.4%，MMLU 系 19% 到 25%）。准确率"持平或升"成立，但多数增益在噪声量级：GPQA 一题 0.505 点，AIME 一题 3.33 点，表 5 里 W4A4 的 +3.33 平均就是一题，图 2 的 ±1 标准差条重叠。
- 稀释程度强烈依赖任务：AIME 上 W4A4 比 W4A8 多生成 32.9% token，GPQA（48k 配置，中位数约 2.3k）只多 4.5%。思考本来就短的任务，TN 的收益多来自 No-Rep 而不是堵长尾（我的判断）。
- 机制证据偏薄：表 1 只有 9 个截断样本（全部是 W4A4 + No-Rep 配置）加 2 个自然结束样本，终止符排名只给 ">20"，没有 BF16 同前缀的排名对照。论文自己的措辞也是 "hypothesize"。
- 组件拆分不全：只有 Qwen GPQA 有 No-Rep 单独与 TN 的对比；DeepSeek 的表 4 到 6 只有 base 与 +TN。No-Rep 单独在 BF16 上反而 token +5.3%、正确数 172 到 170。
- 超参 B 没有敏感性曲线，所有表是单个 B（GPQA 两档）。

**需要警惕的点**
- Qwen3.6-27B 的 W4A4 量化方法、校准集没有写（DeepSeek 的 W4A4 是 "ModelSlim build"，W4A8 是官方版本）。
- 单次贪心运行，作者承认在其服务栈上贪心不可逐位复现；Qwen 上 173 对 BF16 的 172 只差一题。
- 只测 Ascend NPU + vLLM v1；没有端到端计时。
- 没有与 Lotfi 的 logit 惩罚、RTAQ、loop rescue 的直接对比（我读了正文表格，没有看到）。
- 式 6 在 arXiv HTML 里渲染被截断，翻译里按 PDF 的三个分支与 §4.2 伪代码重建。

**同类对比 / novelty**
同 bucket（ptq）里 resolver 列出的近邻（MXFP8 attention、MXFP4 PTQ 技术组合 [2611.32873](../MXFP4-2611.32873/README.md)、MoE 通道选择、递归模型量化、INT8-exact MXFP4、SoloQ）讲的都是"怎么量化"，与本文没有方法上的重合。真正的同类是 radar 里另一条线，"量化后推理模型的长度问题"：

| paper | radar 评分 / bucket | 与本文的关系 |
|---|---|---|
| [2606.00206](../OverthinkPenalty-2606.00206/README.md) Lotfi 等 | 8 / ptq | 高熵位置上继续词偏多；解码时给 50 个 overthinking marker 扣 logit（软），CoT 缩短 12-23%。本文的 No-Rep 可以看成把"压继续词"从 logit 侧挪到提示侧；两者没有直接对比 |
| 2606.02011 Alimaskina 等（[paper-river](../../paper-river/LoopRescue-2606.02011.org)） | 9 / low_bits | 2-bit 的重复环 / 不闭合；检测重复后提前答。本文指出它在"不重复也停不下来"时不触发 |
| 2606.25519 Lian 等（[paper-river](../../paper-river/TokenInflation-2606.25519.org)） | 9 / survey | 命名并度量 token 膨胀。本文的式 5 是它的形式化 |
| 2611.37751 RTAQ（Choi 等） | 9 / low_bits | 把终止归到约 2% 的路由专家，量化时保护（要重做量化，仅近 2-bit MoE）。本文是部署侧的互补做法 |
| s1（Muennighoff 等，arXiv:2501.19393） | 不在 radar | 本文 Think-Budget 的直接来源（budget forcing 去掉"让它多想"那半） |

本文自己的区分点：不重训不改权重、只用解码规则加提示；把"终止延迟"收成一个可测的排名特征；把 token 比当加速比做记账。但零件是旧的（budget forcing、"别复核"的提示），新的是诊断与它把两者放在"该用的位置上"。

**趋势 / timing**：ptq bucket 近一个月约 1-2 篇/天，稳定。"量化后推理模型的长度/终止"这条子线在 radar 里是 2026-05-29 起至今 5 篇（Lotfi、Alimaskina、Lian、RTAQ、本文），其中后两篇都在最近两周，在升温。本文是这条线上第一篇"不碰权重、直接可上线"的做法，值得现在读；但证据主要是估算加速和小样本准确率，建议读完后自己在目标负载上扫 B 验证，而不是直接引用 1.77x。

**工程可落地性**
- 成本：无校准、无重训，一个 logit processor 加一段提示。radar 的 calibration cost 栏是"无需重训练"，peak memory 是 unknown。
- 复杂度：核心逻辑是两行（`if in_thinking and n_thinking >= B: logits[:] = -inf; logits[think_end_id] = 0`），需要 per-request 状态（是否在思考阶段、已出多少思考 token），并把结束标记当作阶段分隔符而不是请求停止条件，还要在总生成上限里给回答预算 a_b 留出空间。
- AMD / Quark：本文不依赖具体硬件，逻辑在 vLLM 层。DeepSeek-V4-Flash 的路由专家是 MXFP4，与 MI355 的原生格式一致，所以"MXFP4 W4A4 的推理模型上多想"这个现象在 AMD 栈上值得先测一遍：只需记录平均 token、截断比例，再决定是否加 Think-Budget。我没有核实 vLLM ROCm 版本里 logit processor 的 per-request 状态接口是否与论文的 v1 引擎实现兼容，也没有核实 Quark 量化出的模型是否表现出同样的终止延迟。
- 待 PDF / 实测核查：B 与 a_b 的最优取值（论文只给"在目标负载上扫"）；Qwen W4A4 的量化流程；BF16 与量化模型在同一前缀上的终止符排名。
