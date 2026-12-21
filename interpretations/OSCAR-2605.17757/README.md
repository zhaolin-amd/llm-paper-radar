# OSCAR — arXiv:2605.17757

> INT2 KV cache 加 Hadamard 旋转仍然会崩，因为旋转只是把 K/V 本身抹平，没有管 attention 实际怎么用它们。OSCAR 离线算出 attention 真正"消费"的协方差：key 用 $`C_Q = Q^\top Q`$ ，value 用 $`C_S = V^\top S^\top S V`$ 。取两者的特征基，再乘上 Hadamard 和 bit-reversal 置换，得到每层固定的旋转，然后做 per-token 非对称 INT2，sink 64 个 token、最近 256 个 token 保留 BF16。
> 在 32K 生成长度、五个推理/代码任务上：Qwen3-32B 平均 74.17，BF16 74.19；GLM-4.7-FP8（358B）78.16，BF16 77.89；QuaRot-INT2 在 Qwen3 上几乎归零。配套 SGLang 的 fused Triton kernel：100K 上下文 bs=1 解码最快约 3.1×，GLM-4.7 在 bs=32 时吞吐 7.83×，对比基准都是 BF16。

## 论文

- **标题**　OSCAR: Offline Spectral Covariance-Aware Rotation for 2-bit KV Cache Quantization
- **链接**　[abs](https://arxiv.org/abs/2605.17757) · [PDF v2](https://arxiv.org/pdf/2605.17757v2) · 论文首页标有 Code / Website / RotationZoo 链接（本次未核实仓库内容）
- **作者**　Zhongzhu Zhou, Donglin Zhuang（共一）, Jisen Li, Ziyan Chen, Shuaiwen Leon Song, Ben Athiwaratkun, Xiaoxia Wu（通讯）；Together AI、悉尼大学、UIUC
- **发表**　v1 2026-05-18；本次读的是 v2（2026-11-10，NeurIPS 2026 camera-ready，46 页、38 张表）。v2 只有 PDF，没有 HTML；公式参照 v1 HTML 核对，数字一律以 v2 为准
- **许可**　CC BY 4.0，允许全文翻译

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 七拍故事：从"把 KV 抹平"到"按 attention 的消费方式选旋转基" |
| 中文伴读 | [reading.org](reading.org) | 精读两个目标协方差的推导、frozen-error surrogate 定理的假设，以及 serving 路径 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | v2 全文翻译（CC BY 4.0），覆盖正文、附录 A–E 和 NeurIPS checklist，含图 1–10、表 1–38；原文前后矛盾处以译注标出 |
| 溯源倒读 | [中文](../../paper-river/OSCAR-2605.17757.org) · [English](../../paper-river/OSCAR-2605.17757_en.org) | KIVI → QuaRot → SpinQuant → RotateKV → OSCAR：旋转目标从"重建 KV"变为"保 attention 输出"（2026-05 基于 v1 生成；本次修正了其中"RULER 128K 也稳"的说法） |

## Radar 记录

- **本地有评分**：[digests/2026-05-18.md](../../digests/2026-05-18.md#p-2605-17757)，数据在 `data/summarized/2026-06-01.json`。
- composite **10**，bucket `kv_cache`，topic_relevance 5，practicality 5，未触发 hard gate。
- radar 的摘要和数字来自 v1。v2 改了一些数字：Qwen3-8B 与 BF16 的差距从 1.42 变为 1.21，大 batch 吞吐从"最高 7×"变为 7.8×，bs=1 从 3× 变为 3.1×。v2 还补了 Kitty/KIVI 的对比表（表 1）、TurboQuant 基线和残差对角性检验，致谢里说这些是应审稿意见加的。

## 同类对比 / novelty

| 工作 | 和 OSCAR 的差别 |
|---|---|
| QuaRot / Saw-INT4（Hadamard 类） | 数据无关的旋转，只把通道幅度拉平。表 2 中 QuaRot-INT2 在 Qwen3-4B/8B/32B 上平均只有 1.40 / 10.14 / 7.90。Saw-INT4 精度接近 BF16，但用的是 4.25 BPE |
| SpinQuant | 学出来的旋转，目标仍是重建。论文称它在 INT2 下会崩，但正文没有给出 SpinQuant 的 INT2 数据 |
| 表 4 消融："对角化哪个矩阵"才是关键 | Qwen3-8B 上，同样的流程把目标从 $`C_Q/C_S`$ 换成 $`K^\top K/V^\top V`$ ，平均从 70.01 掉到 31.12；只用 Hadamard 是 32.82。去掉 Hadamard 后是 51.74，说明特征基和 Hadamard 缺一不可 |
| [Kitty 2511.18643](../../paper-river/Kitty-2511.18643.org)、KIVI | 按通道提精度 + 残差 buffer。Kitty 和 OSCAR 是**同一个 Together AI 团队**（Xiaoxia Wu、Jisen Li、Donglin Zhuang、Zhongzhu Zhou 等）。论文说手上没有这些方法的 paged/fused kernel，所以表 1 只在 AIME25 上引用已报告的数字：Qwen3-8B 上 Kitty 59.67、OSCAR 66.67。附录表 36 用 Kitty 的官方 HF 协议在同一套 harness、4K 上限下各跑一次，GPQA 上 OSCAR 43.37，低于带 32 token sink 的 KIVI* 46.43 和 Kitty 43.88；HumanEval 上和 Kitty 持平（87.80）。在短生成、同一 harness 的设置下，OSCAR 并不比通道级方法明显更好 |
| TurboQuant（2504.19874） | 随机旋转 + Lloyd-Max + QJL 残差。关掉混合精度后 3.25 BPE，Qwen3-4B 掉 43.90 分；只跑了一次 |
| [MixKVQ 2512.19206](../MixKVQ-2512.19206/README.md) | 两者是同一个洞察的两种落地。MixKVQ 用 $`\mathbb{E}\vert Q_d\vert`$ 给 key **通道**打分、分配不规则的混合精度；OSCAR 用完整的 $`Q^\top Q`$ 旋转到它的特征基、保持统一 INT2 布局。MixKVQ 的打分可以看作 OSCAR 目标协方差的对角近似（我的判断）。OSCAR 晚出但没有引用 MixKVQ |
| [OScaR 2605.19660](../../paper-river/OScaR-2605.19660.org) | 晚一天，同名同赛道：INT2 KV + Canalized Rotation + Omni-Token Scaling，认为瓶颈在 token norm 不平衡，而不是旋转目标。两篇互不引用 |
| [KVarN 2606.03458](../../paper-river/KVarN-2606.03458.org) | 后续：Hadamard + K/V 双轴方差归一化，同样针对 2-bit 推理任务，有 vLLM 实现，不需要校准 |

**真正新的部分**：把"旋转应该对齐 attention 统计量而不是 KV 本身"这个目标说清楚了，并在 frozen diagonal residual 假设下证明特征基最优（定理 1）。附录给出实测残差的对角能量占比，key 98.4%、value 95.5%，支撑这个假设。

**理论和实际部署的配置不一致**：定理 1 证明的最优解是**只用特征基 U**。但附录表 28 中，Qwen3-4B 只用 U 时 GPQA 从 64.95 掉到 30.98，必须再乘 Hadamard。而 Hadamard 会把各通道的重要性重新拉平，部分抵消定理依赖的"按特征值对齐"。所以定理解释的是"选哪个协方差"，不能解释最终配方为什么有效。

**不新的部分**：用激活二阶矩选变换基本身（GPTQ/QuIP、WUSH、SVD-LLM 一类）是标准做法；value 侧的 $`C_S`$ 是"启发式定义"，论文原话。

## 实验与工程可落地性

**主结果**（表 2，32K 生成，五任务平均，μ 为 5 个 seed 的平均，GLM 为 3 次）：

| 模型 | BF16 | Saw-INT4 (4.25) | TurboQuant (3.25) | QuaRot-INT2 (2.25) | OSCAR |
|---|---|---|---|---|---|
| Qwen3-4B-Thinking-2507 | 75.64 | 73.11 | 31.74 | 1.40 | 71.86（−3.78） |
| Qwen3-8B | 70.84 | 69.97 | 56.88 | 10.14 | 69.63（−1.21） |
| Qwen3-32B | 74.19 | 74.43 | 71.99 | 7.90 | 74.17（−0.02） |
| GLM-4.7-FP8 358B | 77.89 | 77.95 | 78.15 | 75.14 | 78.16（+0.27） |

**长上下文是最大的短板**（表 3，RULER-NIAH）：

| 模型 | 方法 | 32K | 64K | 128K |
|---|---|---|---|---|
| Qwen3-4B-Thinking | BF16 | 99.3 | 85.3 | 81.0 |
| Qwen3-4B-Thinking | OSCAR | 87.6 | 61.9 | **39.5** |
| Qwen3-8B | BF16 | 97.3 | 79.2 | 78.2 |
| Qwen3-8B | OSCAR | 86.3 | 61.9 | **45.0** |

- 小模型到 128K 只剩 BF16 的一半左右，摘要只写了"远好于 QuaRot"（QuaRot 在 128K 是 0）。GLM-4.7 上三种方法都接近满分，区分不出差别，而且只跑了一次。
- 主表的"近无损"是在 32K 生成长度下测的，到 128K 检索就不成立了。部署长上下文 RAG 或 agent 之前，要先在自己的场景上测。

**位宽口径要看清**：
- BPE 是在 **128K 上下文**下摊算的，sink/recent 的 BF16 占比很小。上下文越短，有效位宽越高。
- 表 2 的 BPE 列对所有模型都写 2.28，但脚注 2 说 Qwen3-8B/32B 用的是 G=64，实际是 **2.53 BPE**。8B/32B 的"近无损"是在 2.53 bit 下取得的，表里的标注有误导。
- 和 Saw-INT4（4.25）、TurboQuant（3.25）比，位宽不相等，好在方向对 OSCAR 不利，所以这个不影响结论。
- 在实际评测的 32K 上下文下，同一配置是 2.38 BPE（表 1）。4K 的 GSM8K 对比里存储位宽是 3.55 BPE。
- 同一模型的 BF16 基准在不同表里对不上：AIME25 在表 1 是 66.00 / 72.59（Qwen3-8B / 32B），在表 2 是 70.00 / 68.67。Qwen3-4B 默认配置的均值在表 2/5、6、7 里分别是 71.86、70.59、71.01。按 32K 采样的方差，1–3 分的差距都在噪声之内，所以"32B 与 BF16 打平"这类结论只能读成"差距小于噪声"。
- 主表的 QuaRot-INT2 **没有** BF16 sink/recent 窗口和裁剪，所以表 2 里 OSCAR 对它的巨大优势，有一部分来自窗口保护。公平的对照是表 4 的 matched Hadamard（同样带窗口和裁剪）：32.82 对 70.01，差距依然很大。

**校准成本很低**：
- 每个模型只跑一次校准，用约 8878 个 token 的 MMLU/GPQA 式数据，dump 每层 Q/K/V，求特征分解。
- 裁剪比例 $`(c_K, c_V) = (0.96, 0.92)`$ 由校准数据导出，不按任务调。表 6 显示它离网格最优只差 0.15 分。
- 论文只说一次前向加每层两个 128×128 的特征分解，没有报具体耗时和显存。
- 表 7：换成 2K token 或 WikiText 校准，平均分在 68–71 之间。默认的 GPQA 8K 最好（71.01），而 GPQA 本身也是评测任务之一，有轻微同源之嫌。

**系统侧可以直接用**：
- 旋转矩阵每层一对，同层所有 KV head 共享，在 RoPE 之后施加。
- $`R_V`$ 离线折进 $`W_V/W_O`$ ，零开销。 $`R_K`$ 因为夹在 RoPE 之后折不进权重，要在 kernel 里在线乘到 q 和 k 上。论文称这部分开销被 decode kernel 掩盖了。
- 存储是统一的 INT2 paged 布局，兼容 prefix caching。只多一个 BF16 段的 attention kernel，复用 split-K merge。
- 表 8：Qwen3-8B 在 bs=1 时单步 decode 从 9.9 ms 降到 8.0 ms，量化写入每步约 0.5 ms。
- 表 9：32 并发、8K 输入下，吞吐是 BF16 的 1.45×，略低于 QuaRot-INT2，因为多了 BF16 段。

**AMD / Quark 视角**：
- 这是近期 INT2 KV 方案里最适合 serving 的一类：固定布局、无稀疏 outlier、无通道路由，只多一个在线 $`d\times d`$ 的 key 旋转。
- kernel 是 Triton 写的，移植到 ROCm Triton 的门槛相对低。
- 离线部分（求 $`C_Q/C_S`$ 的特征基和裁剪比例）可以作为 Quark 的 KV cache 校准算法来实现，产出每层的 $`R_K, R_V`$ 和 $`\tau`$ 。 $`R_V`$ 折进权重导出即可，推理引擎只需支持 $`R_K`$ 和 INT2 paged KV。
- 只验证了 GQA；GLM-4.7 是 MoE，但 attention 也是 GQA。MLA 没有测。

## 趋势定位

- **2026-05 前后 INT2 KV 突然变密**：OSCAR（05-18）、OScaR（05-19）、OCTOPUS（2605.21226，已入 seeds），随后 KVarN（06-02）。几篇都押注"旋转/变换 + 统一低比特布局"，而不是 KIVI/Kitty 式的通道混合精度。
- **到 2026 下半年主流又往 4-bit/NVFP4 收**：ScaleShift、BiTonic、ZenMargin、Pre-RoPE offset 都是 4-bit 量级，因为有硬件 FP4 支持。INT2 KV 仍是"内存换精度"的极端点。
- OSCAR 是这批里系统最完整的：有 SGLang/vLLM 集成，测到了 358B。值得作为 INT2 KV 的参考实现来读。

证据范围：只限 radar 归档和本文的相关工作章节，没有做全网引用检索。

## Triage 结论

**已接受为 seed**：`seeds.yaml` 第 37 行，`name: OSCAR, category: low_bits`，备注 "offline spectral covariance-aware rotation, INT2 KV-cache"。注意分类写的是 `low_bits`，不是 `kv_cache`；同名的 OScaR（2605.19660）也已接受，在第 54 行，分类是 `kv_cache`。
