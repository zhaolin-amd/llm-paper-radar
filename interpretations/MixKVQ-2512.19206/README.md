# MixKVQ — arXiv:2512.19206

> 2-bit KV 量化在长 CoT 推理上掉点严重，问题集中在 key cache 少数 outlier 通道。MixKVQ 给每个 key 通道打分 $`\mathcal{A}_d = \mathcal{I}_d \cdot \mathcal{S}_d`$ （query 在该通道的平均幅度 × key 该通道的量化 scale），按两个阈值把通道分成 BF16 / UINT4 / UINT2 三档；value 统一 2-bit per-token。
> DeepSeek-R1-Distill-Qwen-32B 上，有效 2.3 bit 时四个推理基准平均 66.04%（BF16 67.84%，KIVI-KV2 58.89%，RotateKV-KV4 64.51%）。代价是阈值要在 GSM8K 上用 Optuna 跑 30 次 trial 按模型搜，吞吐只和 FP16 比过（Llama2-13B，2.63–2.81×）。

## 论文

- **标题**　MixKVQ: Query-Aware Mixed-Precision KV Cache Quantization for Long-Context Reasoning
- **链接**　[abs](https://arxiv.org/abs/2512.19206) · [PDF v1](https://arxiv.org/pdf/2512.19206v1) · 未见公开代码
- **作者**　Tao Zhang, Ziqian Zeng（通讯）, Hao Peng, Huiping Zhuang, Cen Chen（华南理工、北航、琶洲实验室）
- **发表**　2025-12-22 arXiv v1；据 lineage 检索已被 ACL 2026 接收（2026.acl-long.326，未逐字核对正式版）。本次读的是 arXiv v1 HTML 全文 + PDF
- **许可**　CC BY 4.0，允许全文翻译

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 七拍故事：从"量化误差大的通道该保"到"query 不看的通道误差再大也不要紧" |
| 中文伴读 | [reading.org](reading.org) | 精读 salience score 的推导、三档阈值、lazy update 与 GQA/RoPE 下的实现细节 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | 全文翻译（CC BY 4.0），覆盖正文、附录 A–G、表 1–8 和图 1–7 |
| 溯源倒读 | [中文](../../paper-river/MixKVQ-2512.19206.org) · [English](../../paper-river/MixKVQ-2512.19206_en.org) | LLM.int8() → SmoothQuant/AWQ → KVQuant/KIVI/SKVQ → KVTuner/PM-KVQ/MixQ → MixKVQ；后续 RateQuant、ReadKV、CoMixKV 引用它，PN-Mix 独立得到相近打分 |

## Radar 记录

- **本地有评分**：[digests/2025-12-22.md](../../digests/2025-12-22.md#p-2512-19206)，数据在 `data/summarized/2025-12-22.json`。
- composite **9**，bucket `kv_cache`，topic_relevance 5，practicality 4，未触发 hard gate。
- 评分时只看了摘要，`largest model tested` 记为 unknown、speedup 记为"未报告"。全文实际是：最大 32B（R1-Distill-Qwen-32B），吞吐 2.63–2.81×（对 FP16，Llama2-13B-chat）。
- 归档里已有三条 lineage 把它列为前序或同期：[PN-Mix 2610.19605](../../paper-river/PN-Mix-2610.19605.org)、[ReadKV 2610.11245](../../paper-river/ReadKV-2610.11245.org)、[RateQuant 2605.06675](../../paper-river/RateQuant-2605.06675.org)（另有 [ARKV](../../paper-river/ARKV-2603.08727.org) 把它当作后续延伸）。

## 同类对比 / novelty

| 工作 | 和 MixKVQ 的差别 |
|---|---|
| KIVI（ICML'24） | MixKVQ 的骨架就是 KIVI：key per-channel、value per-token、group size 32、FP 残差窗口 R=128。差别只在 key 通道的位宽不再统一。表 3 里 MixKVQ 用 2.3–2.7 bit 超过了 KIVI-KV4 |
| KVQuant（NeurIPS'24） | 同样把 outlier 存成稀疏 FP，但按数值大小挑、而且离线校准。表 3 中 KVQuant-KV2 在 AIME 上全部是 0，比 KIVI-KV2 差得多，疑似没开 non-uniform/pre-RoPE 等完整配置（论文没说明），这一列的参考价值有限 |
| KVTuner（ICML'25） | 按层离线分配 K/V 位宽。附录 B 指出它把"不重要层"整层压到 K2V2，但这些层里仍有 outlier 维度。MixKVQ 换到通道粒度、在线决定 |
| PM-KVQ（2505.18610） | 同样面向 long-CoT、做混合精度，被论文引用为"按误差分配"的代表，**但没进实验对比**。它是最直接的对手，这块对比缺失 |
| [Kitty 2511.18643](../../paper-river/Kitty-2511.18643.org) | 早一个月，同样把少量 key 通道提到 4-bit、其余 2-bit，并且做了 page 布局加 Triton kernel，报告 2.1–4.1× 吞吐。MixKVQ **没有引用 Kitty**。两者的区别在打分：Kitty 只按 key 的敏感度，MixKVQ 乘上 query 幅度，另外多一个 BF16 档 |
| ThinK（2407.21018，key 通道剪枝）/ AWQ | 不是 MixKVQ 的引用，是我的判断：用 $`\vert Q_d\vert`$ 加权 key 通道，本质上就是 ThinK 的 query 驱动通道打分，或者把 AWQ 的"激活幅度 × 权重误差"搬到 Q·Kᵀ 上。所以"query-aware"这个点的新意有限 |
| 后续：[PN-Mix](../../paper-river/PN-Mix-2610.19605.org)、[ReadKV](../../paper-river/ReadKV-2610.11245.org)、[DEFECT 2612.22714](../../digests/2026-12-14.md#p-2612-22714) | PN-Mix 改用 RoPE 成对范数来选通道。ReadKV 在读的时候按当前 query 临时决定精度，而不是写的时候就定死。DEFECT 用 query energy 给 pre-RoPE 二维 codebook 的重建误差加权，2.13 BPE |

真正新的部分很窄：在"按通道给 key 混合精度"的已有框架上，把打分从 $`\mathcal{S}_d`$ 改成 $`\mathcal{I}_d \cdot \mathcal{S}_d`$ ，再加一个 BF16 档。依据是图 3：query 幅度和 key scale 的 Pearson 相关系数只有 0.16。

消融（表 6）只在 AIME 上做：只用误差打分时 R1-Qwen-14B 53.33 vs 60.00、R1-Llama-8B 33.33 vs 40.00。AIME 2024+2025 一共 60 题，差 6.67 分就是 4 道题，而且是单次 pass@1，温度 0.6。

## 实验与工程可落地性

**主结果**（表 3，pass@1，AIME 24-25 / MATH500 / GPQA-D / LiveCodeBench 平均）：

| 模型 | BF16 | KIVI-KV4 | KIVI-KV2 | RotateKV-KV4 | KVTuner | MixKVQ |
|---|---|---|---|---|---|---|
| R1-Distill-Llama-8B | 53.77 | 49.16 | 43.11 | 49.45 | 49.02 (C3.25) | **51.89 (C2.7)** |
| R1-Distill-Qwen-14B | 64.73 | 61.39 | 55.41 | 61.73 | 55.40 (C2.90) | **63.10 (C2.3)** |
| R1-Distill-Qwen-32B | 67.84 | 63.83 | 58.89 | 64.51 | 61.11 (C2.91) | **66.04 (C2.3)** |

- **LongBench**（表 4，Mistral-7B-v0.3 / Llama-3.1-8B，C2.7）：53.68 / 53.71，BF16 是 53.84 / 54.00，基本无损。
- **R1-Qwen-7B 更敏感**（附录 C、表 8）：需要 3.4 bit，平均 48.49，BF16 52.06。
- **"plug-and-play / tuning-free"要打折扣**：阈值 $`(\tau_{BF16}, \tau_{INT4})`$ 每个模型都要在 GSM8K 上用 Optuna TPE 跑 30 次 trial 搜出来，取值也各不相同（8B 是 (1.44, 0.79)，32B 是 (1.85, 1.58)）。实际校准成本是"每个模型跑 30 次 GSM8K 评测"，不是零。
- **14B 的阈值让 UINT4 档为空**：R1-Qwen-14B 选的是 $`(\tau_{BF16}, \tau_{INT4}) = (1.52, 1.60)`$ ， $`\tau_{BF16} \lt \tau_{INT4}`$ ，按论文的分档规则没有通道落进 UINT4，实际只剩 BF16 / UINT2 两档。论文没解释这一点。
- **$`\mathcal{I}_d`$ 的定义前后不一**：§4.2 写的是"当前窗口内 query 幅度的平均"，附录 D.2 写的是"每步累加的全历史 running accumulator"。复现时要先确定用哪个。
- **阈值是绝对值，不是 top-k 比例**：BF16/INT4 通道数随 head、随时间变，KV 显存不是固定预算，paged allocator 很难预留。按 R 个 token 一个 block 重新选通道，每个 block 的 BF16 通道集合都可能不同。
- **有效位宽的口径**：式 (17) 只对通道位宽求平均。group 的 scale/zero、稀疏 BF16 的索引、FP 残差窗口有没有算进去，论文没说，2.3 bit 可能偏乐观（待核实）。
- **效率证据偏弱**：
  - 吞吐实验用的是 Llama2-13B-chat + ShareGPT，不是表 3 的推理模型，也只和 FP16 比，没和 KIVI 的 kernel 比。
  - 没有报单步 decode latency。Limitations 里承认张量变换开销"不可忽略"，也还没接入 vLLM。
  - 通道选择占每层时间的 2.17%（表 7，R1-Qwen-7B）。
- **适用范围**：只验证了 GQA，明确不支持 MLA（DeepSeek-V3/R1 原生模型就是 MLA）。打分在 RoPE 之后算，GQA 下把同组 query head 的幅度聚合起来。
- **AMD / Quark 视角**：
  - 三档混合精度加稀疏 BF16 通道，需要专门的 decode attention kernel。在 ROCm 上至少要分别处理 UINT2/UINT4 两种 packed 布局，外加一条稀疏 BF16 的 gather 路径。
  - 相比之下，Kitty 把混合精度拆成两个统一 2-bit 张量的做法更接近能落地的形态。
  - 如果只想要"query 加权选通道"这个思路，可以把 $`\mathcal{I}_d\cdot\mathcal{S}_d`$ 当作 Kitty 或 KIVI-style 通道提升的打分函数单独借用。

## 趋势定位

`kv_cache` 桶近一个月一直保持每天 1–4 篇。

方向上有两点：
- **主流在转向**：2026 下半年的 kv_cache 高分论文（ScaleShift、BiTonic、ZenMargin、Pre-RoPE offset 等）大多是固定 4-bit / NVFP4，加上旋转或去均值，偏 kernel 友好，离 MixKVQ 这种"通道级不规则混合精度"越来越远。
- **query-aware 本身在延续**：PN-Mix、ReadKV、DEFECT 都在 2026 年 10–12 月继续这条线，并把它推向"读时决定"和 pre-RoPE 成对结构。

结论：MixKVQ 值得作为"query 加权打分"这一思路的起点来读，不值得照搬它的系统设计。

证据范围：只限 radar 归档里的条目和已有 lineage，没有做全网引用检索。

## Triage 结论

尚未 triage（不在 `seeds.yaml`，也不在 `rejected.jsonl`）。
