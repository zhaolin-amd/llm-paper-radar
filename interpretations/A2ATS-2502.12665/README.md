# A²ATS: Retrieval-Based KV Cache Reduction via Windowed RoPE and Query-Aware VQ

arXiv:[2502.12665](https://arxiv.org/abs/2502.12665) · [PDF](https://arxiv.org/pdf/2502.12665v2) · [code](https://github.com/junhuihe-hjh/A2ATS) · cs.CL · 2025-02-18 (v2 2025-06-03) · 武汉大学 / 阿里云 / MBZUAI 等 · 许可 CC BY 4.0

检索式 KV cache 压缩：完整 KV 放 CPU，GPU 上用**跨输入共享的 key 向量量化码本**估计注意力分数、取 top-K，再在 CPU 上做稀疏注意力。两个核心点：WRoPE（去掉 key 的位置依赖，才能共享码本）和 query-aware VQ（把 VQ 目标从 key 重建误差改成注意力分数误差）。

## 导航

- [reading.org](reading.org) 中文精读（问题、方法、数字、局限）
- [paper.org](paper.org) 七拍原理故事
- [translation_zh.md](translation_zh.md) 中文全文翻译（CC-BY，可逐节翻译；含图表）
- paper-river 溯源：[中文](../../paper-river/A2ATS-2502.12665.org) / [English](../../paper-river/A2ATS-2502.12665_en.org)
- radar 数据：**无**。该论文发表于 2025-02，早于 radar 档案起点（`data/summarized/` 自 2025-11-21 起），resolver 为 `arxiv-live` 实时抓取，没有 radar 评分/摘要。

## Radar-native 分析

**Triage 状态**：未 triage（既不在 seeds 也不在 rejected）。

**同类对比 / novelty**（以下 sibling 只据标题判断，未读全文）
- 共享码本 + 估分 + top-K 这条线上，直接前作是 PQCache、ClusterKV（per-input 码本）、Quest（页级 metadata）、MagicPIG（LSH）。A²ATS 的真正增量是两点：用 pre-RoPE（WRoPE）换来*离线共享码本*，以及 H 加权的 query-aware 目标。后者本质是 Hessian/二阶矩加权 + Cholesky 白化，与 GPTQ 系的思路同源，不算全新数学，但用在 KV 检索上是新的。
- radar 里同方向的后续工作：`2610.11245` Read What Matters（query-adaptive KV 量化）、`2610.21126` Compression Does Not End at Selection（选择后的位置几何，与 WRoPE 的"位置近似"问题直接相关）、`2610.11201` PageWeaver、`2611.01715` EarlySelectKV、`2612.01782` AlignKV。建议在这些里看有没有人把 H 加权或位置去耦用到别处。

**趋势定位**：KV cache 稀疏选择 / 检索在 radar 近一个月仍有大量新工作（上面几篇 + 一批 KV 量化），方向没有降温；但本文是 2025-02 的论文，已被一年的后续工作超越，适合作为"共享码本 + query 感知度量"的基线读，而非前沿。

**工程可落地性**（含 AMD 视角）
- 辅助内存极小（每 token 每 head 一个 12-bit 索引，≈0.008× key cache），且码本是离线的，这点比 Quest/MagicPIG 好落地。
- 门槛在系统：依赖 CPU 端自写 selective-attention 内核 + 每步 GPU↔CPU 传输；小 batch (≤5) 反而更慢。在 MI300/MI355 上要换 HIP/ROCm 的 gather+top-K，并看 Infinity Fabric/PCIe 带宽、CPU 内存带宽。要进 vLLM 这类引擎，需要和 paged KV、prefix cache、GQA 对接，论文没有涉及。
- 精度：RULER 96K 仍低于全注意力约 3.5 分（79.6 vs 83.1），长生成/推理链场景未测。

**开放问题（要去看代码确认）**
1. WRoPE 只用于*选 token 的估分*，还是也进入最终注意力计算？公式 (11)–(12) 的写法偏后者，行文偏前者。
2. 码本对校准分布（FineWeb + uuid）的敏感性，代码/多语言/CoT 上是否要重训。
3. 与 PQCache/ClusterKV/Quest 的端到端吞吐对比：论文只对比全注意力。
4. 吞吐 baseline 的 "OOM at batch 22" 是否包含 offload 的全注意力基线。
5. 只测 8B/7B；GQA 比例、MLA、MoE 模型上 H 和码本如何处理，未知。
