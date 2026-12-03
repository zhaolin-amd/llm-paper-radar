# ScaleSweep — Accurate NVFP4 PTQ of LLMs via Block Scale Initialization

arXiv:2606.07618 · Li Lin, Xiaojun Wan · cs.LG/cs.AI/cs.CV · 提交 2026-05-30（公开较晚，编号 2606.07618）
[abs](https://arxiv.org/abs/2606.07618) · [pdf](https://arxiv.org/pdf/2606.07618v1) · 无官方代码链接

一句话：NVFP4 的 FP8 block scale 默认用 AbsMax（或 4/6）选，离"FP32 最优 scale 再量化成 FP8"还有明显差距。ScaleSweep 推导出最优 FP8 scale 在 MSE / WMSE 目标下的上下界，把穷举范围压到 FP8 bit-pattern 空间里的一小段邻域，再在其中选目标最小的候选。可直接套在 RTN / GPTQ 上。

## 导航
- [中文翻译（全文，CC BY 4.0）](translation_zh.md)
- [中文精读](reading.org) · [原理与故事](paper.org)
- paper-river 溯源：[zh](../../paper-river/ScaleSweep-2606.07618.org) · [en](../../paper-river/ScaleSweep-2606.07618_en.org)
- radar 数据：**无**。该论文从未进入流水线（见下），本目录是手动入档，`data/summarized/` 里没有它的评分与摘要。

## Radar-native 分析 (D)

**Triage 状态 / 入档原因**：未 accept / reject，未进 seeds。流水线漏抓：arXiv 记录的 submittedDate 是 2026-05-30，但编号 2606.07618 远大于同日其他论文（2606.00xxx–02632），说明被晚放出；而 5/30 当天的抓取窗口在 5/31 因 429/超时写成 0 篇，6/8 补跑时这篇尚未公开，之后没有再回补。因此没有 radar 评分、bucket、摘要。以下全部来自论文正文与档案内同类论文的摘要。

**核心结论（已对照正文）**
- 模型：Llama-3.1-8B-Instruct、Llama-3.2-3B-Instruct、Qwen3-8B、Qwen3-4B，共 4 个，最大 8B，无 MoE，无 70B 以上。
- 三种设置：WA（权重+激活）、WAKV（再加 KV cache）、WAKVQ（再加 query states），全部 NVFP4。RTN 和 GPTQ（LDLQ，静态 act-order）两条流水线。
- WA 下 Qwen3-8B 恢复率 99.50%；WAKV 下相对基线提升约 1–2 pp；WAKVQ 下 Llama-3.2-3B 至少 93%，Qwen3-4B 至少 94.5%（摘要里的 "93%" 是最差模型的下限）。
- 量化误差：MSE 目标下与"最优 FP32 scale 经 FP8 量化"的相对差距在几乎所有层 < 10%，多数情况下甚至优于该 FP8 量化后的最优 scale。
- 开销：Triton 原型，RTX PRO 6000 Blackwell，hidden 8192，ScaleSweepMSE 与 vLLM 默认 NVFP4 量化算子延迟几乎相同，WMSE 版本约 1.37× 延迟。算子是 memory-bound，作者称可通过融合进一步优化（未实现）。

**需要警惕的点**
- "consistently outperforms"（摘要）有反例，见 Table 8/9：Qwen3-8B WAKV GPTQ 里 ScaleSweep 96.04% 低于 AbsMax 97.29%；Qwen3-4B WA 下 4/6 在 RTN 与 GPTQ 都优于 ScaleSweep；Llama-3.1-8B WA RTN 里不带权的 MSE 变体（97.41）高于带权的（96.03）。
- 界的证明强度不同：不带权 MSE 的界是定理（依赖块大小 16 与 E4M3）；带权 WMSE 的下界（偏移 −8）是经验启发式，不是定理。
- 精度是模拟量化（L40），延迟只测量化算子，不是端到端；batch < 128 的延迟数据附录自己标注了不准。
- 基线只有 AbsMax 和 4/6（Four Over Six）。正文未引用也未对比 ScaleSearch、SOAR、SoScale、H-Scale、Replay the Curvature（均已在本档案，见下）。"领先现有方法" 只对这两个启发式成立。
- 摘要说 "first to derive lower and upper bounds"，这是它与同类的主要区分点；但 radar 内同类论文的摘要里没有提到类似的界，我没有读它们的正文，所以不能断言它们没有。
- 单次校准（128×2048 RedPajama），无多 seed、无置信区间。WA 设置里基线本来就强，增益很小；WAKV/WAKVQ 的 1–3 pp 是主要卖点，但 KV 和 query 都用 NVFP4 在实际部署中不常见。
- 校准数据实验（Table 4）：换成 GSM8K 训练集后 GSM8K 涨约 3 pp，其他四个基准基本不变，说明增益部分来自任务分布匹配。
- 论文把激活和 value cache 也纳入同一套 sweep（图 4/6 的误差分析覆盖了这些张量），所以 1.37× 是在线量化算子上的代价；WMSE 的权重如何得到我没有核实，见下方待核查。
- 局限：仅 NVFP4，未验证 MXFP4（E8M0 scale，候选集和界的推导都不同）。

**同类对比 / novelty**（同为 NVFP4/MXFP4 scale 选择，来自 radar 摘要，未读原文）
- 2605.12464 *Search Your Block Floating Point Scales!*（ScaleSearch）：用 mantissa 位在 microscaling 里细搜 scale，NVFP4 上误差降 27%。最直接的前作，ScaleSweep 与它的差别是给出界并缩小范围，是否更优没有对比。
- 2605.12245 *SOAR*：闭式联合优化 global + block scale，并把量化 scale 与反量化 scale 解耦搜索。同样是 NVFP4 scale，目标不同。
- 2611.16426 *SoScale* 与 2608.28113 *H-Scale*：Hessian 加权选 scale code，成本更高（需 Hessian 与 GPTQ 回填），都在 W4A4 / W4A16 的权重侧。
- H-Scale 的 HTML 没有引用 ScaleSweep / ScaleSearch / SOAR，方法（FP8 scale 附近开窗 + 对角 Hessian 加权）与 ScaleSweep 的 WMSE 变体几乎相同，更像独立撞车而不是借鉴。
- 2609.36654 *Replay the Curvature*（Schur Replay）：在 GPTQ 内重放更新后再给 block scale 打分，397B MoE 上验证。
- 2512.02010 *Four Over Six*：ScaleSweep 的直接对比基线。
- ScaleSweep 的独特点：只看 FP8 scale 离散集合并给出可证明的搜索窗口，因此没有校准开销；弱点是目标是纯 MSE / WMSE，不带下游任务信号，没有与 GPTQ-式回填的耦合。

**趋势 / timing**：本档案里 NVFP4/MXFP4 的 scale 选择类论文 2026-05 起集中出现（ScaleSearch、SOAR、Four Over Six、MixFP4、H-Scale、SoScale、Replay the Curvature），方向很热但边际收益在缩小，同类方法在 99% 恢复率附近挤在一起。ScaleSweep 的 WAKVQ 设置（把 query 也量化）与多数同类不同，不是同一赛道的直接可比。

**工程可落地性**：
- 产物仍是标准 NVFP4 payload + FP8 scale，推理路径不变；校准一次。不需要 Hessian 回填。
- 在线激活量化时才有额外延迟（上述 1.37×，Triton 原型，非融合）。
- 与 AMD / Quark：论文只做 NVFP4（E4M3 scale + 全局 FP32 scale）。MXFP4 的 scale 是 E8M0 的纯指数，候选就是相邻整数指数，窗口更小，上下界推导不能照搬。Quark 若要用，权重侧离线选 scale 是安全的，可以直接对比 AbsMax；激活侧在线 sweep 的收益与成本在 MI355 上未知。
- 待 PDF 核查：附录里界的推导是否依赖 NVFP4 的 E4M3 具体码点（决定能否迁到 MXFP4）；WMSE 的权重是怎么得到的；Table 7 的完整延迟数据。
