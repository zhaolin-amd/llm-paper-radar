# SQuant — arXiv:2202.07471

> 无数据量化（DFQ）能否既准又快？SQuant 把 AdaRound 式的 Hessian 加权舍入目标，在“各输入通道自相关近似相等”的假设下化简为纯权重的离散目标 CASE（每个 kernel / 输出通道的有符号舍入误差和 ≤ 0.5），用 rounding + top-k flip 求解，不需要任何数据和反传。ResNet18 W4A4 ImageNet Top-1 66.14（ZeroQ 19.09、DSG 34.53、GDFQ 60.60；同一套 BN-based 激活量化），整网量化 84 ms（A100，逐层时间求和），对比 ZeroQ 38 s、GDFQ 1.7 h。

## 论文

- **标题**　SQuant: On-the-Fly Data-Free Quantization via Diagonal Hessian Approximation
- **链接**　[arXiv abs](https://arxiv.org/abs/2202.07471) · [PDF](https://arxiv.org/pdf/2202.07471) · [代码 clevercool/SQuant](https://github.com/clevercool/SQuant)
- **作者**　Cong Guo, Yuxian Qiu, Jingwen Leng, Xiaotian Gao, Chen Zhang, Yunxin Liu, Fan Yang, Yuhao Zhu, Minyi Guo（上海交大 / 上海期智研究院、MSRA、阿里达摩院、清华 AIR、Rochester）
- **发表**　2022-02-14，所读版本 v1（全文含附录 A/B，18 页），ICLR 2022
- **许可**　CC BY 4.0（arXiv abs 页标注）

## 解读导航

| 角度 | 文件 | 内容 |
|---|---|---|
| 原理故事 | [paper.org](paper.org) | 从“DFQ 要么快要么准”的困境讲到把 Hessian 拆成 E/K/C 三层、最终只剩“误差和别跑偏”这一条规则 |
| 中文伴读 | [reading.org](reading.org) | 逐段精读 §2.3–§3.4 的推导链、附录 A.1 的三条近似假设与 A.3 的近似精度验证 |
| 中文翻译 | [translation_zh.md](translation_zh.md) | CC BY 4.0，全文翻译（正文 + 附录 A/B），表格数字与公式照录，图从 PDF 裁剪 |
| 溯源倒读 | [中文](../../paper-river/SQuant-2202.07471.org) · [English](../../paper-river/SQuant-2202.07471_en.org) | OBD/OBS → AdaRound 的 Hessian 舍入线 × DFQ/ZeroQ/GDFQ 的无数据线，在 SQuant 交汇；向后接 LLM 时代的 calibration-free PTQ |

## Radar 记录

- **无本地评分**：2022 年论文早于 radar 起始日期，`resolve_paper.py` 走 arXiv live 拉取元数据（`arxiv-live`），无 composite / bucket。
- 注意：按名字 `SQuant` 解析时，resolver 模糊匹配到了 MASQuant（arXiv:2603.04800，多模态 SmoothQuant 变体），与本文无关；需用 id `2202.07471` 解析。
- 按 radar 字段口径手工补齐（来自原文，非 scorer 输出）：
  - format/method：per-channel 对称/均匀权重量化 + data-free 舍入（CASE flip）；激活用 DFQ 的 BN-based 宽范围 per-tensor RTN
  - largest model tested：ResNet50 / InceptionV3（CNN，ImageNet）；无 Transformer / LLM 实验
  - calibration cost：0 数据；ResNet18 整网 84 ms、单层平均约 3–4 ms（A100）
  - inference perf：无（只改舍入方向，不改量化格式，推理 kernel 与 RTN 相同）
  - peak memory：只需单层权重 + 一个同形状扰动张量

## 同类对比 / novelty

**核心推导**：AdaRound 的逐输出通道目标 $`\Delta W_{m,:}\,\mathbb{E}[xx^T]\,\Delta W_{m,:}^T`$ 需要数据来估计 $`\mathbb{E}[xx^T]`$ 。SQuant 把它近似为 $`E + K + C`$ （对角 + kernel 块常数 + 全局常数），再把三个系数直接丢掉（式 6→8），得到只含权重扰动的目标：

```math
\sum_{n,i}\Delta W_{m,n,i}^2 + \sum_n(\sum_i \Delta W_{m,n,i})^2 + (\sum_{n,i}\Delta W_{m,n,i})^2
```

第一项就是 RTN；后两项要求每个 kernel、每个输出通道的**有符号误差和**落在 $`[-0.5, 0.5]`$ ，用“翻转同号且扰动最大的 top-k 个元素”精确达到（附录 B.2 证明 top-k 是 E&K 组合下的唯一解）。

我的理解（非论文原话）：C 项本质上是“各输入均值相同”时的 bias correction —— DFQ（Nagel 2019）修正 $`\Delta W\,\mathbb{E}[x]`$ 需要 BN 统计量，SQuant 假设 $`\mathbb{E}[x]`$ 各通道相同，于是只要让 $`\sum \Delta W`$ 近零即可，无需任何统计量。K 项是同一思路在卷积 kernel 内部（同一 feature map 被 K 个权重扫过，相关性近似相等）的细化，这是对 CNN 真正有效的部分。

| 对比对象 | 与 SQuant 的具体差异 |
|---|---|
| AdaRound（Nagel 2020，ICML 2020） | 同一 Hessian 舍入目标，但用真实数据 + 梯度优化连续松弛；SQuant 用假设替换数据。表 5：ZeroQ/DSG 合成数据喂 AdaRound，W4A32 ResNet18 63.86 / 66.87，SQuant 69.75 |
| DFQ（Nagel 2019） | 同为真正无数据，但用 weight equalization + bias correction，舍入仍是 RTN；W4A4 ResNet18 0.10 |
| ZeroQ / DSG / GDFQ | 用 BN 统计量反推合成数据再校准 / 微调，耗时 38 s – 数小时；SQuant 不生成数据 |
| CafeQ（radar 2511.19705，composite 8） | LLM 时代的 calibration-free + adaptive rounding，Gemma 2 9B W3/W4，用数据无关代理损失 + 学习结构化变换；SQuant 是“只调舍入方向”的更早、更轻版本 |
| ReRound（radar 2608.11045，hard-gate） | 同样针对 calibration-free 舍入的“中点模糊”，但用条件 diffusion 模型预测舍入方向，成本远高于 SQuant 的 top-k |
| DualQuant（radar 2610.13767，composite 9） | calibration-free W4A4，最小化权重重建 MSE 并顺带导出激活缩放；解决的是 LLM 激活离群值，SQuant 完全不处理激活 |

## 实验与工程可落地性

**关键实验（全部是 ImageNet CNN）**

| 设置 | ResNet18 | ResNet50 | InceptionV3 | SqueezeNext | ShuffleNet |
|---|---|---|---|---|---|
| FP32 | 71.47 | 77.74 | 78.81 | 69.38 | 65.07 |
| SQuant W4A4 | 66.14 | 70.80 | 73.26 | 43.45 | — |
| GDFQ W4A4（QAT，需 BP+FT） | 60.60 | 55.65 | 70.39 | 28.93 | — |
| SQuant W6A6 | 70.74 | 77.05 | 78.30 | 67.34 | 60.25 |
| SQuant 量化耗时 | 84 ms | 188 ms | 298 ms | 272 ms | 121 ms |

- 消融（表 4，ResNet18 W3A32）：E 2.05 → E&C 40.87 → E&K 52.07 → E&K&C 60.78。K 项贡献远大于 C 项。
- 近似质量（表 6，ResNet18 W4 weight-only）：用 1000 张真实图片算出精确系数后，E&K 的翻转中 93.6% 也降低了精确目标，E&K&C 为 97.8%；但深层下降到 89.5%，且 downsample 层（5/10/15）只有 82.4–95.7%。
- 限制：所有方法共用同一 BN-based 激活量化，所以 W4A4 差距主要反映权重舍入；4-bit 下 SqueezeNext 仍掉 26 点、ShuffleNet 未报 4-bit；没有数据驱动 AdaRound / BRECQ 的对比，看不出离 data-driven 上限还差多少。

**迁移到 LLM / AMD 推理的判断**

- 成本几乎为零：只有 rounding + 每 kernel/通道一次 top-k，可整体 GPU 并行，量化格式与 RTN 完全相同，不改 kernel。作为 RTN 的 drop-in 替代零风险。
- 但对 Linear 层收益存疑：FC 的 K=1，论文明确说 SQuant-K 被跳过，只剩 E&C；而 C 项对一个 N≈4096+ 维的输出行只约束一个和，消融里 E&C 本就是最弱组合。
- 假设与 LLM 激活冲突：式 (22) 要求所有输入通道自相关近似为同一常数 $`c_m`$ （论文自己承认是“strong assumption”），LLM 激活存在 massive outlier 通道，恰好违反这一点 —— 这也是后来 GPTQ/AWQ 等都必须用校准数据或显式处理离群通道的原因。
- 可试的变体 [推測]：在 per-group（g=128）权重量化中对每个 group 施加 C 约束（相当于把 group 当作“kernel”），成本仍是 O(n)；需要在 Llama/Qwen W4 上对比 RTN / HQQ 才能判断是否有意义。论文和 radar 均无此数据。

## 趋势定位

- SQuant 是 CNN 时代 DFQ 的终点之一：同期主流仍在“生成合成数据”（ZeroQ → DSG → GDFQ → ZeroQ 后续），SQuant 证明不生成数据也能赢。
- LLM 时代 calibration-free 方向在 radar 里持续有产出：CafeQ（2025-11）、FASQ（2026-04）、Zero-Shot Quant via Weight-Space Arithmetic（2026-04）、AlphaQ（2026-06）、ReRound（2026-08）、ApexQuant / DualQuant / SoloQ（2026-10），2026-10 集中出现 3 篇，属于升温中的子方向。
- 这些后续工作都不再依赖“输入相关性均匀”假设，而是转向旋转/变换（DualQuant、SoloQ、ApexQuant）或学习代理损失（CafeQ）。SQuant 的价值更多是“舍入方向本身可以免数据优化”这一思路，以及误差和约束这个极便宜的正则，而不是可直接搬用的 LLM 方法。
- radar 内可核实的直接后续：[ScaleSweep（2606.07618）](../ScaleSweep-2606.07618/) 在 LLM NVFP4 场景下把 SQuant 列为对角 Hessian 近似的出处之一；2611.33031（让 Claude 模型无工具地修 4-bit CNN）中 Opus 5.5 自发做的正是“3×3 kernel 内舍入误差平衡”，把 RTN 的 60.4% 拉到 77.95%（AdaRound 差 2.8 pp）—— 等于在小 CNN 上独立复现了 SQuant-K。
- 溯源详情见 [paper-river](../../paper-river/SQuant-2202.07471.org)。

## Triage 结论

尚未 triage：本文不在 radar 的抓取窗口内（2022 年），`seeds.yaml` / `rejected.jsonl` 均无记录。若要纳入，建议作为 calibration-free 舍入方向的历史参考 seed，而不是待复现方法。
