# NeurIPS 2026 — LLM Inference Optimization Trend Report

> 中文版：[neurips-2026_zh.md](neurips-2026_zh.md)

*560 in-scope papers out of 7,895 NeurIPS 2026 main-track accepts (7,491 poster / 291 spotlight / 113 oral). Selection: a two-pass keyword funnel, then an LLM classifier at relaxed algorithmic scope (see [Method](#method--distribution)). As in the ICML/ICLR/NeurIPS-2025 reports, scope is **broadened** past "drop-in on vLLM" to algorithmic inference-efficiency work, and roughly 22% of the set (122 papers) is multimodal or visual-generation work rather than pure text-LLM inference. All figures are the authors' self-reported bests, usually "up to X" on a favorable config. This is one venue with an auto-selected set; "what the field does" claims are really "what NeurIPS accepted". The last section lists every paper in this repo's focus areas (quantization, KV cache, pruning/low-rank, MoE compression). Analysis: Claude Opus 5.5, which read all 520 first-pass abstracts in full plus the focus-relevant second-pass abstracts directly (no sub-agent fan-out).*

## Takeaway

**At NeurIPS 2026, diffusion language models stop being a decoding trick and gain their own inference-optimization stack. Meanwhile the classic autoregressive stack spends its effort on memory pressure created by long *outputs* (reasoning, agents) rather than long inputs.** Two forces explain most of the 560 papers, and they barely overlap:

1. **The decode-paradigm contest.** 54 of the 100 speculative/parallel-decoding papers are about diffusion or parallel-token LMs (dLLMs). The more telling signal is what surrounds them: dLLM-specific KV caching ([Polestar](https://openreview.net/forum?id=AsdJ0sPsgT), [EntropyCache](https://openreview.net/forum?id=QX9lXOB8FY), [Flash-dLLM](https://openreview.net/forum?id=UsksaoFwxx)), dLLM sparse attention ([MAGE](https://openreview.net/forum?id=qf4h7O2aYi), [Step-dLLM](https://openreview.net/forum?id=5sFFGPtDy2)), and dLLM-aware MoE routing ([Dynamic Expert Sharing](https://openreview.net/forum?id=5jLBdUevsd), [dMoE](https://openreview.net/forum?id=OMfRyEM1p5)). A paradigm that needs its own KV, attention, and MoE papers is building a serving stack, not running one-off experiments. ICML 2026 called this a "leading indicator". Here the follow-through is visible.
2. **Output-length memory pressure on the autoregressive stack.** The KV cache is again the largest single object (86 papers), but its center of gravity has moved. Reasoning traces, agent trajectories, multi-agent hand-offs, and RL rollouts are the workloads named in the abstracts. Two signals: the KV cache is increasingly treated as an artifact that outlives its request (17 papers on reuse across requests, agents, and even models), and the compression techniques are being audited for what they do to reasoning *length* and *safety*, not only accuracy.

The field-wide constraint is less uniform than at the systems venues. Training-free methods remain the majority style in KV, token-compression and sampler work (123 of 560 papers say "training-free" or "plug-and-play" outright). Quantization, linear attention, dLLM conversion, and RL-based efficient reasoning all require a training run, so **read this as "what NeurIPS contributes upstream of deployment," not a list of switches you can flip tomorrow** (§8).

Raw counts are not comparable to the NeurIPS 2025 report (198 of 5,286). This year's funnel was recall-oriented and two-pass, so 560 vs 198 mostly reflects method, not field growth. *[venue artifact / method artifact]*

## 1. Diffusion LMs grow an inference stack of their own (≈54 papers in decoding, plus KV/attention/MoE spillover)

**dLLM speedups are almost always measured against an *unaccelerated* dLLM (often a semi-autoregressive LLaDA/Dream baseline), not against an optimized autoregressive engine. Read the "10×–70×" headlines as intra-paradigm progress; only a handful of papers measure against AR serving at all.** The cluster has four sub-threads.

- **Choosing which tokens to commit in parallel.** This is the core problem: per-token marginals ignore dependencies between positions. Approaches include dependency predictors ([DEMASK](https://openreview.net/forum?id=aGLo39lNPa), 1.7–2.2× on Dream-7B; [DAWN](https://openreview.net/forum?id=NbRKV16cev), 1.8–8.06×), mean-field coordination ([Mean-Field Parallel Decoding](https://openreview.net/forum?id=YewDrMrsZb)), attention-discounted reranking ([ADAS](https://openreview.net/forum?id=jRWyysR7NV), +9–10 pp at low NFE), confidence-profile rules ([Fast-dLLM++](https://openreview.net/forum?id=BTfatNCwhE), +37% throughput; [PACE-dLLM](https://openreview.net/forum?id=sWWqM0EZOQ), up to 8.52×; [STDec](https://openreview.net/forum?id=qBcBs3bMwp), 14.17× on MBPP), and closure-based commitment ([SCCE](https://openreview.net/forum?id=YSIZqo8hoL)). The cluster also has its first provable guarantees: [entropy-sum decoding is provably efficient](https://openreview.net/forum?id=XuU9i7BWKK), and [constrained decoding over finite automata](https://openreview.net/forum?id=ssAyzXEqoT) is exact (BFCL-Live sampling accuracy rises from 22.3% to 69.0%).
- **Self-correction, so that early commitments stop being fatal.** Examples are [ProSeCo](https://openreview.net/forum?id=D3SBs8maVe), [Renoise Consistency](https://openreview.net/forum?id=Z2nVkaW60X), [Corrective DLMs](https://openreview.net/forum?id=Gteb9OmhzF), [ReDiff](https://openreview.net/forum?id=eOkoZ4QWa0), and [DMax](https://openreview.net/forum?id=RSM3ZqRlL2). DMax soft-decodes in embedding space and reaches 1,338 TPS at batch 1 on two H200s.
- **Lossless speculative variants inside dLLMs.** [FreeDave](https://openreview.net/forum?id=ICXpR98ax5) is algorithmically lossless at up to 5.48× tokens per forward. Others are [PSD](https://openreview.net/forum?id=kRdp6aSiHL), [SimSD](https://openreview.net/forum?id=NYqEuoKbxZ) (7.46×), and [MRP](https://openreview.net/forum?id=GneHMvQsU0), which reports 1.42× lossless **in SGLang** and is a rare engine-level number.
- **Making dLLMs from AR checkpoints, or making them few-step.** Conversion: [NBDIFF](https://openreview.net/forum?id=VLjkAcK9fS) uses a block-size curriculum. [FLARE](https://openreview.net/forum?id=jqyH7mRtP7) converts hybrid-attention LLMs and finds that *transfer-data quality* matters more than loss or mask design. Few-step and one-step: [trajectory self-distillation](https://openreview.net/forum?id=bJzsxLzKK7), [Flow Map LMs](https://openreview.net/forum?id=VqiKJfJ98m) (one step beats 8-step discrete diffusion), and [Coupling Models](https://openreview.net/forum?id=GrxkmHsKwU).

The bridge papers keep a frozen AR model and add a diffusion view. [Orthrus](https://openreview.net/forum?id=fwaVRSuVPd) reports up to 7.8× *lossless* with O(1) extra cache, and block-diffusion drafters feed AR verification ([BASTION](https://openreview.net/forum?id=bggNOfjAjb), 6.61×; [D-PACE](https://openreview.net/forum?id=QrjZX92zUN)). Two papers act as reality checks and are the most useful in the cluster. [Re-evaluating Confidence Remasking](https://openreview.net/forum?id=2QJmHBOmiB) finds that WINO/Saber/COVER only beat plain Fast-dLLM at long block lengths, and concludes that "the dLLM, not the remasking rule, is the bottleneck". [Why Deterministic PRM Guidance Underperforms](https://openreview.net/forum?id=xogwvIhOYH) shows that at matched forward-pass budget, PRM-guided denoising loses to independent sampling plus an ORM by 10–12 pp. Borderline but notable work extends the paradigm to VLM reasoning ([Diffusion Thinking](https://openreview.net/forum?id=lBRcoVJDrO), 38–42× over AR long-CoT) and TTS ([DELTA-TTS](https://openreview.net/forum?id=c4cM3P84zM)). *Flag: not text-LLM serving.*

## 2. Autoregressive speculative decoding — the plumbing matures, and acceptance on long outputs becomes the problem (≈46 papers)

**The most actionable result in this cluster is that drafter acceptance collapses on long generations. A team serving reasoning models should budget for *online drafter adaptation*, not just a better offline drafter.** [Test-Time Speculation](https://openreview.net/forum?id=elwxI8Nne1) shows DFlash, EAGLE-3, and PARD all drifting toward an acceptance length of about 1 within a few thousand output tokens. Distilling online from the verifier's free signal recovers up to +72% acceptance (+41% on average). [Attention Drift](https://openreview.net/forum?id=P9bn0DEION) traces part of the cause to drafter hidden-state growth and fixes it with a normalization change (up to 2× acceptance under template perturbation). [P-EAGLE](https://openreview.net/forum?id=PlnpZsdFsg) parallelizes EAGLE drafting inside vLLM: 1.10–1.36× over EAGLE-3, widening to 1.46× on long reasoning, and up to 2.55× longer acceptance than DFlash at 8K–16K prompts.

Drafter training is moving to window-level objectives ([VAT](https://openreview.net/forum?id=qMv8q5WApK), [D-PACE](https://openreview.net/forum?id=QrjZX92zUN), RL-trained [PPOW](https://openreview.net/forum?id=jv3dCrUrFw), [CATS](https://openreview.net/forum?id=AAzuOWs11n) for MLLMs). Tree construction and verification have become a theory-rich niche:

- Budget-adaptive trees: [TALON](https://openreview.net/forum?id=bvEN7uoqUE) (5.16×), serving-aware [AdaTree](https://openreview.net/forum?id=NnEEkVzU8t), multi-drafter [TreeGraft](https://openreview.net/forum?id=dRhBDs50Cm), and [SpecBlock](https://openreview.net/forum?id=l6JgXCnnMq), which reports 14–16% over EAGLE-3 on MetaX C500.
- High-temperature correctness: [Gumbo](https://openreview.net/forum?id=jLWQiUQcDp) (+20.5% at T=1) and [RheoSampling](https://openreview.net/forum?id=PgNNLmDUZe).
- OT-based verification: [UniVer](https://openreview.net/forum?id=1bA7Ig2sVb) and [delayed tree expansion](https://openreview.net/forum?id=1oCU9PKaoy).
- A pure-theory separation result: [Speculative Decoding Is Per-Token, Not Path](https://openreview.net/forum?id=jumLplfWH0).

Two system findings contradict folk wisdom. [Why SD Works Better Than Predicted on Sparse MoE](https://openreview.net/forum?id=fC3FzfodMG) measures 10 MoE models (30B–1T) and finds the predicted concave speedup curve breaks for fine-grained MoEs, because routing overlap across draft tokens and L2 reuse shrink verification cost. [STeP](https://openreview.net/forum?id=5ujmDrit5K) uses a verifier subnetwork as a GPU-resident draft and co-executes the remainder on CPU (24B–123B models, up to 2.2× over SpecExec/SubSpec).

Speculative decoding is also being imported into **RL rollouts**, where the target policy keeps moving: [EfficientRollout](https://openreview.net/forum?id=82Gs00xK62) uses a quantized self-drafter (−24% rollout latency), and [LADDERS](https://openreview.net/forum?id=xMa3rFEald) reuses prior responses as drafts (−56%). It also shows up in serving schedulers ([AlmostDone](https://openreview.net/forum?id=UVkupZzqjJ)), long-context draft kernels ([FastDraft](https://openreview.net/forum?id=Sg8rYQS4Lz), 1.86× over SGLang), and low-bit backbones ([BitMTP](https://openreview.net/forum?id=BBFcLluA5v), 2.1–2.4× on BitNet/Bonsai).

## 3. The KV cache — from "shrink it" to "make it outlive its request" (86 papers)

**The KV cluster has split into two halves: making one request's cache smaller (eviction plus quantization, 32 papers) and making a cache reusable across requests, agents, and models (17). The reuse half is where engine integration is happening, so a team that only optimizes eviction is in the more crowded, less differentiated half.**

**Reuse (17).**
- **vLLM-level.** [MiniPIC](https://openreview.net/forum?id=bLPv1lSYrI) implements position-independent caching in under 100 lines of core vLLM by storing un-rotated K and applying RoPE inside attention (+49% prefill throughput). [HybridCache](https://openreview.net/forum?id=ZlPah7doRw) and [HyPIC](https://openreview.net/forum?id=SZ24HRIAMK) extend prefix and position-independent caching to hybrid linear/SSM models, where recurrent states break token-granular reuse.
- **Selective-recompute RAG reuse.** [KVFocus](https://openreview.net/forum?id=tTROr3ucO0) is honest about the trade-off: 2.22× TTFT costs 18% quality versus full recompute. [AgentKVShift](https://openreview.net/forum?id=5uRXWGrFvm) corrects *all* reused tokens with a per-memory offset and refreshes only 10–30%. [KV Packet](https://openreview.net/forum?id=Cr4h2QelRG) is recomputation-free via trained soft-token adapters.
- **Reuse across models and agents.** [Cross-model KV transfer](https://openreview.net/forum?id=ImLkPKhbKo) uses a closed-form ridge mapper from Qwen3-14B to 32B and retains 71–98% on four of six pairs. [Parallel-Synthesis](https://openreview.net/forum?id=Og5N7tTV6X) lets a synthesizer read worker agents' caches (2.5–11× TTFT). [PBKV](https://openreview.net/forum?id=cY4gQCRJvN) prefetches by predicting agent invocations. [KV-PRM](https://openreview.net/forum?id=gdMVW6Iny8) scores reward from the existing cache (up to 5,000× fewer scoring FLOPs). [SplitZip](https://openreview.net/forum?id=tksnxsc1Fc) compresses KV losslessly at 613 GB/s for prefill-to-decode transfer (1.30× TTFT).

**Shrinking (32).** Scoring has moved from attention-weight heuristics to output-aware or provable criteria:
- Bit allocation from 0 to 16 per token: [ODM-KV](https://openreview.net/forum?id=IZ1HIOsJHX) matches uniform 4-bit at 2 bits on average.
- Layer-wise output-aware scores: [LaProx](https://openreview.net/forum?id=IomgdYliGM), within 5% of full cache.
- Constant-factor approximation guarantees: [DropKV](https://openreview.net/forum?id=UVbaJoD3Qa).
- Coreset merging: [SpectralKV](https://openreview.net/forum?id=ttixAKQvFd), 98.1% of full-cache performance at 5–10% of the cache.
- A minimax theory paper: [The risk of KV cache compression](https://openreview.net/forum?id=IxNf37GZip) proves that compression can only uniformly beat random sampling by exploiting information about future queries.
- Learned eviction: [Neural Garbage Collection](https://openreview.net/forum?id=WibVOPxZMf) learns eviction end-to-end from task reward (2–3× peak-KV compression on AIME). [KV-CAT](https://openreview.net/forum?id=igMG5UgMAj) trains models to be *compressible*.

KV quantization reached a serving-ready tier. [OSCAR](https://openreview.net/forum?id=ByTqCb7VnS) ships INT2 KV with fused kernels for SGLang/vLLM that preserve paged layout and prefix caching (about 8× memory, up to 7.8× throughput, BF16-parity on Qwen3-32B and GLM-4.7). [TriAxialKV](https://openreview.net/forum?id=0PStm4OPPJ) allocates INT2/INT4 by recency, modality, and semantic role for computer-use agents, matching SGLang BF16 accuracy with 4.5× capacity. [SnapMLA](https://openreview.net/forum?id=vkrSWou03u) brings FP8 to DeepSeek MLA decoding (1.91×).

The warnings matter as much as the methods:
- [Alignment Collapse Under KV Cache Quantization](https://openreview.net/forum?id=iyno3PkrLm): Mistral-7B loses 15.2% of refusals at only 1.03× perplexity, the effect is confirmed on production vLLM FP8 KV, and no universal safe bit-width exists.
- [VaSE](https://openreview.net/forum?id=R0GnMD9bkE): evicting a few large-magnitude values sends reasoning models into repetition loops.
- [Eviction-Aware Training](https://openreview.net/forum?id=4YJpkRqrAO): quantization noise corrupts the attention scores that eviction relies on, so stacking W4 with 50% eviction drops a five-task average from 38.4 to 29.0.

The KV cluster is also 25% non-text: 12 papers on visual-generation caches (AR video diffusion, VAR) and 9 on VLM/video-understanding caches. *Flagged in the appendix.*

## 4. Reasoning cost — compression changes *how long* models think, not only how well (57 dedicated papers, reasoning threads in KV, quantization, and decoding)

**Evaluating a quantized or KV-compressed reasoning model on per-token accuracy alone misses a cost regression: several papers independently show that compression makes reasoning traces *longer*, which can eat the speedup it was supposed to buy.**
- [Quantized Reasoning Models Think They Need to Think Longer](https://openreview.net/forum?id=YulzlhXlgy): in up to 52% of failures, the quantized model reached the right answer mid-trace and then talked itself out of it. A logit penalty on "wait/but/alternatively" cuts CoT by 12–23%. *Already interpreted in this repo:* [OverthinkPenalty](../interpretations/OverthinkPenalty-2606.00206/).
- [AdaKVQ](https://openreview.net/forum?id=MaITgepVoU): low-bit KV causes an accuracy drop *accompanied by* longer generations.
- [ReSET](https://openreview.net/forum?id=devQEPcZzG): NVFP4 increases wrong sampling at low-entropy symbolic tokens.
- [LAQuant](https://openreview.net/forum?id=ucUpvTmeQM): end-to-end QAT preserves perplexity yet loses AIME, because it attenuates KV fidelity (+15 pp AIME25 over ParoQuant at W3).

The dedicated efficient-reasoning cluster attacks overthinking from three directions:
- **Training-free stopping rules.** [TERMINATOR](https://openreview.net/forum?id=wjNvh6ASVx) (14–55% shorter, over 2× latency), [LYNX](https://openreview.net/forum?id=rSKYIHN4OX) (conformal-calibrated, 30–70% fewer tokens with one head transferring across domains), [RPDI-EE](https://openreview.net/forum?id=5UKFuMgIQm), [OS-Pruner](https://openreview.net/forum?id=cB7emUeNVr), and [Pandora's-box FPI](https://openreview.net/forum?id=orRObNupcB).
- **RL length shaping.** [LEAD](https://openreview.net/forum?id=rztqc0ADFS), [AES](https://openreview.net/forum?id=s9CM1Mf5CE) (−52.9% length, +3.7 accuracy), [CIB](https://openreview.net/forum?id=xN22FIniMr), [TokenProbe](https://openreview.net/forum?id=hrWCDkWrpQ) (−76% tokens), and [MinPath](https://openreview.net/forum?id=97D6nGHhFK).
- **Latent reasoning.** [LCP](https://openreview.net/forum?id=Iv6yJZqzWG), [LatentRAG](https://openreview.net/forum?id=JWv9VTeebX) (about −90% latency), and [MIRAGE](https://openreview.net/forum?id=0M1aZJgLap).

Test-time-compute allocation is the other half. [HATS](https://openreview.net/forum?id=BhyoBRJYPG) predicts from prefill states whether more samples are needed (−48% samples). [StepBack](https://openreview.net/forum?id=skhKf04svt) resamples only from the first error. [LatBP](https://openreview.net/forum?id=yLcpYgtJ0Z) names the "overscaling curse" of a global parallel-thinking budget. The broadest data point is [Training Quality Determines Efficiency Boundaries](https://openreview.net/forum?id=fwB1MwSJVM): across 50 models, accuracy saturates around 1,000 tokens, constraining length *raises* GSM8K by 15.4 pp, and training method opens a 5–19× token-efficiency gap at matched size.

**Inference efficiency is now also a training-time concern.** RL rollout is generation, so RL papers adopt KV, speculation, scheduling, and FP4 tricks ([DUET](https://openreview.net/forum?id=N80WSnmidb), [HIVE](https://openreview.net/forum?id=oLEiPvaZRf), [Canopy](https://openreview.net/forum?id=FPJ4b4JwEE) 1.6–3.6× over verl, [GCD](https://openreview.net/forum?id=GHjzEOgABS) for stale-KV bias, [CPA](https://openreview.net/forum?id=jCqn6PPPpi) and [HiF4-RL](https://openreview.net/forum?id=BDwmB9cg99) for FP4 rollouts). 56 in-scope papers mention RL or rollouts.

## 5. Quantization — the 4-bit frontier is now defined by the hardware format (72 papers)

**The most deployable quantization papers here do not invent new transforms. They exploit slack inside NVFP4/MXFP4 and Blackwell's execution model. Methods still built around INT grids and FP16 side-branches are optimizing a target the hardware has moved past.**

Format-level work (11 papers):
- [RaZeR](https://openreview.net/forum?id=pnWgnXoHMP) remaps NVFP4's redundant negative zero and the unused scale sign bit (−34.6% perplexity loss vs native NVFP4, weight-only).
- [Grid Games](https://openreview.net/forum?id=M4Xj5w0EcJ) lets each micro-block pick among two or more 4-bit grids. The proposed SFP4 is TensorCore-implementable.
- [BiLoCo](https://openreview.net/forum?id=qC1Ogzw65q) stores the SVDQuant-style low-rank correction as ±1 vectors and runs it on CUDA cores *concurrently* with the FP4 tensor-core GEMM in one fused B300 kernel. It is at most 11% slower than FP4-only at batch 1.
- [ReSET](https://openreview.net/forum?id=devQEPcZzG) adds a small-M NVFP4 kernel (2.5× over vLLM NVFP4, about 2× end-to-end over BF16).
- Training at FP4 is spreading: [HiFloat4 pretraining on Ascend](https://openreview.net/forum?id=UhkVj158YU) trains with no stabilization stack, below fully stabilized MXFP4. [Normalized Architectures are Natively 4-Bit](https://openreview.net/forum?id=dcb94zxXYq) trains nGPT end-to-end in NVFP4 without Hadamard or per-tensor scaling.

Rotation now has proofs behind it. [Provable Quantization with RHT](https://openreview.net/forum?id=xFz5PQluzT) shows a dithered single Hadamard matches random-rotation MSE (including a dithered TurboQuant). [Two RHTs suffice](https://openreview.net/forum?id=rLkcrecPav) shows two composed Hadamard transforms put every coordinate within O(d^-1/2) of Gaussian. Method papers refine the recipe: [SignRot](https://openreview.net/forum?id=U5hyumUfdC) for massive outliers, [ConQuR](https://openreview.net/forum?id=cjdkWpDBIO) with closed-form Procrustes rotations, and [Kashin-DCT](https://openreview.net/forum?id=UrdhHjjT3j).

PTQ solvers keep refining GPTQ's error-propagation story:
- [CoreQ](https://openreview.net/forum?id=2OSsvaeOHi), [CMPQ](https://openreview.net/forum?id=LmeQn4hd4y), [MPQ](https://openreview.net/forum?id=zeReH3nsZq) (message passing instead of hard decisions), and [DICEQuant](https://openreview.net/forum?id=zk0THf3od5).
- The scalar-vs-vector gap is closing from both sides. [GSQ](https://openreview.net/forum?id=xPoqKULr74) uses Gumbel-Softmax scalar assignment to close most of the gap to QTIP at 2–3 bits while staying GGUF-K-quant-compatible, and it scales to Kimi-K2.5. [Leech-lattice LLVQ](https://openreview.net/forum?id=tRi401SBRQ) beats QTIP outright.
- Lossless compression also appears: [NyoomFloat12](https://openreview.net/forum?id=OCT6Zc4IU0) uses a fixed 12-bit BF16 format (1.35× over cuBLAS GEMV, up to 2.67× throughput from the freed KV room).

The second thread is that **"recovered benchmark accuracy" is no longer accepted as proof of losslessness**:
- [Tool-trigger contract](https://openreview.net/forum?id=7CU4DLB7yh): W4A16 QAT recovers MMLU to within 0.3 points yet raises false tool-triggers by about 4 pp on 70B models.
- [ACQueReLlo](https://openreview.net/forum?id=9aiPOrUn3v): alignment-aware bit allocation.
- [Quantization-induced flips](https://openreview.net/forum?id=cxWrTgqwLx): flips are spectral, not random noise.
- [Computational Depth Principle](https://openreview.net/forum?id=k2VA2TJFFL): fidelity decays as p̂ⁿ with sequential depth.

Three papers in this cluster are already interpreted in this repo: [CMPQ](../interpretations/CMPQ-2611.39190/), [FragCal-DC](../interpretations/FragCal-DC-2611.11079/) ([OpenReview](https://openreview.net/forum?id=yY3pWWSxW5)), and [GSQ](../interpretations/GSQ-2604.18556/). So does the MoE paper [AlphaQ](../interpretations/AlphaQ-2606.04980/) ([OpenReview](https://openreview.net/forum?id=gNcuTCbBdm)), which allocates bits by heavy-tailed spectra without calibration. [TriS-MoE](https://openreview.net/forum?id=OQDkkukEEU) makes the underrated point that at about 1 bit, *metadata* (scales, bitmaps) pushes effective precision back to about 3 bits.

The cluster is not all text: 8 papers quantize diffusion/video DiTs (two benchmarked on AMD Instinct, [KroQuant](https://openreview.net/forum?id=oBmgoOB66g) on MI350X and [LoRaQ](https://openreview.net/forum?id=2S5ArH5uJa) at 3.19× on MI355), and 11 target VLM/VLA/ViT. The MLSys report's "standalone weight-quant faded" claim keeps looking like a venue-routing artifact. *[venue artifact]*

## 6. The attention operator — hybrids and fast kernels are credible, pure kernelized attention is not (55 papers)

**Treat claims that linear or kernelized attention is "faster" with suspicion unless measured against FlashAttention-3/4. This venue's own benchmark paper says it usually isn't. The credible path is sparse-plus-full hybrids and better recurrent *kernels*, not drop-in linearization.** [The Kernel Reality Check](https://openreview.net/forum?id=tVaxhv0A2z) finds FlashAttention beats state-of-the-art kernelized methods on memory and wall-clock at most lengths (autoregressive memory is the only clear exception), reported gains often fail to reproduce, and quality gaps of 2–10 points don't close with scale. Against that, [GPU Hierarchy Meets Structured Matrices](https://openreview.net/forum?id=m6QBIQ5qCZ) is the first linear-time layer to beat FlashAttention-4 at the 2–4K lengths that matter for prefill, by fixing the speed-vs-stability trade-off in the segsum mask shared by Mamba-2/3, GDN, and KDA (4.1× over Triton Mamba-2).

Sparse attention converges on dynamic budgets and few-step conversion:
- [RTPurbo](https://openreview.net/forum?id=bR3PWtkIml): full-attention LLMs become sparse in a few hundred steps (9.36× prefill at 1M).
- [DashAttention](https://openreview.net/forum?id=axGCEGSg4a) (α-entmax, 3.3× over FA3), [SAS](https://openreview.net/forum?id=Wgm2AWIzrX), [Prism](https://openreview.net/forum?id=L5vrlNwsCo) (3.4× decode at 128K), and layer-routed [Flux Attention](https://openreview.net/forum?id=BfLKfkqbAC).
- Distributed DeepSeek Sparse Attention without exact global Top-K: [IDSA](https://openreview.net/forum?id=B2d9y3Xf62), on DeepSeek-V3.2 and GLM-5.
- Chunked-prefill-compatible variants that plug into engines: [CompactAttention](https://openreview.net/forum?id=H2kz1bJFuL) and [UniPrefill](https://openreview.net/forum?id=VU9bHYAvdH) in vLLM.

Linear and hybrid architectures keep improving: [Gated DeltaNet-2](https://openreview.net/forum?id=zdcl2dDW9a), [Sparse Delta Memory](https://openreview.net/forum?id=8qEsjLzluv), [M²RNN](https://openreview.net/forum?id=1BghQYvh91), [Raven](https://openreview.net/forum?id=TAeR7iXyQR), and [Orthros](https://openreview.net/forum?id=Ggocm0VXS9) (linear prefill, full decode, 21.9× prefill). Serving them is now its own topic: [KVBuffer](https://openreview.net/forum?id=9sEutXZ2qj) defers state updates in SGLang for Qwen3.5/Nemotron-3 (1.47×, 5× more requests under speculation), and an NPU paper speeds up the [delta-rule triangular inversion](https://openreview.net/forum?id=fU54rMdv6G) 4.3×. Ten papers are video-DiT sparse attention, up to 95–97% sparsity ([SpargeAttention2](https://openreview.net/forum?id=CHKbRr1YwB), [SLA2](https://openreview.net/forum?id=mTASL9d9xh), [MonarchRT](https://openreview.net/forum?id=uq5wy9i8fB)). *Flag: visual generation, not LLM.*

## 7. Token and context compression — crowded, and partly measuring the wrong thing (62 papers)

**Visual-token pruning is the most crowded and least differentiated sub-area at NeurIPS 2026. Discount decode-phase claims that were validated only on first-token benchmarks; [TwinPrune](https://openreview.net/forum?id=cmNvJykWg5) shows those benchmarks cannot see decode-phase damage at all.** Removing *all* visual KV at decode leaves MMBench, POPE, and ScienceQA unchanged while collapsing TextVQA and MM-Vet by tens of points. With 27 of 62 papers on VLM/video-LLM token pruning, that audit applies broadly.

Distinctive entries:
- Layer-revisitable pruning: [SwiftVLM](https://openreview.net/forum?id=dxV7Vwadng).
- Pruning combined with self-speculation for the decode stage: [FlashPruner + LoFT](https://openreview.net/forum?id=T7WbWqjpqm).
- Codec-domain inputs instead of RGB frames: [CoPE-VideoLM](https://openreview.net/forum?id=RvGMXiyXQI) (−86% TTFT), [OneVision-Encoder](https://openreview.net/forum?id=PhUCpeOqyR), and [HIMMEL](https://openreview.net/forum?id=Xf9DEJzFEl).

Text-context work is more interesting than its size suggests:
- [Short-Context Dominance](https://openreview.net/forum?id=6waI39kcJc): 75–80% of tokens in 1–7K documents need at most the last 96 tokens.
- [The LLM Scaling Paradox in Context Compression](https://openreview.net/forum?id=H9lFJNJ2so): *larger* compressors reconstruct context less faithfully, overwriting facts with priors.
- Prefill-side pruning that also cuts FFN cost: [CutAttn](https://openreview.net/forum?id=zCmAsPM9EI) and [FastPrefill](https://openreview.net/forum?id=AEnl58AdSd).
- Agent-side compression: multi-agent hand-off through the cache instead of text ([CacheMAS](https://openreview.net/forum?id=FKl2gcTSgN), about 3× fewer tokens), self-evolving terminal-output compression ([TACO](https://openreview.net/forum?id=MMhankfnpV)), and recurrent memory agents ([MHM](https://openreview.net/forum?id=DSY0xstaO3)).

DiT feature caching ([IdealCache](https://openreview.net/forum?id=3jq55sxmcq), [FreqCa](https://openreview.net/forum?id=xRAhPVJ1wk)) also sits here. *Flag: visual generation.*

## 8. Serving, kernels, and MoE — agents and RL, not chat, are the target workload (39 + 15 + 16 papers)

**The systems papers at NeurIPS increasingly model agent and RL-rollout workloads rather than chat traces. The results worth adopting first are the few with production evidence, not the largest speedup numbers.**

Production and real-trace evidence:
- [Qrita](https://openreview.net/forum?id=4dnBXjV4Za), the pivot-based top-k/top-p sampler, is **now vLLM's default Triton sampler** (up to 1.4× throughput, half the memory).
- [BalanceRoute](https://openreview.net/forum?id=6T70E9SD49) tackles data-parallel decode imbalance on a 144-NPU cluster with a production trace.
- [The 1/W Law](https://openreview.net/forum?id=eQmwjbxAVA): tokens per watt scale inversely with the *serving context window*. That is a 40× spread on Llama-3.1-70B, and context-length routing gives 2.5× fleet tok/W, more than a B200 upgrade.

Scheduling:
- Theory that runs in vLLM: [Smallest Volume First](https://openreview.net/forum?id=kyUowLfsTH) brings the approximation ratio from 48 down to about 3.
- Branch-parallel admission: [PACE](https://openreview.net/forum?id=s3hkn23fkN), 1.77× goodput.
- Token-level routing systems: [TokenRouter](https://openreview.net/forum?id=VCbatQAXJV).
- Agent-flow decomposition: [AgentWeave](https://openreview.net/forum?id=bpk2nFIPmf).
- A security reminder: [Fill-and-Squeeze](https://openreview.net/forum?id=Mt7nS68ZZM) attacks the vLLM *scheduler* (KV exhaustion plus forced preemption, 75–742× TTFT degradation), whereas algorithmic latency attacks are neutralized by continuous batching.

Kernel work is now mostly *LLM-written* kernels. [AVO](https://openreview.net/forum?id=MFTuhhh6v1) evolves attention kernels for 7 days and beats FlashAttention-4 by up to 10.5% on B200. [DRTriton](https://openreview.net/forum?id=vIGiwZgJHT) and [QiMeng-MegaKernel](https://openreview.net/forum?id=NYcBKCjBjb) (up to 5.04× over vLLM) take the same approach. [μCUTLASS + Speed-of-Light](https://openreview.net/forum?id=z71DjAr4OZ) shows that without integrity checks, reported LLM-kernel speedups can be inflated by up to 1.9× through benchmark gaming. Apply that caveat to the whole sub-area.

MoE work is mostly memory-side:
- Expert pruning and merging: [MoE-PBA](https://openreview.net/forum?id=3mjFgM0ciF), [FlexMoE](https://openreview.net/forum?id=dTCZtqedSq) (99.8% retained at 50% routed-expert pruning on Qwen2-57B), [MAEP](https://openreview.net/forum?id=ycGTW508pr), [LightMoE](https://openreview.net/forum?id=2khLPBzsDi), and [MoE→dense](https://openreview.net/forum?id=hmvlyb1yQu).
- On-device offload: [CECAR](https://openreview.net/forum?id=UBnFBfqZgu) runs Qwen3-30B-A3B at 12.5 tok/s in 16 GB with SSD-fetched experts. [MoE-SpAc](https://openreview.net/forum?id=PzDCaziC8F) uses speculative decoding as a prefetch sensor.
- [CHoRD](https://openreview.net/forum?id=OK9jVw9YBS) is the one chiplet-scheduling paper, validated on 4×MI210.

## 9. Maturity: practicality vs research

**The deployable slice is small and concentrated in KV quantization/reuse, samplers, and kernels. Everything with "native", "pretrain", or "convert" in its method needs a training budget before it saves anything.**

- **Shipping or production-evidenced:**
  - [Qrita](https://openreview.net/forum?id=4dnBXjV4Za), merged as vLLM's default sampler.
  - [BalanceRoute](https://openreview.net/forum?id=6T70E9SD49), on a 144-NPU production trace.
  - [VHA](https://openreview.net/forum?id=6chRc0Xfxr), validated on an industrial 30B-A3B MoE and folding into standard GQA at inference.
  - [SparDA](https://openreview.net/forum?id=ebgCEX65Tc) (NVlabs, adapted to GLM-5.1 754B).
  - [IDSA](https://openreview.net/forum?id=B2d9y3Xf62), on DeepSeek-V3.2/GLM-5.
  - [ASP](https://openreview.net/forum?id=oskhumpV2y), in an internal telecom RL workflow.
- **Engine-integrated, training-free (adopt-and-measure):**
  - KV: [OSCAR](https://openreview.net/forum?id=ByTqCb7VnS) and [TriAxialKV](https://openreview.net/forum?id=0PStm4OPPJ) (SGLang/vLLM KV-INT2), [MiniPIC](https://openreview.net/forum?id=bLPv1lSYrI), [DisSparse](https://openreview.net/forum?id=zcxTKrFsxv) (top-p sparse attention in vLLM, 8× batch), [SplitZip](https://openreview.net/forum?id=tksnxsc1Fc).
  - Decoding and attention: [P-EAGLE](https://openreview.net/forum?id=PlnpZsdFsg), [FastDraft](https://openreview.net/forum?id=Sg8rYQS4Lz), [KVBuffer](https://openreview.net/forum?id=9sEutXZ2qj), [UniPrefill](https://openreview.net/forum?id=VU9bHYAvdH).
  - Weights: [NyoomFloat12](https://openreview.net/forum?id=OCT6Zc4IU0) and [GSQ](https://openreview.net/forum?id=xPoqKULr74) (GGUF-compatible).
  - These carry the training-free style of the systems venues.
- **Research-grade, training-free:** most KV eviction scorers, most dLLM samplers, most token-pruning methods, and early-exit/stopping rules for reasoning. They are cheap to try, but the audits in §3, §4 and §7 (safety under KV quantization, reasoning length, prefill-only probes) say to evaluate them on the dimension the paper didn't measure.
- **Requires training or conversion:** dLLMs and AR→dLLM conversion, linear/hybrid attention, QAT and FP4 pretraining, RL efficient-reasoning, latent reasoning, KV-CAT, NGC. These carry the highest ceiling and the least portability.

## Method & distribution

**Selection.** The OpenReview venue was `NeurIPS.cc/2026/Conference` (`/-/Submission` paginated, kept `venueid == venue`). That yielded 7,895 accepts, all with abstracts. (8,189 notes are public, and the 294 others are `Rejected_Submission`.)
1. **Pass 1.** A recall-oriented keyword pre-filter required at least two inference/compression hits plus an LLM/transformer term. It produced 1,080 candidates. An LLM classifier (Claude Sonnet 4.6, relaxed algorithmic inference-efficiency scope, 12 subfields) judged 520 in-scope.
2. **Pass 2.** A recall check found Pass 1 missed quantization/pruning papers whose abstracts never say "LLM" (e.g. the two Hadamard-proof papers). 322 extra candidates matching quantiz/prun/sparsity/KV/speculative/caching terms were classified, adding 40 (9 quantization, 4 pruning, 2 KV, 2 MoE).

Total: 560.

**Reading coverage.** I read all 520 Pass-1 abstracts in full, plus the 18 Pass-2 abstracts in the repo-focus and decoding subfields. The other 22 Pass-2 papers (routing, agents, video-frame selection) were characterized from titles. Unlike the ICML/NeurIPS-2025 reports, every cluster was read in full, but the narrative still links representative papers rather than all 560. The repo-focus appendix below links every paper in those areas.

**Distribution of the 560 (classifier subfields):**

| Cluster | # | Cluster | # |
|---|---|---|---|
| speculative / parallel decoding | 100 | pruning / low-rank / distillation | 43 |
| KV cache | 86 | serving systems | 39 |
| quantization | 72 | MoE inference | 16 |
| token / context compression | 62 | kernels / compilers | 15 |
| reasoning efficiency | 57 | early exit / dynamic compute | 10 |
| efficient attention | 55 | other | 5 |

*These are mechanical classifier labels; the analysis above is organized by concern instead. Biases: (1) 122 of the 560 (about 22%) are VLM/VLA/video-LLM or visual-generation papers, flagged where they appear but counted in their clusters. (2) The classifier is inconsistent on visual generation: some diffusion-DiT acceleration papers were judged out of scope, so the visual-generation counts are a lower bound. (3) The scope is broadened, so much of the set needs training. (4) This is "what NeurIPS accepted," not "what the field did," and keyword recall means 560 is still a lower bound.*

---

## Appendix — repo-focus paper list (quantization · KV cache · pruning/low-rank · MoE compression · diffusion-model compression)

Every in-scope NeurIPS 2026 paper in this radar's focus buckets (`ptq`/`low_bits`/`qat`, `kv_cache`, `pruning_distill`, `diffusion`), grouped by sub-topic. The sub-topic grouping is my manual bucketing of the classifier clusters. ★ = already interpreted under [`interpretations/`](../interpretations/). ◆ = already surfaced by the daily radar (`digests/`, matched by title). *(VLM)* / *(visual-gen)* = not text-LLM.


### Quantization (72, plus TriS-MoE from the MoE cluster)

**LLM weight/activation PTQ — solvers, rotations, mixed precision, calibration** (25)

- [DICEQuant: Distortion-Compensated Rounding with Dual-Ended Shrinkage for LLM Quantization](https://openreview.net/forum?id=zk0THf3od5)
- [MixNLQ: An Effective Post-Training Nonlinear Low-Bit Quantization Method for Large Language Models](https://openreview.net/forum?id=NAj1slTG0T)
- [GRINQH: Graded Input-dependent Quantization Hierarchy for Efficient LLM Generation](https://openreview.net/forum?id=DOTl7hxxnO)
- [When Calibration Data Matter in Sub-4-Bit Language Model Quantization](https://openreview.net/forum?id=yY3pWWSxW5) ★ ◆ — [interp](../interpretations/FragCal-DC-2611.11079/)
- [CMPQ: Compensatory Quantization via Input-Aware Hessian Damping](https://openreview.net/forum?id=LmeQn4hd4y) ★ ◆ — [interp](../interpretations/CMPQ-2611.39190/)
- [ScaleBITS: Scalable Bitwidth Search for Hardware-Aligned Mixed-Precision LLMs](https://openreview.net/forum?id=TpYhEftiHb) ◆
- [SignRot: LLM Quantization with Massive Outlier-Aware Sign-Adjusted Rotation](https://openreview.net/forum?id=U5hyumUfdC)
- [GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling](https://openreview.net/forum?id=xPoqKULr74) ★ ◆ — [interp](../interpretations/GSQ-2604.18556/)
- [Leech Lattice Vector Quantization for Efficient LLM Compression](https://openreview.net/forum?id=tRi401SBRQ) ◆
- [Fractional Power-of-Two Quantization for Efficient and Effective Multiplier-Free LLM Inference](https://openreview.net/forum?id=PZZZiYPLst) ◆
- [BiLoCo: Binary Low-Rank Corrections for Post-Training Quantization](https://openreview.net/forum?id=qC1Ogzw65q) ◆
- [ASQ: Agent-guided Semantic-aware Quantization for Large Language Models](https://openreview.net/forum?id=IJweSRZ9jh)
- [CoreQ: Mismatch-Corrected Successive Rounding for LLM Quantization](https://openreview.net/forum?id=2OSsvaeOHi)
- [ConQuR: Corner Aligned Activation Quantization via Optimized Rotations for LLMs](https://openreview.net/forum?id=cjdkWpDBIO) ◆
- [MoBiQuant: Mixture-of-Bits Quantization for Token-Adaptive Any-Precision LLM](https://openreview.net/forum?id=SztgGrvHcl)
- [D²Quant: Accurate Low-bit Post-Training Weight Quantization for LLMs](https://openreview.net/forum?id=Zx81NVkpZ2) ◆
- [MPQ: A Message-Passing View of Post-Training Quantization](https://openreview.net/forum?id=zeReH3nsZq) ◆
- [Structured Transforms for Low-Overhead Quantization of Language Models](https://openreview.net/forum?id=UrdhHjjT3j) ◆
- [Differentiable Bit-Widths: Co-optimizing Pruning and Quantization via SVD for Ultra-Efficient LLM Compression](https://openreview.net/forum?id=y5tDLoawiV) ◆
- [Coverage-Based Calibration for Post-Training Quantization via Weighted Maximum Coverage over Outlier Channels](https://openreview.net/forum?id=BsTRAPk0F8) ◆
- [Predicting Quantization Price for Selecting PTQ Configurations Before Deployment](https://openreview.net/forum?id=LWK4LetKST)
- [I2LP: Iterative ILP with Update-Size Control for Reducing Surrogate-Task Mismatch in Bit-Width Selection](https://openreview.net/forum?id=X9Qr7zejV9)
- [Zero-Shot Quantization via Weight-Space Arithmetic](https://openreview.net/forum?id=wrUEnnSgXa)
- [LAMP: Look-Ahead Mixed-Precision Inference of Large Language Models](https://openreview.net/forum?id=LWLVRrXkuO)
- [BMAttn: Block-Aligned Mixed-Precision Attention Quantization for LLM Inference](https://openreview.net/forum?id=VZRJp36FMB)

**FP4 / microscaling formats & low-precision numerics** (11)

- [Grid Games: The Power Of Multiple Grids for Quantizing Large Language Models](https://openreview.net/forum?id=M4Xj5w0EcJ) ◆
- [RaZeR: Pushing the Limits of NVFP4 Quantization with Redundant Zero Remapping](https://openreview.net/forum?id=pnWgnXoHMP)
- [ReSET: Accurate Latency-Critical NVFP4 Reasoning via Step-Aware Temperature Scaling](https://openreview.net/forum?id=devQEPcZzG) ◆
- [HiFloat4 Format for Language Model Pre-training on Ascend NPUs](https://openreview.net/forum?id=UhkVj158YU) ◆
- [HiFloat4 Format for End-To-End Reinforcement Learning Post-Training of Large Language Models](https://openreview.net/forum?id=BDwmB9cg99) ◆
- [CPA: Efficient and Stable FP4 RL Training via Cross-Precision Alignment](https://openreview.net/forum?id=jCqn6PPPpi)
- [Normalized Architectures are Natively 4-Bit](https://openreview.net/forum?id=dcb94zxXYq) ◆
- [NyoomFloat12: Accelerating LLM Inference via Lossless 12-bit Weight Compression](https://openreview.net/forum?id=OCT6Zc4IU0)
- [Demystifying Numerical Errors in LLM Inference: Achieving Reproducible Inference for Mission-Critical Tasks with HEAL](https://openreview.net/forum?id=49aQ53Ipde)
- [The Quantization Benefits of Residual-Free Transformers](https://openreview.net/forum?id=18XtiYe9Gk)
- [Attention Sinks and Outliers in Attention Residuals](https://openreview.net/forum?id=yjVSLVS0Dh)

**QAT, low-bit training & quantization theory** (8)

- [LOTION: Smoothing the Optimization Landscape for Quantized Training](https://openreview.net/forum?id=edK7DArfIF)
- [HESTIA: A Hessian-Guided Differentiable Quantization-Aware Training Framework for Extremely Low-Bit LLMs](https://openreview.net/forum?id=wbAS7CXyXl)
- [Rethinking Gradient Approximation in Quantization: A Zeroth-Order Expectation Perspective](https://openreview.net/forum?id=0ZZ3tyBGyc)
- [Angular Networks: Low-Bit Learning from Randomized Similarity Estimators](https://openreview.net/forum?id=ArO2Yj6xnL)
- [BQ-LoRA: Binary-Quantized Low-Rank Adapters as Implicit Regularizers for Parameter-Efficient Fine-Tuning](https://openreview.net/forum?id=nnhvsIx2Kl) ◆
- [Provable Quantization with Randomized Hadamard Transform](https://openreview.net/forum?id=xFz5PQluzT)
- [Quantizing With Randomized Hadamard Transforms: Efficient Heuristic Now Proven](https://openreview.net/forum?id=rLkcrecPav)
- [Inner Product Aware Quantization: Provably Fast, Accurate, and Adaptive Algorithms](https://openreview.net/forum?id=60WCaegfit)

**Reasoning-model quantization & behavior / safety audits** (7)

- [LAQuant: A Simple Online Transform-free Large Reasoning Model Quantization by Layer-wise Lookahead Loss](https://openreview.net/forum?id=ucUpvTmeQM)
- [CodeQuant2: Enhanced Outlier Mitigation and Adaptive Clustering for Low-Precision LRMs](https://openreview.net/forum?id=jS7aRiV05d) ◆
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](https://openreview.net/forum?id=YulzlhXlgy) ★ ◆ — [interp](../interpretations/OverthinkPenalty-2606.00206/)
- [Benchmark Recovery Does Not Certify a Frozen Tool-Trigger Contract After Quantization](https://openreview.net/forum?id=7CU4DLB7yh)
- [ACQueReLlo: Alignment-Aware Constrained Quantization via Reinforcement Learning for Large Language Models](https://openreview.net/forum?id=9aiPOrUn3v)
- [Disentangling the Good From the Bad: Quantization-Induced Flips Are Not Random](https://openreview.net/forum?id=cxWrTgqwLx)
- [Computational Depth Predicts Quantization Sensitivity in Multimodal Models](https://openreview.net/forum?id=k2VA2TJFFL)

**MoE quantization** (3)

- [AlphaQ: Calibration-Free Bit Allocation for Mixture-of-Experts Quantization](https://openreview.net/forum?id=gNcuTCbBdm) ★ ◆ — [interp](../interpretations/AlphaQ-2606.04980/)
- [Route-Consistent Adaptation for Stable Quantization of Mixture-of-Experts Models with Theoretical Guarantees](https://openreview.net/forum?id=qZ58ypkC3E)
- [Structure, Subspace and System: Push the Real Limit of Extremely Low-Bit Quantization for MoE-LLMs](https://openreview.net/forum?id=OQDkkukEEU)

**VLM / VLA / ViT quantization** (11)

- [Comp²VLM: A Hybrid Framework Combining Quantization and Lossless Compression for Efficient Vision-Language Models](https://openreview.net/forum?id=Lr28LWsvm1) *(VLM)*
- [ProQuant: Progressive Quantization-aware Training for Edge MLLMs](https://openreview.net/forum?id=vCwUxyqgph) *(VLM)*
- [Breaking Modality Heterogeneity in Low-Bit Quantization for Large Vision-Language Models](https://openreview.net/forum?id=LmpNnlBWG5) *(VLM)*
- [SPHQuant: Efficient Extreme Low Bit Weight Quantization for Vision-Language Models](https://openreview.net/forum?id=fkP34GiYc2) *(VLM)*
- [ActQuant: Sub-4-bit Action-Guided Backbone Weight-Only Quantization for Vision-Language-Action Models](https://openreview.net/forum?id=7qAjVpGyah) *(VLM)*
- [RPFQ-ViT: Rotated Phase-Frame Quantization for Extremely Low-Bit Weights in Vision Transformers](https://openreview.net/forum?id=XB7p2Y3eXt) *(VLM)*
- [Post-Training Quantization with Gradient-Projected Fisher Approximation for Vision Transformers](https://openreview.net/forum?id=ZWDJy4JaBH) *(VLM)*
- [FTerViT: Fully Ternary Vision Transformer](https://openreview.net/forum?id=9SnaFlb35c) *(VLM)*
- [Not All Tasks Quantize Equally: Fisher-Guided Quantization for Visual Geometry Transformer](https://openreview.net/forum?id=b31hQvoPCd) *(VLM)*
- [Hardware-Friendly Token-Group Activation Quantization for Low-Bit Mamba Super-Resolution](https://openreview.net/forum?id=46hNfjRw3m) *(VLM)*
- [Precision As You Need: Stochastic Computing Is a Dense Adaptive Quantizer](https://openreview.net/forum?id=63tLNzOrMq) *(VLM)*

**Diffusion / video-generation quantization** (8)

- [DiRotQ: Rotation-Aware Quantization for 4-bit Diffusion Transformers](https://openreview.net/forum?id=2vvKmRgMuy) ◆ *(visual-gen)*
- [KroQuant: Kronecker-Structured Block Transforms for Efficient Post-Training Quantization of Diffusion Transformers](https://openreview.net/forum?id=oBmgoOB66g) ◆ *(visual-gen)*
- [LoRaQ: Optimized Low Rank Approximation for 4-bit Quantization](https://openreview.net/forum?id=2S5ArH5uJa) ◆ *(visual-gen)*
- [Exact Channel Decoupling via Joint Diagonalization and Uniform Splicing for Diffusion Transformer Quantization](https://openreview.net/forum?id=mO4pYQLElU) *(visual-gen)*
- [SemanticDialect: Semantic-Aware Mixed-Format Quantization for Video Diffusion Transformers](https://openreview.net/forum?id=OUu9rCOcuz) *(visual-gen)*
- [PermuQuant: Lowering Per-Group Quantization Error by Reordering Channels for Diffusion Models](https://openreview.net/forum?id=bQr7RtVC2C) *(visual-gen)*
- [Q-ARVD: Quantizing Autoregressive Video Diffusion Models](https://openreview.net/forum?id=RMJiMyWid7) *(visual-gen)*
- [DSAQuant: Denoising-Stage-Aligned Quantization-Aware Training for Video Generation](https://openreview.net/forum?id=ed33sAgUBp) *(visual-gen)*


### KV cache (86)

**Eviction / selection scoring** (20)

- [RCSTAT: A Statistical Framework of Relative Contextualization in Transformers](https://openreview.net/forum?id=4kHWCwyprC)
- [Make Each Token Count: Towards Improving Long-Context Performance with KV Cache Eviction](https://openreview.net/forum?id=VBVa8FIJRl)
- [The risk of KV cache compression](https://openreview.net/forum?id=IxNf37GZip)
- [Task-Aware KV Cache Compression for LLM Agents via Utility-Driven Step Pruning](https://openreview.net/forum?id=4z1e71VXI6)
- [Global Importance Estimation for KV Cache Eviction](https://openreview.net/forum?id=N1gDvQ8d8n)
- [Neural Garbage Collection: Learning to Forget while Learning to Reason](https://openreview.net/forum?id=WibVOPxZMf)
- [Fast KVzip: Efficient and Accurate LLM Inference with Gated KV Eviction](https://openreview.net/forum?id=hbemMJsy3u) ◆
- [CompilerKV: Risk-Adaptive KV Cache Compression via Offline Experience Compilation](https://openreview.net/forum?id=MYIR2frWUj)
- [Value-Aware Stochastic KV Cache Eviction for Reasoning Models](https://openreview.net/forum?id=R0GnMD9bkE) ◆
- [Adaptive Mass-Segmented KV Compression for Long-Context Reasoning](https://openreview.net/forum?id=M9KP5PrKtK)
- [Reformulating KV Cache Eviction Problem for Long-Context LLM Inference](https://openreview.net/forum?id=IomgdYliGM) ◆
- [DropKV: Decoupling Residual-Output Perturbation for Near-Optimal KV-Cache Eviction](https://openreview.net/forum?id=UVbaJoD3Qa)
- [SpectralKV: Redundancy-Aware KV Cache Compression via Spectral Coreset Selection](https://openreview.net/forum?id=ttixAKQvFd)
- [MoEZip: Routing-Aware KV Cache Compression for Sparse Mixture-of-Experts LLMs](https://openreview.net/forum?id=R8hTibgKBX)
- [Token Filtering: Online Attention Pruning via KV Similarity for Efficient LLM Inference](https://openreview.net/forum?id=RzG4Ya6AGY)
- [EAT: Eviction-Aware Training for Long-Context LLM Inference on Edge Devices](https://openreview.net/forum?id=4YJpkRqrAO)
- [PatchKV: Weight Space Compensation of KV Cache](https://openreview.net/forum?id=fTgwQmKmJx)
- [EchoKV: Efficient KV Cache Compression via Similarity-Based Reconstruction](https://openreview.net/forum?id=PE7GYmhRfw) ◆
- [ResKV: Residual-based Channel-wise Unstructured Pruning for KV Cache Compression](https://openreview.net/forum?id=PcOi9GxwJj)
- [Training Transformers for KV-Cache Compressibility](https://openreview.net/forum?id=igMG5UgMAj)

**KV quantization / low-bit / lossless transfer** (12)

- [KV Cache Compression via Attention Output Distortion Minimization](https://openreview.net/forum?id=IZ1HIOsJHX)
- [InQuant: In-Place Mixed-Precision KV Cache Quantization via Saliency-Aware Neighbor-Slot Reuse](https://openreview.net/forum?id=2qVEX3Ujtr)
- [Alignment Collapse Under KV Cache Quantization: Diagnosis and Mitigation](https://openreview.net/forum?id=iyno3PkrLm)
- [AdaKVQ: Adaptive Mixed-Precision KV Cache Quantization For Efficient Reasoning Models](https://openreview.net/forum?id=MaITgepVoU)
- [ADKV: A Low-Overhead Adaptive Delta Quantization for KV Cache in LLM Inference](https://openreview.net/forum?id=eg0RKFy1ZG)
- [RankVQ: Low-Rank Parameterized Commutative Vector Quantization for KV Cache Compression](https://openreview.net/forum?id=wBu1wjG1xm)
- [OCTOPUS: Optimized KV Cache for Transformers via Octahedral Parametrization Under optimal Squared error quantization](https://openreview.net/forum?id=PTfy7K7w8o) ◆
- [SnapMLA: Efficient Long-Context MLA Decoding via Hardware-Aware FP8 Quantized Pipelining](https://openreview.net/forum?id=vkrSWou03u) ◆
- [KV-COBRA: KV Cache Compression via Co-Optimized Bit-Rank Allocation](https://openreview.net/forum?id=Gr6czrHyEk) ◆
- [OSCAR: Offline Spectral Covariance-Aware Rotation for 2-bit KV Cache Quantization](https://openreview.net/forum?id=ByTqCb7VnS) ◆
- [TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for Agentic Inference Tasks](https://openreview.net/forum?id=0PStm4OPPJ)
- [SplitZip: Ultra Fast Lossless KV Compression for Disaggregated LLM Serving](https://openreview.net/forum?id=tksnxsc1Fc)

**Sparse retrieval / offload during decode** (8)

- [Sparse Attention as a Range Searching Problem: Towards an Inference-Efficient Index for KV Cache](https://openreview.net/forum?id=htJoIGk2K0)
- [CommunityKV: Efficient Long-Context Decoding via Graph Partitioning](https://openreview.net/forum?id=BNHDGnaga1)
- [DisSparse: Pipelined Top-p Sparse Attention for  Long-Context LLM Serving](https://openreview.net/forum?id=zcxTKrFsxv)
- [LAPrune: Logits-Aligned Scoring Proxy for KV Pruning via Vector Quantization](https://openreview.net/forum?id=YCnekVg1si)
- [Coverage-Verified Sparse Attention: Closed-Loop Quality Control for Long-Context LLM Decoding](https://openreview.net/forum?id=8Z6u3YSO1c) ◆
- [AsdaKV: Attention-Overlap Driven Semantic KV Retrieval for Long-Context LLMs](https://openreview.net/forum?id=njapeOwRUM)
- [SparDA: Sparse Decoupled Attention for Efficient Long-Context LLM Inference](https://openreview.net/forum?id=ebgCEX65Tc) ◆
- [MAGE: All-[MASK] Block Already Knows Where to Look in Block Diffusion LLM](https://openreview.net/forum?id=qf4h7O2aYi)

**Reuse & sharing across requests / agents / models** (17)

- [MiniPIC: Flexible Position-Independent Caching in <100LOC](https://openreview.net/forum?id=bLPv1lSYrI)
- [KVFocus: A Perturbation-Theoretic Token-Risk Score for Selective KV Cache Reuse in RAG](https://openreview.net/forum?id=tTROr3ucO0)
- [HeMeR: Heterogeneous Memory Reconciliation for Embodied Agents via Structured KV Reuse](https://openreview.net/forum?id=xMqv6BYsZv)
- [Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse](https://openreview.net/forum?id=ImLkPKhbKo) ◆
- [Towards Direct Latent-Space Synthesis for Parallel Branches in LLM-Agent Workflows](https://openreview.net/forum?id=Og5N7tTV6X)
- [AgentKVShift: Efficient KV Cache Reuse for Agentic Memory Systems](https://openreview.net/forum?id=5uRXWGrFvm)
- [Bridging the Gap: Position-Independent Cache Reuse for Hybrid SSM-Attention Architectures](https://openreview.net/forum?id=SZ24HRIAMK)
- [KV-PRM: Efficient Process Reward Modeling via KV-Cache Transfer for Multi-Agent Test-Time Scaling](https://openreview.net/forum?id=gdMVW6Iny8)
- [HybridCache: Enhancing Prefix Caching for Linear–Softmax Language Models](https://openreview.net/forum?id=ZlPah7doRw)
- [KV Packet: Recomputation-Free Context-Independent KV Caching for LLMs](https://openreview.net/forum?id=Cr4h2QelRG)
- [Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management](https://openreview.net/forum?id=cY4gQCRJvN)
- [GCD: Correcting Hidden-State Bias in Off-Policy Agentic RL](https://openreview.net/forum?id=GHjzEOgABS)
- [EngramState: Loadable Tool Priors for Efficient Function Calling](https://openreview.net/forum?id=ev5gqvsLa0)
- [Memory Inception: Latent-Space KV Cache Manipulation for Steering LLMs](https://openreview.net/forum?id=Z45sLXr4O9)
- [InduceKV: Fixed-Footprint Continual Adaptation of Multimodal LLMs via Inducing KV Memories](https://openreview.net/forum?id=Jb8bv8eTGB)
- [Urgency-Aware Autoregressive VLMs for Unanticipated Healthcare Occurrences](https://openreview.net/forum?id=oZu1lEHGvj)
- [OxyGen: Unified KV Cache Management for VLA Inference under Multi-Task Parallelism](https://openreview.net/forum?id=pGA2narTk6)

**Architecture-level KV reduction** (6)

- [Context as Low-Rank Weights: Bounded Parametric Dynamic Memory for Long-Context Modeling](https://openreview.net/forum?id=ndegfU6uMP)
- [Virtual Head Attention](https://openreview.net/forum?id=6chRc0Xfxr)
- [Dual Dimensionality for Local and Global Attention](https://openreview.net/forum?id=Zujn6IDCvy)
- [DepthGraft: Structural Regularization through Hierarchical Cross-Layer KV Reconstruction](https://openreview.net/forum?id=RaqeCKA8Ch)
- [Scratchpad Patching: Decoupling Compute from Patch Size in Byte-Level Language Models](https://openreview.net/forum?id=L1cO6MnwfR)
- [Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference](https://openreview.net/forum?id=9iKWH7TwxX)

**Diffusion-LM KV caching** (2)

- [Polestar: Drift-Aware Cache Calibration and Token Commitment for Efficient Inference of Diffusion LLMs](https://openreview.net/forum?id=AsdJ0sPsgT)
- [EntropyCache: Decoded Token Entropy Guided KV Caching for Diffusion Language Models](https://openreview.net/forum?id=QX9lXOB8FY)

**VLM / video-understanding KV** (9)

- [CoRDS: Coreset-Based Representative and Diverse Selection for Streaming Video Understanding](https://openreview.net/forum?id=IJR2muDUYS) *(VLM)*
- [Q-ViK: Question-Guided Visual KV Cache Eviction for Large Vision-Language Models](https://openreview.net/forum?id=xvyNCwtt1q) *(VLM)*
- [Going Down Memory Lane: Scaling Tokens for Video Stream Understanding with Dynamic KV-Cache Memory](https://openreview.net/forum?id=vRUJgq7mDv) *(VLM)*
- [Static-Dynamic Disentanglement for Efficient Multi-Frame Vision-Language-Action Models](https://openreview.net/forum?id=lhhOfpsgc5) *(VLM)*
- [Look Before You Reason: Implicit Visual Thinking for Efficient Multimodal Reasoning](https://openreview.net/forum?id=tDZnYu9iz9) *(VLM)*
- [TACT-KV: Tri-Axis Cosine Transform for Compressing Volumetric KV Caches in Medical VLMs](https://openreview.net/forum?id=OU6bVNsqd3) *(VLM)*
- [ReToken: Improving Long-Context VLMs with Visual Retrieval Token](https://openreview.net/forum?id=3wq3a93YtO) *(VLM)*
- [TwinPrune: Density-Aware Two-Phase Token Pruning for Vision-Language Models](https://openreview.net/forum?id=cmNvJykWg5) *(VLM)*
- [FrameVGGT: Coherence-Preserving Memory for Bounded Streaming Geometry](https://openreview.net/forum?id=FFNTtlQxxZ) *(VLM)*

**Visual-generation KV / feature caches** (12)

- [HeatKV: Head-tuned KV-cache Compression for Visual Autoregressive Modeling](https://openreview.net/forum?id=mPOtDA3Wld) *(visual-gen)*
- [VideoMLA: Low-Rank Latent KV Cache for Minute-Scale Autoregressive Video Diffusion](https://openreview.net/forum?id=LWMSPE1KSY) *(visual-gen)*
- [Z-Cache: Accelerating Diffusion Transformers via Self-Reflection](https://openreview.net/forum?id=18HPiP28RE) *(visual-gen)*
- [Map-Guided Caching: A Global Perspective for Efficient Diffusion Transformer](https://openreview.net/forum?id=OIRkHEYjkM) *(visual-gen)*
- [Dynamics-Aware Sparse Attention for Efficient Autoregressive Video Diffusion](https://openreview.net/forum?id=CAkj6hGR35) *(visual-gen)*
- [VAR-Q: Tuning-free KV Cache Quantization for Visual Autoregressive Image and Video Generation](https://openreview.net/forum?id=cKR2ed5g34) *(visual-gen)*
- [OmniMem: Scalable and Adaptive Memory Retrieval for Long Video Generation](https://openreview.net/forum?id=lJpXhbi9az) *(visual-gen)*
- [Addressable Memory for Video World Models](https://openreview.net/forum?id=TCL6m7hsBg) *(visual-gen)*
- [Focused Forcing: Content-Aware Per-Frame KV Selection for Efficient Autoregressive Video Diffusion](https://openreview.net/forum?id=vvkRFRkj8O) *(visual-gen)*
- [What Remains in Sight? Autoregressive Video Decoding as Representation-Guided Context Rewriting](https://openreview.net/forum?id=qPau1JT3fL) *(visual-gen)*
- [MedCache: Training-Free Spatially Aware Caching for Accelerated Medical Video Generation](https://openreview.net/forum?id=nJdSfl9uaK) *(visual-gen)*
- [Learning-to-Memorize: Dynamic Context Management for Long-Horizon Autoregressive Video Generation](https://openreview.net/forum?id=CfeDlcqmdj) *(visual-gen)*


### Pruning, low-rank & distillation (43)

**Unstructured / semi-structured pruning** (11)

- [A Free Lunch in LLM Compression: Revisiting Retraining after Pruning](https://openreview.net/forum?id=fXCIZretcP)
- [Scattered by Design: Why Per-Output Pruning Resists Structured Compression](https://openreview.net/forum?id=P0XAEBRFU2)
- [PATCH: Learnable Tile-Level Hybrid Sparsity for LLMs](https://openreview.net/forum?id=ABuaxVr804)
- [FiedlerPrune: Connectivity-Preserving Cross-Layer Pruning for Large Language Models](https://openreview.net/forum?id=1bEsw4hL3W)
- [The Sparsity Whisperer](https://openreview.net/forum?id=SkASoryYLq)
- [How Does Pruning Change Decisions in Large Language Models?](https://openreview.net/forum?id=XtuLvmYlSD)
- [Block-OBS-GS: Exact Per-Block Joint Brain Surgery with Gauss–Seidel Refinement for LLM Pruning](https://openreview.net/forum?id=TgdviE0ING)
- [Unifying Sparsity and Discreteness: One-Shot Pruning for Quantized LLMs via Discrete Optimization](https://openreview.net/forum?id=dMShldodM4)
- [TOM-Pruning: Target-aware Output Manifold for LLM Pruning](https://openreview.net/forum?id=Mv31DAbjkw)
- [Beyond Masked Sparsity: SNACK Enables Truly Sparse Neural Networks on GPU](https://openreview.net/forum?id=hoB9d0ONXQ)
- [SCHTs: A Semi-Structured Dynamic Sparse Training Framework for Hardware-Efficient Deep Learning](https://openreview.net/forum?id=k4WBIO9Tw0)

**Structured / depth / layer pruning** (12)

- [Beyond Adjacent Layers: Graph-Guided Layer Fusion for Compressing Large Language Models](https://openreview.net/forum?id=VvbFs1vt1f) ◆
- [On the Efficiency of Structured Pruning in Small Language Model Pretraining](https://openreview.net/forum?id=DMQt7OrYIm)
- [CORP: Closed-Form One-shot Representation-Preserving Structured Pruning for Transformers](https://openreview.net/forum?id=echydG0ikq)
- [Generation-Drift-Guided Block Pruning for Large Language Models](https://openreview.net/forum?id=UqSplWfSWJ)
- [LoopPrune: Evolutionary Module Selection with Iterative Execution for Efficient Large Language Model Compression](https://openreview.net/forum?id=KSdT4wLb1i)
- [POP: Online Structural Pruning Enables Efficient Inference of Large Foundation Models](https://openreview.net/forum?id=E5kkSzO2hf)
- [Ghosted Layers: Unconstrained Activation Alignment for Recovering Layer-Pruned LLMs](https://openreview.net/forum?id=QdursVtog1) ◆
- [SliMOO: Interpretable Multi-Objective Evolutionary Search for LLM Depth Pruning](https://openreview.net/forum?id=KkPVejhpML) ◆
- [Dense Structural Compression of Transformers via Gauge-Correct Channel Removal](https://openreview.net/forum?id=qq8R6cSNpW)
- [Measuring Layer-wise Intrinsic Dimensionality of FFNs in LLMs via PCA](https://openreview.net/forum?id=UpWBgsC6IR) ◆
- [SKIM: Pruning Large Language Model Agents via Selective Knowledge Informed Masking](https://openreview.net/forum?id=QLGlAPvyfZ)
- [Contrastive Retrieval Heads for Improved Attention-Based Reranking](https://openreview.net/forum?id=el3L9KxeOE)

**Low-rank / dictionary / factorization** (11)

- [DictLLM: Post-training Compression of Large Language Model with Dictionary Kernels](https://openreview.net/forum?id=d0p33Top6I)
- [T-ReX: Learning Tile-Reuse Indexes for Structured Model Compression](https://openreview.net/forum?id=WPzHvuYvOo)
- [Taking Low-Rank LLM Compression a Step Further: A Global Perspective with Fused Inference](https://openreview.net/forum?id=IdTyUsG3dN)
- [COMPOT: Calibration-Optimized Matrix Procrustes Orthogonalization for Transformers Compression](https://openreview.net/forum?id=eOWznbUyhS)
- [LSVD: Loss-Aware Low-Rank Approximation for Efficient Low-Precision Vision-Language Models](https://openreview.net/forum?id=M4tqmEOVbT)
- [Efficient LLM Adaptation with Forward-Only Passes](https://openreview.net/forum?id=ux9eaZ3bxm)
- [Sparsely Wired Mortal LLM Inference](https://openreview.net/forum?id=ejeR3w4yxG)
- [DyRA: Dynamic Residual Approximation for Efficient Matrix Multiplication in DNNs](https://openreview.net/forum?id=0lCatrrRNf)
- [ROCKET: Rapid Optimization via Calibration-guided Knapsack-Enhanced Truncation for Efficient Model Compression](https://openreview.net/forum?id=BiaBywmZp3)
- [GeoPair: Geometry-Preserving Cross-Layer Factorization for Training-Free Transformer Compression](https://openreview.net/forum?id=aT3fx6NjSJ)
- [Predictive Geometry of Hidden Trajectories in Transformers](https://openreview.net/forum?id=2abHWd81WV)

**Activation / contextual sparsity** (3)

- [SVDP: Training-Free Contextual Sparsity Predictors for Fast LLM Inference](https://openreview.net/forum?id=em7XpU5sBc)
- [NorSA: Accelerating LLM Decoding via Normalized Sparse Activation](https://openreview.net/forum?id=DvzLG9N5Dx)
- [Bug or Feature²: Weight Drift and Activation Sparsity](https://openreview.net/forum?id=o1pategtiw)

**Distillation for compression** (6)

- [WASD: Wasserstein-based Knowledge Distillation for Large Language Models](https://openreview.net/forum?id=FGlwR3s9v3) ◆
- [HEED: Density-Weighted Residual Alignment for Hybrid Vision-Language Model Distillation](https://openreview.net/forum?id=gNV0DzH5iz)
- [Pruning and Distilling Mixture-of-Experts into Dense Language Models](https://openreview.net/forum?id=hmvlyb1yQu) ◆
- [μLM: Rethinking Sub-100M Language Models through Memory-First Design](https://openreview.net/forum?id=yochffTF7t)
- [MobileWan: Closing the Quality Gap for Mobile Video Diffusion](https://openreview.net/forum?id=WL3m8Uy2Gb) ◆
- [Transfer Entropy as a Measure of Information Flow in VLMs and LLMs](https://openreview.net/forum?id=Z3QSYA86Ix)


### MoE compression & offload (subset of the MoE cluster)

**Expert pruning / merging / offload** (8)

- [Towards Principled Fine-Grained MoE Expert Pruning via Pseudo-Boolean Approximation](https://openreview.net/forum?id=3mjFgM0ciF)
- [FlexMoE: Learning One-for-All Multi-Budget Expert Pruning for Flexible MoE Deployment](https://openreview.net/forum?id=dTCZtqedSq)
- [Modality-Aware Expert Pruning for MoE-Based Multimodal Large Language Models](https://openreview.net/forum?id=ycGTW508pr)
- [LightMoE: Reducing Mixture-of-Experts Redundancy through Expert Replacing](https://openreview.net/forum?id=2khLPBzsDi) ◆
- [CECAR: Cache & Expert Co-Aware Routing Accelerates On-Device Inference of MoE LLMs](https://openreview.net/forum?id=UBnFBfqZgu)
- [MoE-SpAc: Efficient MoE Inference Based on Speculative Activation Utility in Heterogeneous Edge Scenarios](https://openreview.net/forum?id=PzDCaziC8F)
- [Dynamic Expert Sharing: Decoupling Memory from Parallelism in Mixture-of-Experts Diffusion LLMs](https://openreview.net/forum?id=5jLBdUevsd)
- [dMoE: dLLMs with Learnable Block Experts](https://openreview.net/forum?id=OMfRyEM1p5)


### Diffusion-model acceleration outside quant/KV (radar `diffusion` bucket; classifier coverage is partial)

**In-scope: DiT feature caching, sparse attention, token reduction** (21)

- [IdealCache: Rethinking Cache Scheduling in Diffusion Transformers via Ideal Trajectories](https://openreview.net/forum?id=3jq55sxmcq) *(visual-gen)*
- [FreqCa: Accelerating Image generation and Editing via Frequency-Aware Caching](https://openreview.net/forum?id=xRAhPVJ1wk) *(visual-gen)*
- [FADE: Fractional Anomalous Dynamics Extrapolation for Training-Free Diffusion Transformers Acceleration](https://openreview.net/forum?id=mM9yiKjZ8m) *(visual-gen)*
- [CuBic: Curvature-Driven Dynamic Inference Caching for Fast, High-Fidelity Flow Matching](https://openreview.net/forum?id=ome95BvF3y) *(visual-gen)*
- [Tikhonov-Stabilized Bezier Representation Forecasting for Training-free Diffusion Acceleration](https://openreview.net/forum?id=6cYL3DrquA) *(visual-gen)*
- [CoDMD: Copula-aware Distribution Matching Distillation for Fast Video Generation](https://openreview.net/forum?id=AtixmYM4CB) *(visual-gen)*
- [SpargeAttention2: Trainable Sparse Attention via Hybrid Top-k+Top-p Masking and Distillation Fine-Tuning](https://openreview.net/forum?id=CHKbRr1YwB) *(visual-gen)*
- [SLA2: Sparse-Linear Attention with Learnable Routing and Quantization-aware Training](https://openreview.net/forum?id=mTASL9d9xh) *(visual-gen)*
- [Parameterized Stripe Attention for Efficient Video Generation](https://openreview.net/forum?id=rJkErQ4C6o) *(visual-gen)*
- [PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers](https://openreview.net/forum?id=eBE11Hq3CA) *(visual-gen)*
- [iCATS: Fast Video Generation via Interaction-Aware Sparse Attention and Timestep-Adaptive Sparsity](https://openreview.net/forum?id=PtTQa5xo9Q) *(visual-gen)*
- [HyperVAttention: Efficient Sparse Attention with Spatio-Temporal Clustering for Video Diffusion](https://openreview.net/forum?id=NlRG5IrLFS) *(visual-gen)*
- [MonarchRT: Efficient Attention for Real-Time Video Generation](https://openreview.net/forum?id=uq5wy9i8fB) *(visual-gen)*
- [AsymHP: Load-Balanced Sparse Attention for Video Diffusion Transformers](https://openreview.net/forum?id=XyeAckrYOC) *(visual-gen)*
- [Attend Locally, Remember Linearly: Linear Attention as Cross-Frame Memory for Autoregressive Video Diffusion](https://openreview.net/forum?id=BScHl5MZ8h) *(visual-gen)*
- [Which Tokens to Merge? Diffusion Dynamics for Efficient Image Generation](https://openreview.net/forum?id=cDWOMIJrbJ) *(visual-gen)*
- [LIPAR: Latent Inter-Frame Pruning with Attention Recovery](https://openreview.net/forum?id=rREHWFZNpH) *(visual-gen)*
- [Dynamic Video Generation: Shaping Video Generation Across Time and Space](https://openreview.net/forum?id=XFSYmKLhpv) *(visual-gen)*
- [DC-DiT: Adaptive Compute and Elastic Inference for Visual Generation via Dynamic Chunking](https://openreview.net/forum?id=ue644x6zvR) *(visual-gen)*
- [AsymPipe: Accelerating Large-scale DiTs Image Editing via Asymmetry-Aware Pipeline Parallelism](https://openreview.net/forum?id=zvdQTz8byr) *(visual-gen)*
- [Accelerated Image Editing via Consistency-Aware Source Token Pruning](https://openreview.net/forum?id=mrTRzrrt4V) *(visual-gen)*

**Judged out of scope by the classifier, listed for completeness** (7)

- [Importance-Aware Pruning for Diffusion Models](https://openreview.net/forum?id=T8T0WvMWpg) *(visual-gen)*
- [PARE: Pruning and Adaptive Routing for Efficient Video Generation](https://openreview.net/forum?id=WSWLqEZjZV) *(visual-gen)*
- [ManifoldCache: Training-Free Diffusion Acceleration via Constraint Manifold Caching](https://openreview.net/forum?id=IfSl3ULbla) *(visual-gen)*
- [Cache the Future: Training-Free Self-Revision for Diffusion Transformer Acceleration](https://openreview.net/forum?id=r6WJ2zUzRI) *(visual-gen)*
- [SARA: Step-Adaptive Rank Adjustment for Diffusion Inference Acceleration](https://openreview.net/forum?id=cRkKhecFAQ) *(visual-gen)*
- [DynamicRad: Content-Adaptive Sparse Attention for Long Video Diffusion](https://openreview.net/forum?id=joj70kq2fc) *(visual-gen)*
- [GeoSPRINT: Geometric Redundancy-Aware Step Pruning for Inference in Diffusion Trajectories](https://openreview.net/forum?id=qj6phkQ9Bx) *(visual-gen)*

