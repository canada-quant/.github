# Canada Quant Labs

Canada's open-weight model lab.

We train, quantize, and deploy sovereign AI models on Canadian Blackwell silicon — for the regulated industries that can't run on someone else's API.

**What we do**
- Post-training on open base models (SFT, DPO, GRPO, RLAIF)
- Production quantization recipes (W4A16, NVFP4, MXFP4)
- Self-trained speculative-decoding drafters (DFlash2) for the models we serve — three generations for GLM-5.3-Flash
- Audited, air-gapped deployment with eval evidence and MRM docs

**Where we work**
- Legal · Medical · Defence · Finance
- Headquarters: Victoria, BC
- Compute: NVIDIA DGX B300 at Equinix KA1 (Kamloops, BC) · 2× DGX Spark (GB10, SM121) serving cluster

**Upstream**
- Contributors to vLLM, llm-compressor, compressed-tensors

**Open artifacts** — [12 public checkpoints on Hugging Face](https://huggingface.co/canada-quant) (**112,500+ all-time downloads**), every one shipped with its recipe, eval methodology, and engineering log · [100K+ milestone writeup](https://cql.ca/news/100k-downloads.html)

**Benchmarks** — [CanLegal Bench](https://canlegalbench.com/) (`v0.8.3`, live public leaderboard): 14,547 primary-source Canadian legal records across 17 task types and 14 jurisdictions (30.8% in French, common law and civil law), five frontier models scored closed-book · [writeup](https://cql.ca/news/canlegal-bench-leaderboard.html)

**Sovereign API** — [api.cql.ca/v1](https://app.cql.ca/docs) (`Digby-Dart-1` at `$0.14/$0.70 CAD` · `DeepSeek-V4.1-Flash-1214` at `$0.40/$1.60 CAD` (98% off cache, 1M ctx, ZDR) · `$20 CAD` welcome credit at [app.cql.ca/signup](https://app.cql.ca/signup)) · Dedicated Canadian clusters (up to 80% ACAF): [cql.ca/sovereign-compute.html](https://cql.ca/sovereign-compute.html)

Partnerships · partnerships@cql.ca
Press · press@cql.ca
Web · [cql.ca](https://cql.ca)

---

## DeepSeek-V4.1-Flash-1214 · Hopper W4A8 + MXFP4-Engram · Dec 2026

The first dedicated **NVIDIA Hopper (`SM90`: H100 / H200)** build of [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **383.69 GiB (−91.6 GiB / −19.3% vs upstream)**, running unmodified on public mainline **`vllm/vllm-openai:nightly` (`≥ 0.35.0rc1`)** with zero patches.

→ [**canada-quant/DeepSeek-V4.1-Flash-1214-Hopper-W4A8**](https://huggingface.co/canada-quant/DeepSeek-V4.1-Flash-1214-Hopper-W4A8) · Blackwell sibling: [**DeepSeek-V4.1-Flash-1214-NVFP4**](https://huggingface.co/canada-quant/DeepSeek-V4.1-Flash-1214-NVFP4) · Live Canadian API: [**api.cql.ca/v1**](https://app.cql.ca/docs#deepseek-v41) (`$0.40 / $1.60 CAD`, `98%` off cache reads, `1M` ctx, ZDR)

- **Zero-patch SM90 kernel unlock:** Byte-identical upstream QAT MXFP4 routed experts (`HummingGroupedExperts` **W4A8** on all 43 MoE layers) + lossless `[32, 32] → [128, 128]` `ue8m0` FP8 repack of all 355 non-expert linear layers (`max rel L2 = 0.0004%`, activating native SM90 `DeepGEMM` **W8A8** and eliminating `BF16Mxfp8LinearMethod`'s `3×` weight VRAM copy) + our `97.57 GiB` min-MSE MXFP4 Engram (`cosine 0.9938`).
- **Two verified `8× H100 80GB PCIe` recipes (`1M` ctx, `20/20` quality + `64K` NIAH PASS):**
  - **Unified Long-Context Coding (`TP=8 · EP=8`, `k=4`):** **`37.36 GiB/GPU`** (`−16.6 GiB/GPU`), **`8.52M` unified GPU KV tokens (`3.7×` baseline)**, `2.72s` 64K NIAH prefill, `1,099 tok/s` @ `c=16` (`+40%`), **`3,726 tok/s`** pure/cached decode @ `c=256`, live-proven at `1,520–1,806 tok/s` (`55–97 tok/s/stream`) on `api.cql.ca`.
  - **High-Concurrency API (`DP=4 · TP=2 · EP=8`, `k=2`, `/dev/shm` shared Engram):** **`41.97 GiB/GPU`**, **`34.63M` GPU KV tokens (`15.0×` baseline!)**, **`2,739 tok/s` @ `c=64` (`+63%`)**, **`3,519 tok/s` @ `c=128` (`+61%`)**, **`4,448 tok/s` @ `c=256`** (1K uncached) and **`7,866 tok/s` @ `c=256`** (cached/pure decode).

---

## DeepSeek-V4.1-Flash-1214 · Calibrated NVFP4 + MXFP4-Engram · Dec 2026

Our **zero-compromise, activation-calibrated NVFP4 + min-MSE MXFP4-Engram** build of [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (552B MoE / 763B total with Engram, 1M context, native vision, MIT) — **399.51 GiB (−75.7 GiB vs upstream)**, running out-of-the-box on **public mainline `vllm/vllm-openai:nightly` (`≥ 0.35.0rc1`)** with zero custom patches.

→ [**canada-quant/DeepSeek-V4.1-Flash-1214-NVFP4**](https://huggingface.co/canada-quant/DeepSeek-V4.1-Flash-1214-NVFP4) · Live Canadian API: [**api.cql.ca/v1**](https://app.cql.ca/docs#deepseek-v41) (`$0.40 / $1.60 CAD` per 1M tokens, 98% off cache reads, 1M ctx, ZDR)

- **Real per-expert activation calibration:** 512-prompt diverse sweep (`76,641` tokens, `15,204 / 15,360` = `98.98%` active expert coverage) measuring both `w13_input_scale` and `w2_input_scale` per routed expert (avoiding the `~1,124×` scale error of uncalibrated `input_scale = 1.0` NVFP4 transcodes) + min-MSE MXFP4 Engram (`188.8 → 97.6 GiB`, cosine `0.9938`) + byte-identical DSpark MTP-3 drafter, vision tower, and FP8 attention.
- **Blackwell (`4× B200` `TP=4`, native W4A4):** **`11,827.4 tok/s`** @ `c=64` (`+4.7%` vs upstream; `+8.3%` @ `c=4`), `−25.3%` lower `c=64` TTFT (`205.9 ms`), **`101.89 GiB/GPU`** weights (`−26.4 GiB/GPU`), **`7,519,417` GPU KV tokens (`4.76×` concurrency)**, `98.00%` GSM8K-300 (`+0.33 pp`), `96.95%` HumanEval-164. Also live-verified at `TP=2` on **`2× B200`** (`152.83 GiB/GPU`, `619K` KV tokens) and fits **`2× B300`** and **`4× RTX PRO 6000 96GB`** (`77.56 GiB/GPU` with Engram CPU offload).
- **Hopper (`8× H100 80GB NVLink` `TP=8`, automatic `Humming` W4A16):** **`98.78%` HumanEval-164 (`162/164`, `+1.22 pp` vs upstream)**, **`97.67%` GSM8K-300** (exact parity), `2/2` parallel tool calling PASS, `247.6 tok/s` single-stream (`53.3 ms` TTFT), `2,712.9 tok/s` @ `c=64`, `53.96 GiB/GPU`, `1.63M` GPU KV tokens — cutting hourly hosting cost by **−60%**.

---

## Digby-Dart-1 & Canadian Sovereign API · Dec 2026

Our flagship Canadian sovereign multimodal reasoning model (**37.26 GiB native FP8**, full **1,048,576-token (1M) context on a single 80–96 GB GPU**, Vision, Tool Calling, MTP-3) — live alongside `DeepSeek-V4.1-Flash-1214` on **`https://api.cql.ca/v1`** (`$20 CAD` welcome credit for new verified accounts).

- **Verified 11-benchmark suite:** `98.78%` HumanEval (`162/164`), `92.68%` HumanEval+, `98.18%` GSM8K-Platinum, `92.33%` IFEval, `84.14%` MMLU-Pro (`85.24%` answered), `93.33%` AIME 2024 exact (`28/30`), `83.33%` GPQA-Diamond (`xhigh`), `0.00%` direct propaganda (`99.94%` across 1,606 prompts), and `90.67%` `CanadaNeutralEval` (`100%` geopolitics & EN/FR/ZH language accuracy).
- **API Pricing (CAD):** `Digby-Dart-1` **`$0.14 / $0.70 CAD`** per 1M in/out · `DeepSeek-V4.1-Flash-1214` **`$0.40 / $1.60 CAD`** per 1M in/out (`$0.0080` cache read) · Sovereign web search (`$0.011 CAD`) & markdown fetch (`$0.007 CAD`).
- **Dedicated Canadian Compute:** Up to **80% federal ACAF reimbursement** on single-tenant Canadian GPU clusters in British Columbia ([cql.ca/sovereign-compute.html](https://cql.ca/sovereign-compute.html)).

Docs & signup: [app.cql.ca/docs](https://app.cql.ca/docs) · [app.cql.ca/signup](https://app.cql.ca/signup) · Writeup: [cql.ca/news/digby-dart-1-preview.html](https://cql.ca/news/digby-dart-1-preview.html).

---

## CanLegal Bench · Oct 2026

Our public Canadian legal-reasoning benchmark and leaderboard at [**canlegalbench.com**](https://canlegalbench.com/) (`v0.8.3`, audit-remediated 6 Oct 2026).

- **Scope:** **14,547 primary-source records** across **17 task types** (citation verification, lookup, holdings, resolution; statute & regulation QA, limitation periods, temporal reasoning; case outcomes, treatment, standard of review, doctrine shift, tribunal QA; issue spotting, multi-doc reasoning, jurisdiction routing; bijural common-law/civil-law equivalence) and **14 jurisdictions** (**30.8% in French**).
- **Protocol:** Closed-book (no retrieval or web search), strict judge-scored accuracy with unweighted 17-task suite means and 95% confidence intervals. Five frontier models scored on the public leaderboard.

Writeup: [cql.ca/news/canlegal-bench-leaderboard.html](https://cql.ca/news/canlegal-bench-leaderboard.html) · Leaderboard: [canlegalbench.com/#leaderboard](https://canlegalbench.com/#leaderboard).

---

## GLM-5.3-Flash DFlash2-G — our own speculative drafter · Sep 2026

Our **self-trained drafter**, not a quant: a [DFlash2](https://github.com/z-lab/dflash) block-diffusion speculative-decoding drafter for [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash), trained against our own W4A16-MTP quant on **736,675 self-generated samples**. Every completion was regenerated by the target model itself, from public-instruction-set prompts including real user chat, tool calling and hard math. No third-party drafter weights or traces anywhere in the training path. **Apache-2.0.**

→ [**canada-quant/GLM-5.3-Flash-DFlash2-G**](https://huggingface.co/canada-quant/GLM-5.3-Flash-DFlash2-G) · serving stack: [**canada-quant/vllm-glm53-flash-sm121**](https://github.com/canada-quant/vllm-glm53-flash-sm121) (Apache-2.0 — one-command serving of GLM-5.3-Flash W4A16 + DFlash2 drafter on 2× DGX Spark: TP=2 + expert-parallel, 262K context, fp8 KV, K=7; its `drafter/` folder holds the eval kit and every raw measurement)

**Measured** — ~1.84B parameters, block size 8 → K=7 speculative tokens, 9 hidden-state taps on the target. Same hardware, same protocol (500 held-out prompts, thinking ON, 8× B300): **3.676 mean acceptance at K=7 vs 3.632 for the incoai reference, and 3.697 vs 3.667 single-stream**. Both leads are outside the ±0.015 run-to-run noise; G is the first of our drafters to beat the reference on acceptance. Where it is still level or short: K=4 3.088 vs 3.136; 4,096-token traces 3.478 vs 3.473 (parity); raw c16 throughput 1,410 vs 1,425 tok/s. Lineage: [`-E`](https://huggingface.co/canada-quant/GLM-5.3-Flash-DFlash2-E) 3.561 (15 Sep) → [`-F`](https://huggingface.co/canada-quant/GLM-5.3-Flash-DFlash2-F) 3.626 (24 Sep, parity) → `-G` 3.676 (25 Sep). All three stay up with their records. G has been the drafter-of-record on our 2× DGX Spark stack since 25 Sep, and it is the latency drafter in the 8× H100 recipe below (181.2 tok/s single-stream, +34% vs TP=8 spec-off).

**Memory and long context (corrected 4 Oct 2026)** — E, F and G have eight full-attention layers, so the drafter's cache grows with the whole context: about 3× the KV cache per token (366,749 tokens in an 8 GiB pool and 888,729 in 16 GiB, against 1,360,420 in 9 GiB with the reference drafter). We run G at 262K on 2× DGX Spark, up to 800K with a 16 GiB pool; 1M on Spark is validated with the reference drafter only. For long context or non-English text, use the model's built-in MTP head (k=3). A community user also found G 20–30% slower on non-English text and faster on English code; serving notes and Spark recipes live in [`canada-quant/vllm-glm53-flash-sm121`](https://github.com/canada-quant/vllm-glm53-flash-sm121).

Writeup: [cql.ca/news/glm-5-3-flash-h100-nvfp4-vision.html](https://cql.ca/news/glm-5-3-flash-h100-nvfp4-vision.html).

---

## GLM-5.3-Flash W4A16-MTP · Aug 2026

INT4 weight-only quantization of [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) with the **BF16 MTP draft head preserved** for speculative decoding — **177.7 GiB (−70%)**. It serves the full **1M-token context** on 2× DGX Spark (validated with the reference drafter) or 2× H200, and 262K–512K on 4- and 8-GPU H100, H200 and RTX PRO 6000 configurations. MIT.

→ [**canada-quant/GLM-5.3-Flash-W4A16-MTP**](https://huggingface.co/canada-quant/GLM-5.3-Flash-W4A16-MTP)

**Measured** — only the 36,288 routed-expert GEMMs are INT4 (group-128, GPTQ); attention, router, shared experts, embeddings, the vision tower, and the MTP head stay BF16.

- **8× H100, vs NVIDIA's own NVFP4 checkpoint on the same rig:** **2,418 vs 2,299.84 at c256 (+5.1%)**, both without speculative decoding; c128 is a dead heat. Single-stream **181.2 vs 122.56 tok/s (+47.8%)** is our drafter recipe against NVFP4 run without speculation. The checkpoint does ship an MTP layer, which we missed (corrected 4 Oct 2026); a with-MTP NVFP4 arm on H100 has not been run. On Hopper, NVFP4 runs through FP4 emulation.
- **First formal vision evals** (same rig, lmms-eval 0.7.3 specs): **MMMU val 0.747** vs 0.68 NVFP4 · **OCRBench 888** vs 882.
- **Quality:** AIME 2026 **85.0%** (102/120, +5.0 pt over the EXL3 arm, matched protocol); AIME 2025 0.883 vs NVFP4 0.900 on H100 (within noise); GPQA-Diamond within noise; GSM8K 0.97.
- **2× DGX Spark, honestly:** vs EXL3 we are +10.4% single-stream and +31–39% on long prefill, while EXL3 leads mid-concurrency. In our 27 Sep matched head-to-head, NVIDIA's NVFP4 checkpoint on its own serving stack (with the incoai drafter) **led all 28 cells**, widest at deep context. Our one measured win there was stability at depth.
- **Published 4× H200 recipe:** 195 → 1,954 output tok/s from c1 to c256; 2× H200 admits a 929K-token prompt on two GPUs. RTX PRO 6000: parity with NVFP4 (±0.7%).

Every grid is in the model card's [BENCHMARKS.md](https://huggingface.co/canada-quant/GLM-5.3-Flash-W4A16-MTP/blob/main/BENCHMARKS.md). Writeups: [launch](https://cql.ca/news/glm-5-3-w4a16-mtp.html) · [a month in](https://cql.ca/news/glm-5-3-flash-h100-nvfp4-vision.html).

---

## Hy3 W4A16-MTP · Jul 2026

A 4-bit weight quantization of [Tencent Hy3](https://huggingface.co/tencent/Hy3) (295B-parameter MoE, 21B active) that keeps the multi-token-prediction (MTP) draft layer in BF16. It **matches the FP8 release on quality at 57% of the footprint** (≈598 GB BF16 → 172 GB), runs on 8×H100-80GB with headroom (4×H100 at TP=4), and its preserved MTP layer is **worth +40% single-stream throughput over the same-scheme quant that shipped without it**. Apache-2.0.

→ [**canada-quant/hy3-w4a16-mtp**](https://huggingface.co/canada-quant/hy3-w4a16-mtp) · calibration data: [canada-quant/hy3-w4a16-mtp-calibration](https://huggingface.co/datasets/canada-quant/hy3-w4a16-mtp-calibration)

Quality is statistically indistinguishable from `tencent/Hy3-FP8` on the same harness (8×H100): AIME24/25 70.0/83.3, MATH-500 94.0, GPQA-diamond 88.4. Speed: 144 output tok/s at concurrency 1 with MTP k=2; k=1 tops the whole 12-config matrix at c=8 (822 tok/s) and c=32 (2,146 tok/s, **+21% over FP8**). Serving: stock vLLM ≥ 0.25, no patches; native 256K context validated.

Writeup: [cql.ca/news/hy3-w4a16-mtp.html](https://cql.ca/news/hy3-w4a16-mtp.html).

---

## GLM-5.2 W4A16-MTP · Jun 2026

GLM-5.2 (744B MoE, ~40B active, MLA + DeepSeek Sparse Attention, native 1M context, MIT). We shipped one artifact: **W4A16 INT4** on the routed experts with the **BF16 MTP draft head preserved** for speculative decoding (attention, dense layers 0–2, shared experts, router, embeddings, lm_head, and MTP layer 78 stay BF16).

| Repo | Routed experts | MTP | On-disk | Hardware | Notes |
|---|---|---|---|---|---|
| [GLM-5.2-W4A16-MTP](https://huggingface.co/canada-quant/GLM-5.2-W4A16-MTP) | W4A16 INT4 g=128 (GPTQ) | yes (BF16, layer 78) | ~405 GB | 4×H200 (≤128K) · 8×H200 (1M) | matches FP8 quality; fastest 4-bit GLM-5.2 quant at interactive concurrency |

**Validated** against the official FP8 release (same harness, 8×H200): matches on GSM8K (0.960), IFEval (0.909/0.911), MATH-500 (0.954), RULER@32K/64K, and SWE-bench Verified (82.0% vs 82.2%) — serves at 1M context on 8×H200, and on 4×H200 up to ~128K. **Throughput** vs the most-downloaded community 4-bit quants: leads the interactive regime — **+69–79% at concurrency 1** vs AWQ-INT4 / NVFP4 — from the MTP draft head (neither competitor ships one); the no-MTP quants edge ahead only at full saturation.

Writeup: [cql.ca/news/glm-5-2-w4a16-mtp.html](https://cql.ca/news/glm-5-2-w4a16-mtp.html).

---

## DeepSeek-V4 quantization family · May 2026

Four artifacts in the same lineage. One base model in two sizes (V4-Flash, V4-Pro); two routed-expert formats (W4A16, NVFP4); MTP draft head retained on three of four. Attention is FP8 block 128×128 across all four. Upstream reference recipes: [`RedHatAI/DeepSeek-V4-Flash-NVFP4-FP8`](https://huggingface.co/RedHatAI/DeepSeek-V4-Flash-NVFP4-FP8) (Flash NVFP4) and [`nvidia/DeepSeek-V3.2-NVFP4`](https://huggingface.co/nvidia/DeepSeek-V3.2-NVFP4) (Pro NVFP4, MTP-exclusion topology).

| Repo | Base | Routed experts | MTP | On-disk | Min hardware (TP=2) | When to pick |
|---|---|---|---|---|---|---|
| [W4A16-FP8](https://huggingface.co/canada-quant/DeepSeek-V4-Flash-W4A16-FP8) · [src](https://github.com/canada-quant/dsv4-flash-w4a16-fp8) | V4-Flash | W4A16 INT4 g=128 | no | ~143 GB | H200 / DGX Spark / RTX PRO 6000 | maximum compatibility, no MTP needed |
| [W4A16-FP8-MTP](https://huggingface.co/canada-quant/DeepSeek-V4-Flash-W4A16-FP8-MTP) · [src](https://github.com/canada-quant/dsv4-flash-w4a16-fp8-mtp) | V4-Flash | W4A16 INT4 g=128 | yes (BF16) | 159 GB | H200 / RTX PRO 6000 | best $/token interactive on V4-Flash |
| [NVFP4-FP8-MTP](https://huggingface.co/canada-quant/DeepSeek-V4-Flash-NVFP4-FP8-MTP) · [src](https://github.com/canada-quant/dsv4-flash-nvfp4-fp8-mtp) | V4-Flash | NVFP4 g=16 | yes (BF16) | 172 GB | RTX PRO 6000 / B300 | best Blackwell-native interactive on V4-Flash |
| [Pro NVFP4-FP8-MTP](https://huggingface.co/canada-quant/DeepSeek-V4-Pro-NVFP4-FP8-MTP) | V4-Pro | NVFP4 g=16 | yes (byte-identical) | 913 GiB | 8× B300 (TP=8 + EP) | only choice for V4-Pro deployment; +25-37% throughput vs upstream MXFP4 |

Hardware shorthand: **H200** = 8× NVIDIA H200 SXM5 (Hopper SM 9.0a, 141 GB HBM3e/GPU). **DGX Spark** = 2× NVIDIA DGX Spark (GB10, Blackwell SM 12.1a). **RTX PRO 6000** = NVIDIA RTX PRO 6000 Blackwell Server Edition (SM 12.0, sm_120, 96 GB HBM). **B300** = NVIDIA B300 SXM6 AC (Blackwell SM 10.3, sm_103a, 288 GB HBM3e/GPU).

### Upstream contributions filed during this work

- vLLM: PRs [#42209](https://github.com/vllm-project/vllm/pull/42209) (merged — NVFP4 MoE for DSV4), [#43248](https://github.com/vllm-project/vllm/pull/43248), [#43288](https://github.com/vllm-project/vllm/pull/43288), [#43290](https://github.com/vllm-project/vllm/pull/43290), [#43319](https://github.com/vllm-project/vllm/pull/43319), [#43467](https://github.com/vllm-project/vllm/pull/43467), [#41511](https://github.com/vllm-project/vllm/issues/41511), [#41700](https://github.com/vllm-project/vllm/issues/41700) (landed via `jasl/vllm@1d6f5c4`)
- vLLM issues filed from the GLM-5.3-Flash work: [#55800](https://github.com/vllm-project/vllm/issues/55800) (DFlash2 sliding-window drafter KV admission wedge, fix validated to 256K prompts), [#56064](https://github.com/vllm-project/vllm/issues/56064) (Marlin no-split-K illegal memory access on SM121)
- llm-compressor: [#2745](https://github.com/vllm-project/llm-compressor/issues/2745)
- compressed-tensors: [#711](https://github.com/vllm-project/compressed-tensors/issues/711)
