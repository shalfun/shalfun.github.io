{
  "slug": "speculative-decoding",
  "lang": "en",
  "number": 2,
  "date": "2024-09-05",
  "title": "Speculative Decoding: Sampling Correctness and Inference Cost",
  "description": "Rejection sampling explains distribution preservation; acceptance rate, drafting cost, and verification cost determine the end-to-end speedup.",
  "category": "Inference",
  "kicker": "Inference economics",
  "tags": [
    "Speculative decoding",
    "EAGLE",
    "MTP",
    "DeepSeek",
    "ERNIE",
    "Meta Muse",
    "Serving"
  ],
  "thesis": "Speculative decoding spends cheap, parallelizable work to avoid expensive sequential work. Its value is governed jointly by distribution overlap, verification cost, and the serving regime—not draft-model intelligence alone.",
  "visual_alt": "A cheap draft proposes a token block; one target pass verifies it, commits the accepted prefix, and corrects the first rejection.",
  "updated": "2026-12-04",
  "date_event": "MagicDec long-context serving analysis",
  "date_source": "magicdec-blog"
}

---

Speculative decoding accelerates autoregressive inference by drafting several tokens with a cheaper model and verifying them with the target in parallel. It is particularly useful when target decoding is limited by memory traffic or kernel-launch overhead.

The verification rule accepts a prefix and corrects the first rejection. Two questions need separate treatment: why does this preserve the target distribution, and when does it save time? The original papers settle the first under their assumptions. The second depends on the draft, verifier, and workload. [@speculative] [@speculative-deepmind]

## How rejection sampling preserves the target distribution {#distribution-preservation}

Let `P` be the target’s next-token distribution and `Q` the draft’s distribution at the same prefix. Sample a proposal `x` from `Q`, then accept it with probability:

$$
a(x)=\min\left(1,\frac{P(x)}{Q(x)}\right).
$$

A sampled proposal has `Q(x) > 0`, so the ratio is well-defined on that event. If it is rejected, sample a correction from the normalized positive residual:

$$
P_{\mathrm{res}}(x)=\frac{[P(x)-Q(x)]_+}{\sum_y[P(y)-Q(y)]_+}.
$$

When `P = Q`, rejection has probability zero, so no residual draw is needed. Otherwise, the accepted and residual paths together produce exactly `P`, in the idealized arithmetic of the algorithm. For a block, the target obtains the required conditional distributions by scoring the draft under a causal mask; after the first rejection, the remaining speculative suffix is discarded. If all proposals are accepted, an additional target token can be sampled.

Consider a three-token vocabulary:

| Token | Target P | Draft Q | Accepted probability mass |
| --- | --- | --- | --- |
| A | 0.50 | 0.60 | 0.50 |
| B | 0.30 | 0.30 | 0.30 |
| C | 0.20 | 0.10 | 0.10 |

The total accepted mass is 0.90. Rejection contributes the missing 0.10 entirely to C, recovering `(0.50, 0.30, 0.20)`. Simply resampling from `P` after rejection would not perform this correction correctly.

“Exact” here means the output **distribution** matches the specified target sampler. It does not promise the same string under the same random seed as a different sampling implementation. Nor does the proof cover every approximate tree-acceptance rule, numerical implementation, or inconsistent application of temperature, top-p, and penalties. The target distribution after those transformations is the one the verifier must preserve.

## Acceptance depends on draft–target distribution overlap {#distribution-overlap}

The expected acceptance rate at a prefix is:

$$
\alpha=\sum_x Q(x)a(x)
=\sum_x\min(P(x),Q(x))
=1-\operatorname{TV}(P,Q).
$$

The relevant property is distribution overlap. A draft that solves more benchmarks can still have worse overlap with a particular target on a particular traffic mix. Different formatting, tool-call conventions, or reasoning style can make a semantically good continuation unlikely under the target. [@speculative]

Draft selection therefore depends on **accepted target tokens per unit of total serving cost**, evaluated on the prefixes encountered by the service. Standalone benchmark accuracy does not measure this quantity. A more capable draft is worth its extra cost only if the target agrees with it often enough.

A shift from chat to code, or from short answers to long reasoning, can change both the draft distribution and the prefixes it sees. Measure acceptance by domain and by position inside a draft block. A single mean acceptance rate can hide an excellent first token and a poor fifth token.

For position-dependent conditional acceptance rates, expected progress is:

$$
\mathbb E[L]=1+\sum_{i=1}^{\gamma}\prod_{j=1}^{i}\alpha_j.
$$

Here each `αj` is conditioned on the earlier proposals having been accepted. Replacing all of them by one `α` is a useful cost model, not a faithful description of every request.

## More accepted tokens can still be slower {#cost-model}

Normalize a standard target decoding step to one time unit. Let `c` be the cost of a draft step, `γ` the number of proposed tokens, and `v` the cost of verifying the block. With constant conditional acceptance:

$$
\mathbb E[L]=\sum_{i=0}^{\gamma}\alpha^i,\qquad
S=\frac{\mathbb E[L]}{v+\gamma c}.
$$

For `α = 0.8`, `γ = 5`, `c = 0.08`, and `v = 1.2`, expected progress is `3.68928` tokens and the modeled speedup is `2.3058×`. This is an arithmetic example, not a measurement of a named model or GPU.

{{widget:speculation}}

If acceptance falls to 0.3 with the other values unchanged, expected progress is only about 1.43 tokens and speedup falls below 1. A draft can be cheap and still be a net loss. If acceptance approaches 1, the upper progress limit is `γ + 1`, but the denominator continues growing.

This equation gives an initial cost estimate; measured stage times are needed for deployment. Verification gets more expensive with block length; trees add nodes and masks; a parallel draft does not cost `γ` identical steps. Higher acceptance improves throughput only when it compensates for the additional draft and verification cost.

A particularly useful extension is an adaptive stopping rule: keep drafting only while the expected saved target work exceeds the extra drafting **and verification** cost. The acceptance profile, traffic load, and available headroom all influence that boundary.

## From independent drafters to MTP {#draft-evolution}

The evolution from standalone small models to integrated drafts reflects a recurring question: what useful information from the expensive target can the cheap path reuse?

| Approach | What gets reused or predicted | Main design pressure |
| --- | --- | --- |
| Separate draft model | Tokens from its own autoregressive model | Small cost versus target-distribution mismatch |
| Medusa | Several future-token heads on target representations | Candidate structure, tree verification, acceptance policy |
| EAGLE | Target features with token-conditioned feature prediction | Uncertainty and error accumulation during draft rollout |
| EAGLE-3 | Fused target-layer features and direct token prediction | Training under the recursive conditions encountered at inference |
| Joint MTP / shared-layer recursion | Future-token supervision integrated into training | Representation benefit, parameter sharing, and deployment reuse |

Medusa’s paper includes acceptance schemes with different guarantees; its typical acceptance mode should not inherit the exact-sampling proof by association. EAGLE conditions feature prediction on token information. EAGLE-3 removes the feature-regression constraint, mixes features from multiple target layers, and uses training-time test to reduce the mismatch between training and recursive drafting. [@medusa] [@eagle] [@eagle3]

EAGLE-3 also changes the draft’s training distribution. At inference, a draft has to live with its own imperfect intermediate states. Training exclusively on clean target states misses that condition, and scaling the same data recipe does not automatically repair the mismatch.

DeepSeek-V3’s multi-token prediction serves two roles: denser future supervision during pretraining and a possible draft during inference. These are separate benefits. A model may benefit from MTP even if its serving configuration does not use the MTP module. [@deepseek-v3]

ERNIE 5.5 Flash Base describes ECHO as an alternative to auxiliary MTP modules. ECHO reuses the backbone’s final layer recursively, sending future-token supervision into shared parameters that can also draft at inference. The important design axis is therefore not simply “how many heads?” but **which parameters receive future supervision, and whether they are reused on the serving path**. [@ernie55] [@ernie-echo]

## Batch size, context length, and hardware utilization {#hardware-regime}

At small batch sizes, spare arithmetic can make verification of several positions comparatively cheap. At higher concurrency, the same GPU may already use its compute efficiently through ordinary batching. Extra speculative work can compete with real requests, reduce the effective batch, or worsen queueing. A low-latency win for one user is not automatically a throughput win for a service.

Large-batch workloads can still be compute-bound or memory-bound. Together AI's 2024 MagicDec analysis shows why long-context KV traffic can remain the bottleneck even at higher throughput, and explores a bounded-context draft to keep proposal cost under control. Batch size, context length, attention design and draft cost must be considered together. Whether speculation helps at high concurrency therefore still needs measurement. [@magicdec-blog]

Meta’s Muse Spark Open deployment makes the distinction concrete. Its official guide describes a sparse MoE with large total weights and far fewer active parameters. Activation count affects arithmetic; total weights still affect memory residency. A draft competes with those weights, KV caches, and runtime buffers. [@muse-open]

The official `facebookresearch/sgl-muse-mega` repository offers a second instructive example: with the same draft and acceptance length, fused decoder kernels and a combined draft/verify/accept graph still change measured performance substantially. Its quoted results apply to GB300, batch 1, and specified greedy DFlash2 settings. They establish a systems effect under that setup, not a general speedup for all Muse requests. [@muse-mega]

Accepted length needs to be evaluated alongside the serving trace. The sampler proof establishes a distributional guarantee. It says nothing about a draft fighting with KV cache for memory, a verification kernel wasting a tile, or another request waiting in the queue.

## Selection bias in adaptive verification {#selection-bias}

Adaptive draft length adds a correctness condition. A confidence feature can improve the scheduler’s predictions while changing the distribution that the sampler is supposed to preserve. An adaptive implementation must account for this dependence in its stopping rule.

vLLM's October 2026 adaptive-verification report fits a small acceptance estimator online and uses calibrated probabilities together with measured cost tables to choose how much draft work to verify. It distinguishes **ranking**—which positions look promising—from **calibration**—whether “80%” actually means about eight in ten. A good ranking alone cannot price the expected progress of a verification batch. [@vllm-adaptive-2026]

The estimator’s inputs also need checking. The probability of the **sampled** draft token may look like a useful confidence feature. But selecting proposals based on their sampled identity changes the distribution of the proposals that reach rejection sampling. If the accept/reject step still assumes the original `Q`, the usual proof no longer applies.

Here is a separate two-token example. Let `P = (0.6, 0.4)` and `Q = (0.9, 0.1)`. Suppose the scheduler verifies a sampled A but trims a sampled B, falling back to one ordinary target draw:

| Route | Probability of route | Contribution to output A |
| --- | --- | --- |
| Draft A, then normal rejection correction | 0.9 | `0.9 × (0.6 / 0.9) = 0.60` |
| Draft B, trimmed, then sample from P | 0.1 | `0.1 × 0.6 = 0.06` |

The output probability of A is **0.66**, not 0.60. Every local step looked plausible; their composition introduced selection bias. This is an arithmetic counterexample, not a measured failure of the shipped implementation. The report rejects such sample-dependent features and instead uses a distribution-level feature, the top-token probability transformed and calibrated by position. [@vllm-adaptive-2026]

That does not mean adaptive speculation is inherently inexact. It means any adaptation needs a proof compatible with its actual proposal-selection rule. A distribution-level decision made before drawing the current proposal is different from looking at that proposal and deciding whether it deserves verification. More elaborate selection schemes might be valid with a different correction; they cannot simply reuse the old argument.

## Adapting speculation to request type and load {#traffic-policy}

A serving policy can choose different draft lengths for code completion, open-ended conversation, and tool arguments. It can also choose no speculation when the device is saturated. The optimization target becomes a **policy over traffic and load**, rather than one globally optimal draft model.

The recent Muse Spark Open integration is a useful concrete case: the serving report separately describes its total weights, active parameters, hybrid KV pattern, and DSpark support. These interact in deployment, but none of those model specifications proves a speedup at a particular concurrency. A million-token context limit and a cheap active path do not eliminate memory pressure. [@vllm-muse-2026]

A fixed policy remains a necessary baseline for evaluating adaptation. Online calibration needs data; a traffic shift can make the estimator stale, and a short job may finish before adaptation pays for itself. For a stable workload, a fixed policy for each request type may be sufficient.

A controlled comparison could alternate two request distributions while holding the target sampler and service objective fixed. Ordinary decoding, fixed speculation, and adaptive speculation would process the same traffic. Relevant measurements include recovery after a shift, successful requests per GPU-hour, p95 latency, and output-distribution checks. The experiment can test whether adaptive early stopping pays for the controller’s overhead. If a fixed policy matches its performance across both distributions, the simpler implementation is sufficient.

## Deployment comparison {#deployment-checklist}

The comparison requires a fixed checkpoint, precision, sampler, prompt set, output-length policy, and hardware. Context lengths and concurrency should resemble the intended traffic. Changing quantization at the same time may produce a useful deployment, but it leaves the contribution of speculation unresolved.

Report the stage breakdown alongside end-to-end latency:

- Draft time, verification time, accepted tokens per round, and rejected work.
- Time to first token, token latency, total request latency, and service throughput.
- KV-cache and weight memory, queueing, preemption, and tail latency.
- Acceptance by task, sequence position, and sampling setting.

A long-context workload can be dominated by prefill, so a faster decode loop may have a modest effect on total request time. Stop tokens, structured decoding, and tool boundaries also need explicit handling. Correct sampling on normal text does not automatically verify every serving feature.

For correctness, a small vocabulary and a known target distribution permit a meaningful distributional test. For greedy mode, check target-token equivalence under the implementation’s numerical assumptions. For performance, warm up the exact configuration and separate kernel time from end-to-end request time. Report both, and do not summarize every load condition with the best observed multiplier.

The deployment decision depends on distribution overlap, block-verification cost, and device load. Speculation is useful where the saved target passes exceed its overhead under the required sampler and latency constraints. Ordinary decoding remains appropriate for workloads outside that regime.
