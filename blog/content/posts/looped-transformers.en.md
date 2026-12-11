{
  "slug": "looped-transformers",
  "lang": "en",
  "number": 11,
  "date": "2026-09-01",
  "title": "Looped Transformers: Accuracy and Inference Cost",
  "description": "Shared weights reduce model storage. Whether they also reduce the cost of a correct answer depends on loop count, KV state, and output length.",
  "category": "Architecture",
  "kicker": "Depth, state, and cost",
  "tags": [
    "Looped Transformer",
    "Recurrent depth",
    "Latent reasoning",
    "SMELT",
    "Inkling",
    "GLM",
    "Ouro",
    "MoR",
    "KV cache",
    "Inference cost"
  ],
  "thesis": "Weight sharing buys more executed depth per stored parameter. Whether that becomes a cheaper correct answer depends on quality, output length, loop-specific state, and the serving regime. The weight saving is real; the inference saving has to be measured against an explicit baseline.",
  "visual_alt": "A shared core executes several times while separate ledgers count unique weights, layer visits, and inference state.",
  "updated": "2026-12-04",
  "date_event": "SMELT paper",
  "date_source": "smelt-2026"
}

---

A Looped Transformer reuses a core across several depth steps. Relative to an untied stack with the same executed depth, this reduces weight storage. The inference cost still depends on how many times the core runs and how much state each pass maintains.

A cost comparison must account for repeated layer visits, loop-specific state, emitted tokens, and the devices needed to hold the model. Shorter outputs may offset the extra loop computation; smaller checkpoints may reduce offload or cross-device communication. Each comparison needs its own baseline.

## What repeats, and what does not {#mechanism}

A useful abstraction has a prelude that embeds the current input, a recurrent core that updates a hidden state, and a coda that produces logits. Universal Transformers already explored repeated sequence-wide refinement and adaptive computation. Modern depth-recurrent language models bring that idea into larger language-model training and inference systems. [@universal-transformer]

One schematic update is:

$$
h^{(r+1)}=g_{\theta}\!\left(h^{(r)},x,\mathcal{K}^{(r)}\right),\qquad y=f_{\mathrm{out}}\!\left(h^{(R)}\right).
$$

The same parameters `θ` can be reused at each pass. The hidden state changes, and the appropriate historical state may change too. Input injection, gates, residual paths, normalization and the stopping policy determine whether repeated computation keeps useful information or washes it out. This equation is a family resemblance, not the exact architecture of every model discussed below.

Huginn's recurrent-depth work uses a 3.5B-parameter model trained on 800B tokens to explore latent test-time computation. Its comparison to much larger executed computation is not a claim that the checkpoint stores the knowledge of a correspondingly larger untied model. Ouro makes a related distinction between manipulating knowledge and increasing knowledge capacity, with 1.4B/2.6B looped models trained on 7.7T tokens. Cross-model comparisons also differ in data and training recipes. [@recurrent-depth-2025] [@ouro-2025]

These results motivate testing recurrence on tasks that reuse a transformation: refining an estimate, propagating a constraint, or composing another step of an algorithm. Extending the number of passes alone does not establish greater knowledge capacity. A missing observation may still require retrieval or a tool call.

## Two baselines produce two different savings claims {#ledger}

Consider a deliberately simple model with 16 layers executed once and a 16-layer core executed four times. It stores 32 distinct layers but performs 80 layer visits per generated token. Assume equal layer dimensions, precision and per-visit cost, and ignore embeddings, prefill and system overhead.

| Comparison | Unique layer weights | Layer work per output token | What follows |
| --- | --- | --- | --- |
| Versus an untied 80-layer model | 32 / 80 = 40% | 80 / 80 = 1× | 60% less layer-weight storage, roughly unchanged layer work |
| Versus a one-pass 32-layer model | 32 / 32 = 100% | 80 / 32 = 2.5× | Same layer-weight storage, more work per token |

The first comparison isolates the storage saving; the second exposes the additional computation. Neither yet matches answer quality, so neither establishes the cost of a correct answer.

If the looped model emits half as many tokens as the one-pass 32-layer model, the toy decode-work ratio is `2.5 × 0.5 = 1.25`: a shorter answer, but 25% more layer work. At 30% of the output length, the ratio becomes 0.75. The break-even token ratio is 0.4 under these assumptions.

{{widget:loops}}

More generally, with `L_s` one-pass layers, `L_c` shared-core layers and `R` passes:

$$
W_{\mathrm{relative}}\approx\frac{N_{\mathrm{loop}}}{N_{\mathrm{base}}}\frac{L_s+RL_c}{L_s+L_c}.
$$

This is a layer-work proxy against the one-pass version, not a latency formula. Attention cost depends on context length; MoE routing changes active work; repeated weights may be reread from HBM; activation residency and fused kernels matter. If loops alter the reasoning strategy, identical answer quality must be checked rather than assumed.

Fitting the model on fewer devices can produce a separate deployment saving. Removing offload or a tensor-parallel boundary changes transfer costs that a layer-work estimate omits. This comparison needs actual device counts and occupied time because placement contributes to the result.

## Quality gains need a budget-matched comparison {#quality}

Interpreting a looped model’s benchmark gain requires specifying what was held fixed. Equal parameters usually let the looped model execute more work. Equal FLOPs may require a narrower core or a different expert allocation. Equal wall-clock training brings kernels and communication into the result. Each comparison is useful, but for a different question.

SMELT explicitly studies this problem for MoE models. Its v3 recipe loops the middle half twice, narrows the model, adds experts, and adjusts KV geometry to approximately match per-token FLOPs, total non-embedding parameters and KV size. Typical mismatches remain below 4%, 1% and 4%, respectively. Under its matched-budget recipe, two passes outperform three or four: allocating more passes forces other parts of the model to become thinner. [@smelt-2026]

The paper's 6.8–18.0% savings refer to **fitted training FLOPs at matched loss within the supported compute range**. They are not measured inference speedups. The fit uses a finite compute grid; values beyond that grid are extrapolations, and many ablations have one training run per configuration. The fitting range and number of runs need to accompany the reported savings.

A November matched-budget study similarly combines gated state updates, cross-stage residuals and parameter reallocation into routed experts. It reports average gains of 1.16 and 2.29 points across four benchmarks for its 69B MLA and 51B KDA variants after 1T training tokens. These are specific quality results, not a general serving-cost estimate. [@loop-budget-2026]

This is also a form of parameter-budget reallocation. **A successful looped model can keep the same total parameter count** by moving saved core parameters into more experts. The parameters saved by reusing the core can therefore fund more experts instead of a smaller checkpoint.

## Inkling: execution count, KV capacity, and measured latency {#inkling}

Thinking Machines reports Inkling 2 Mini with 26.4B total parameters, 3.4B active parameters and 5.4B weight activations per token including repeated use. These are three different numbers. Its release also shows a theoretical batch-one bandwidth ceiling at 614 GB/s in BF16, with repeated reads included. That plot is not a hardware timing. Its roughly 20 GB deployment footprint also reflects mixed precision; the whole reduction cannot be credited to recurrence. [@inkling-mini-2026]

The vLLM report is especially useful because it exposes both execution and state. The production architecture has 24 physical layers: six prelude layers, twelve core layers repeated three times, and six coda layers. That creates 48 logical layer visits and, in the described implementation, 48 KV caches and 48 convolution-state caches. The recurrent passes restart from the prelude output and exchange gated messages; “feed the previous pass through the same stack” would be an inaccurate description. [@vllm-inkling-loop-2026]

The same report measures a **variable-loop research checkpoint** on one GB200, TP=1, at 4K context. These are forward-pass-only step timings:

| Passes | Batch 1 | Batch 32 | Reported KV token capacity |
| --- | --- | --- | --- |
| 1 | 1.51 ms | 3.81 ms | 352K |
| 2 | 2.67 ms | 5.92 ms | 233K |
| 3 | 3.85 ms | 8.11 ms | 175K |
| 3, with shared KV | 3.86 ms | 8.10 ms | 194K |

Three passes cost about 2.55× the batch-one step time of one pass in this test. KV sharing recovers some capacity but barely changes this timing, and it does not remove per-pass convolution state. The fixed production Mini rejects the variable-loop options. These measurements therefore cannot be presented as a user-selectable production speed/quality curve.

The release's research checkpoint also reports a no-CoT task horizon rising from 16 to 37 seconds when moving from one to three passes, with some serial-reasoning improvements at larger loop counts. Knowledge-heavy evaluations need not improve similarly. This is evidence that extra latent computation can be useful; it does not cancel the measured step cost or establish a universal scaling law. [@inkling-mini-2026]

## Sharing weights does not make KV interchangeable {#cache}

At recurrence step `r`, a key can be written as:

$$
K^{(r)}=W_Kh^{(r)}.
$$

Reusing `W_K` does not make the keys equal when the hidden states differ. Simply pointing every recurrence at the first pass's cache changes the computation. Cache sharing can be a trained architectural choice or an approximation with measured quality loss; parameter sharing alone does not implement KV sharing. Recent KV Replay work frames precisely this coupling between recurrent architecture, state growth and cache-compression training. [@loop-kv-replay-2026]

GLM-5.4 provides a different design point. Its announcement describes looping 28 GLM-5 layers twice at roughly the 750B scale, with token- and iteration-dependent gates. The second pass reuses the first pass's sparse global KV and selection indices while keeping its own local-window KV. The extra pass therefore adds local-window state rather than another full-context cache. This is an explicit design, not an inference from the word “loop.” [@glm54-loop-2026]

In the 30B ablation, parameters are matched but total training compute is about 10% higher. The reported 10–14% output-length reductions on most cited tasks must be combined with per-token cost and task quality before drawing a conclusion about request cost. The article’s discussion of “marathon thinking” also suggests that adding latent depth and learning when to stop are separate problems.

GLM starts from a pretrained base, while SMELT studies a different matched-budget recipe. These experiments do not support a single conclusion about training loops from scratch. The GLM announcement also describes a future weight release; that statement alone is not evidence of an available checkpoint.

## Scheduling overhead with adaptive depth {#adaptive}

Adaptive depth gives tokens different numbers of passes. The runtime then needs to route and repack tokens and manage their state at different depths. A few slow tokens can determine request latency, while routing and packing consume part of the saved compute budget.

Mixture-of-Recursions learns token-level depth allocation and explores recursion-specific selective KV and first-recursion shared KV. Its v3 reports throughput improvements up to 2.06×. The timing protocol matters: the throughput study uses 360M-scale models, empty prefixes and roughly 256 generated tokens; it includes fixed-batch and relative-maximum-batch comparisons. Appendix E measures forward computation and **excludes KV caching and update time**. [@mor-2025]

That is evidence about depth batching under that protocol, not a 2.06× end-to-end service guarantee. In a real deployment, skipped computation has to exceed routing and packing overhead while preserving answer quality. Larger admissible batches can be part of the gain, so comparisons should also report the latency constraint that permits them.

A related possibility is to use fewer loops for cheap drafts and more loops for verification. Floodgates investigates shallow-loop parallel prediction conditioned on a deep prefix cache, with low-rank adaptation and full-depth verification. It connects recurrence to speculative decoding, but its reported gain is already the result of a combined system. Multiplying it by an unrelated DFlash speedup would double-count work and ignore changed bottlenecks. [@floodgates-2026]

## Measuring the quality–cost curve {#experiment}

A useful experiment would compare untied, fixed-loop, and adaptive-loop models with explicit training budgets, then sweep context length, concurrency, output budget, and allowed recursion. The verifier should judge the same task without rewarding a short or long answer merely for its length.

Report quality together with TTFT, median and tail TPOT, total latency, completed requests per second, peak memory and device-seconds per successful task. Separate prefill from decode. Include model loading and offload when they affect the intended deployment. Show the quality loss, if any, from shared KV or early stopping. A training FLOP result, a GPU-time result and an API bill should occupy separate columns.

Recurrence is a plausible choice when weight residency is the binding constraint and useful computation can repeat without proportional growth in long-context state. Compute-bound decode leaves less room for extra passes. The benefit also depends on whether the task needs further processing of available information or knowledge absent from the model.

A better recurrent kernel or a trained state-sharing scheme could change that calculation. So could enough quality gain for a small model to replace a much larger one. The same accounting applies: compute removed, state retained, and device time per correct task on the intended hardware.

For continuous sequence feedback, gradient paths and learned stopping, continue with [Latent Reasoning](latent-reasoning.html). Its cost model separates latent steps from emitted tokens and connects recurrent depth to deployable inference.
