{
  "slug": "sparse-attention-cost",
  "lang": "en",
  "number": 17,
  "date": "2025-02-16",
  "title": "Sparse Attention: Training and Inference Cost",
  "description": "An 8× attention-kernel speedup can become 1.37× for the whole model. Selection, backward, KV residency, and communication decide how much survives.",
  "category": "Architecture",
  "kicker": "Attention, memory, and throughput",
  "tags": [
    "Sparse attention",
    "FlashAttention",
    "NSA",
    "DSA",
    "MLA",
    "GQA",
    "Kimi Linear",
    "KV cache",
    "Training cost",
    "推理成本",
    "稀疏注意力"
  ],
  "thesis": "Attention becomes cheaper only when fewer useful interactions translate into less work on the critical path. Selection, resident history, backward computation, communication, and task quality determine whether theoretical sparsity survives into a training or serving bill.",
  "visual_alt": "A dense attention grid becomes block sparse, while separate boxes retain selection, stored state, and communication costs.",
  "updated": "2026-12-04",
  "date_event": "Native Sparse Attention paper",
  "date_source": "nsa"
}

---

An eightfold attention-kernel speedup can become just **1.37×** for the model. The arithmetic is simple: give attention 40% of baseline time and add selector and movement overhead equal to 8% of that baseline. Even with no new overhead, the gain would be only 1.51×.

A sparse-attention result needs this end-to-end accounting together with a quality evaluation. The access pattern may omit evidence needed by the task even when the kernel correctly implements the specified algorithm.

The cost model below covers attention arithmetic, stored state, selection, backward, and communication. The [architecture survey](model-architecture.html) sets out the broader resource accounts; the focus here is the conversion from sparsity to measured cost.

## Which costs each design reduces {#taxonomy}

| Design | Primary saving | What does not automatically shrink |
| --- | --- | --- |
| FlashAttention | HBM traffic and temporary attention-matrix storage through tiled exact computation | Number of allowed query–key interactions |
| GQA / MQA | KV heads and associated state/traffic | Number of query heads or attention over sequence positions |
| MLA | Per-token cached representation, with architecture-specific positional components | Number of history positions searched |
| Sparse token/block attention | Expensive interactions with selected positions | All stored KV, selector cost, or communications |
| Sliding-window / hybrid attention | History accessed or retained in windowed layers | Global layers and long-range information requirements |
| Linear / recurrent attention | Sequence history represented by a finite state | State-matrix dimensions, hybrid global caches, or information loss |
| Quantization | Bytes per weight/state and supported arithmetic cost | The attention connectivity pattern |
| MoE | Expert computation activated per token | Total resident expert weights and all-to-all traffic |

FlashAttention computes dense attention exactly in the algorithmic sense, with normal floating-point differences. It avoids materializing the full score matrix in HBM by tiling and online softmax. Dense FlashAttention still has quadratic attention arithmetic in sequence length. Its block-sparse extension is a separate approximation. FlashAttention-3 further improves Hopper execution through asynchronous scheduling and low-precision techniques; its precision settings are part of the comparison. [@flashattention] [@flashattention3]

GQA shares KV heads among query heads. It does not select fewer history tokens. MLA compresses a different dimension of state. A model can combine these ideas with sparse access, but the mechanisms and savings must be accounted for separately. [@gqa] [@deepseek-v2]

This distinction also prevents a hardware mistake: NVIDIA's **2:4 structured-sparsity** Tensor Core peak is not a performance entitlement for sparse attention. Skipping attention blocks does not mean all of the model's matrix multiplications satisfy that hardware format.

## A FLOP model that includes context {#flops}

Let `N` be dense parameters contributing to the usual parameter-multiply estimate, `L` layers, `d` total query-head width, and `S` sequence length. Count a multiply-add as two FLOPs. If `E` is the set of allowed query–key position pairs, a useful forward approximation is:

$$
F_{\mathrm{prefill}}\approx 2NS+4Ld|E|.
$$

The second term covers QK and attention–V matrix products, assuming equal key/value head widths. For full causal attention, `|E| = S(S+1)/2`; a full noncausal square has `S²` pairs. Projection and MLP work belong in the parameter term. Softmax, normalization, routing, logits, and implementation details require additional accounting.

For dense autoregressive decode at context `S`:

$$
F_{\mathrm{decode/token}}\approx 2N+4LdS.
$$

A sparse design replaces the expensive `S` interactions with a selected budget `k`, but adds a selector and possibly compression/window branches:

$$
F_{\mathrm{sparse/token}}\approx 2N+4Ldk
+F_{\mathrm{select}}+F_{\mathrm{other\ branches}}.
$$

If the selector scores every cached index entry, its own scan still grows with `S`. “Constant top-k” therefore does not imply constant total decode cost.

For training on `D` tokens packed into sequences of length `S`, a rough forward-plus-backward estimate is:

$$
C_{\mathrm{train}}\approx 6ND+
12Ld\,\frac{D}{S}|E|.
$$

The factor of three from forward to training is an approximation for the matrix operations, not a complete profiler. Activation recomputation, optimizer operations, padding, load imbalance, and communication affect real work or time. Long-context attention can make the usual **6ND-only** estimate materially optimistic. For MoE or looped networks, replace the dense parameter proxy with executed work; total checkpoint parameters are the wrong multiplier.

The context term makes the workload profile relevant to sparse-method selection. At short context, MLP and projection work can dominate. At long context, especially after MoE reduces active MLP work, the same attention optimization can be much more consequential.

## Computation, KV reads, and resident memory {#state}

For conventional equal-width K/V heads, raw KV storage across active requests is approximately:

$$
M_{\mathrm{KV}}=2bLh_{\mathrm{KV}}d_h\sum_i S_i.
$$

Here `b` is bytes per cached element. This is aggregate state before sharding, replication, fragmentation, and cache metadata. It is not the MLA formula, and recurrent or hybrid layers need their own state terms.

Consider **80 layers, eight KV heads, head dimension 128, BF16 KV, and 32,768 tokens**. One request needs **10 GiB of raw KV**; 32 such requests need **320 GiB**. If an attention operation selects only 2,048 positions, a future query may still need any of the other positions. Keeping the original cache while reading a subset reduces traffic, not that 320 GiB residency requirement.

Eviction changes the retention policy; compression changes representation; offload changes location. Each can reduce serving-GPU memory, but each introduces a different quality or movement cost. PagedAttention primarily reduces allocation waste and enables sharing; it does not erase the information content of the cache. [@pagedattention]

This is also why weight sharing in a [Looped Transformer](looped-transformers.html#cache) does not establish shared KV. Reusing projection weights on a different state can produce different keys and values.

## Three sparse-attention approaches and their training costs {#methods}

**Post-hoc prefill sparsity.** MInference chooses attention-head pattern families and constructs sparse indices at runtime. FlexPrefill adapts patterns and budgets to the current input and head. They target the long-prompt prefill bottleneck without requiring full model pretraining. Their gains do not automatically apply to decode, backward, or original pretraining cost. [@minference] [@flexprefill]

**Learned selection on an existing model.** SeerAttention learns a block gate using attention-derived targets. This can make sparsity more data-dependent than a fixed mask, but the teacher computation and gate-training phase are part of the investment. The published 90% sparsity and 5.67× figure concern the specified long-context configuration and attention kernel comparison, not a universal whole-model speedup. [@seerattention]

**Native sparse training.** NSA combines compressed global information, selected fine-grained blocks, and a local window. Its algorithm and backward kernels are designed together. A local path protects nearby information; compression supplies broader coverage; selection spends detailed attention on chosen blocks. These additional branches explain why the attended budget is larger than just `top-k blocks × block size`. [@nsa]

Several figures in NSA’s efficiency section use different measurement definitions:

| Reported quantity | Actual scope |
| --- | --- |
| Up to 9.0× forward and 6.0× backward at 64K | Triton attention-kernel comparisons against Triton FlashAttention-2, in the reported A100 setup |
| 11.6× at 64K in the decode memory table | **Expected ratio from equivalent token-access volume**: 65,536 / 5,632 |
| Better mean benchmark score in its model comparison | A particular 27B-total / 3B-active MoE recipe and evaluation suite |

The 11.6× figure estimates token-access reduction, not measured throughput. Quality comparisons also need data and optimization budgets alongside parameter count.

DeepSeek's DSA exposes another design point: a relatively cheap indexer chooses history positions for more expensive attention. MLA's compressed representation and DSA's sparse access solve different costs. MiniMax Sparse Attention also makes selection granularity and hardware execution central to the design. These reports disclose concrete mechanisms; closed-model architecture should not be inferred from a similar capability curve. [@deepseek32] [@minimax-sparse]

## When the selector becomes the expensive component {#selector}

Once the main attention reads only a few blocks, the supposedly cheap path can dominate: scanning index keys, computing top-k, translating indices into pages, gathering scattered data, and synchronizing execution.

*Position-Skipped Distillation of Sparse-Attention Indexers* studies two of those costs. For training, it inserts gaps in position IDs on short sequences, using the same IDs for the frozen teacher and indexer. This exposes longer positional distances without actually processing a long document. For serving, it compresses index keys and uses an integer scan. [@position-indexer-2026]

The serving integration **slows single-stream decoding** and provides gains at sufficiently long contexts with multiple streams. Short-sequence positional training also leaves model-dependent gaps on long-context multi-value retrieval. Both the serving curve and the retrieval results constrain the useful operating range.

IndexerStage then makes the storage-versus-bandwidth trade explicit. Its DeepSeek-V3.2 prototype externalizes indexer state and stages layers through shared buffers. The evaluated system uses **16 model-serving H800s plus 16 backing H800s**. Its static decode-TPS comparisons exclude prefill; its matched backing-path experiment separates indexer streaming from changing latent-KV placement. [@indexerstage-2026]

Backing GPUs belong in the same fleet-cost calculation. Freeing memory on a model-serving GPU helps only if the pages arrive in time, so admission control needs a bandwidth check as well as a storage check. Otherwise the design can fit more requests than it can advance.

## State size and information retention in linear attention {#linear}

Kimi Linear combines Kimi Delta Attention with MLA. Its published architecture interleaves three KDA layers with one MLA layer. The recurrent layers maintain finite matrix state; the global layers retain an explicit access path to history. This hybrid changes both the information bottleneck and the memory curve. [@kimi-linear]

The report describes up to 75% KV reduction and large decode gains at very long context. Its batch-one comparison in Section 5.6 uses the 48B architecture setting with matching layer/head counts; shorter contexts show much smaller differences. These curves should not be merged with larger-batch capacity claims or read as a production p99 SLO guarantee.

A finite state can be excellent at carrying forward useful summaries and still fail when a later query requests an overwritten exception. Hybrid full-attention layers offer a recovery path but preserve some context-dependent cost. “Linear attention” also hides substantial constants: state dimensions, chunk size, precision, backward formulation, and kernel implementation.

The task determines whether bounded state is suitable. A stream with compressible sufficient statistics is a plausible candidate. An agent that must revisit an arbitrary old tool result and apply a later correction asks much more of the retention policy.

## Sparse communication under context parallelism {#distributed}

Suppose each GPU computes only a sparse set of pairs but the context-parallel implementation still circulates the full KV sequence. Local FLOPs fall while network traffic barely moves. Conversely, aggressively routing only needed blocks can create many tiny transfers, planning overhead, and load imbalance.

DexAttention co-designs mask-aware assignment, coarse scheduling, and a persistent executor. Its reported **1.39× geometric-mean end-to-end training speedup** covers 11 configurations on a **four-node, 16-RTX-A5000** testbed against the fastest applicable baselines. Its larger dynamic-video results are a different workload. The paper includes planning overhead and observes that query redistribution can outweigh saved KV traffic for scattered selections. [@dexattention-2026]

This comparison includes planning and redistribution costs. The reported multiplier belongs to the tested workloads; deployment on another topology requires repeating that accounting.

An optimistic roofline-style bound is:

$$
T\gtrsim\max\!\left(
\frac{F}{P_{\mathrm{achieved}}},
\frac{B_{\mathrm{HBM}}}{\mathrm{BW}_{\mathrm{HBM}}},
\frac{B_{\mathrm{network}}}{\mathrm{BW}_{\mathrm{network}}}
\right).
$$

Dependencies, launches, synchronization, and imperfect overlap can make the actual time larger. Reducing a term that was not on the critical path may produce almost no latency benefit.

## Estimating end-to-end speedup with Amdahl’s law {#amdahl}

Let `a` be attention's share of baseline latency, `s` its measured acceleration, and `h` newly introduced overhead expressed as a fraction of baseline total time. Under an additive, otherwise unchanged workload:

$$
\mathrm{Speedup}=\frac{1}{(1-a)+a/s+h}.
$$

{{widget:attention-cost}}

At `a = 0.4`, `s = 8`, and `h = 0.08`, total time becomes **0.73×**, giving **1.37×** speedup. At `a = 0.8` with the same other assumptions, it becomes **0.38×**, or **2.63×**. With only 10% attention share and 12% new overhead, the change is a slowdown.

This model gives an initial estimate with batch, other work, and quality held fixed. If recovered memory permits a larger batch, the operating point changes; near saturation, queueing changes nonlinearly too. Service capacity then needs to be measured at the new operating point.

The same caution applies to combinations. Sparse attention, quantization, speculative decoding, and loops alter one another's bottlenecks. Multiplying four independently reported speedups is not a cost model.

## Selecting and evaluating a sparse design {#practice}

1. **Name the target phase.** Pretraining forward/backward, long-context adaptation, prefill, decode, and RL rollout have different profiles.
2. **Profile the baseline.** Separate projections/MLP, attention, selection, HBM reads, network, and scheduler time. Record context and batch distributions, not just their means.
3. **Measure state memory.** Include all KV, indexer entries, recurrent state, metadata, temporary gather buffers, replicas, and any backing devices.
4. **Test information retention.** Evaluate multi-hop retrieval, multiple values per key, repeated corrections, distractors, and tasks requiring dispersed evidence. Perplexity and a single-needle test are insufficient by themselves.
5. **Match the comparison.** For training, report matched-data and matched-compute results separately. For serving, hold hardware and quality fixed, then report TTFT, tail TPOT, and sustainable SLO-compliant request rate.
6. **Account for the transition.** Gate distillation, long-context adaptation, kernel engineering, and recurring cache transfer can change whether a saving pays back.

Sparse designs have more room to help when history access dominates and selection maps to regular hardware work. Short contexts and expensive index scans favor retaining a strong dense baseline. Evaluation also needs tasks that expose systematic omissions by the selector.

The [GPU allocation model](gpu-budget.html) takes the **measured complete service gain** as input: translate additional serving capacity into devices that can actually be released, then use those devices and the training deadline to price the next run.
