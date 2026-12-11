{
  "slug": "deepseek-v41-infra",
  "lang": "en",
  "number": 20,
  "date": "2026-11-06",
  "title": "DeepSeek V4.1 Flash: CSA2, MoE, and Infrastructure Cost",
  "description": "CSA2 and MoE infrastructure, with VLM mixed-grid batching, CUDA Graph measurements, a long-document CP design, and DCP recovery checks.",
  "category": "Model infrastructure",
  "kicker": "Architecture, kernels, critical paths",
  "tags": [
    "DeepSeek",
    "V4.1 Flash",
    "CSA2",
    "CSA",
    "MFU",
    "HFU",
    "MoE",
    "All-to-All",
    "PP",
    "CED",
    "FP4",
    "MegaMoE",
    "DeepEP",
    "FlashMLA",
    "推理优化",
    "稀疏注意力",
    "VLM training",
    "Mixed-grid",
    "CUDA Graph",
    "DCP",
    "Training recovery"
  ],
  "thesis": "V4.1 Flash uses CED, CSA2, low-bit caches, and fused kernels to reduce repeated computation, state storage, and execution overhead. Assessing these changes requires quality-matched timing and serving goodput; MFU describes only part of the result.",
  "visual_alt": "A causal encoder feeds a shared global KV store and a decoder. Three encoder stores and one decoder store support cross-layer reuse; local SWA remains layer-specific.",
  "updated": "2026-12-04",
  "date_event": "vLLM async RL article covering DeepSeek-V4.1",
  "date_source": "vllm-async-2026"
}

---

Long-running agents repeatedly process new tool results while retaining earlier context. DeepSeek V4.1 Flash addresses this workload through changes to prompt computation, KV storage, sparse indexing, and kernel execution. These mechanisms reduce different parts of the inference cost.

**V4.1 Flash uses pure Compressed Sparse Attention 2, or CSA2; the CSA–HCA mixture belongs to V4.** The distinction affects attribution: a faster CSA kernel reduces execution time for existing work, while sharing indices or stores removes some of that work. [@deepseek-v4] [@deepseek-v41-report]

The analysis separates required FLOPs, retained bytes, and critical-path time, then examines visual batching, CSA launch overhead, CP, and recovery through a set of [VLM training experiments](#training-experiments).

## Model configuration and cost metrics {#version}

| Property | V4.1 Flash disclosure | Infrastructure consequence |
| --- | --- | --- |
| Backbone | 552B parameters; 40 layers split into a 20-layer causal encoder and 20-layer decoder | Weight storage and active computation need separate estimates |
| Conditional memory | A further 196B Engram parameters | Embedding placement, lookup traffic and optimizer state must be budgeted separately |
| Activated parameters | Approximately 8B per input token during prefill; 16B per output token during decode | Prompt and output capacity require separate sizing |
| Global attention | CSA2; first two backbone layers use SWA only | Layer sharing and index reuse replace V4's CSA/HCA arrangement |
| MoE | One shared expert plus 384 routed experts per layer; six routed experts selected per token | Small active work still needs routing and distributed expert capacity |
| Context | Up to 1,048,576 tokens; SWA window 128 | Global cache growth and bounded local state have different lifetimes |

These values come from report §§2 and 4.2 and the released configuration. The configuration's three extra draft layers are outside the 40-layer backbone. “552B” does not include the additional 196B Engram tables, and “8B prefill” is not a training parameter count. [@deepseek-v41-report] [@deepseek-v41-config]

Four cost measures are relevant: **training time per valid token and target quality; prefill time per uncached token; decode time per accepted output token; and bytes retained or transferred per active/cached session.** A single tokens/s number loses too much of the workload mix for capacity planning.

## MFU can fall while the system gets faster {#mfu}

For a homogeneous GPU pool, a conventional training definition is:

$$
\mathrm{MFU}=
\frac{F_{\mathrm{model,\ step}}}
{t_{\mathrm{step}}\,G\,P_{\mathrm{peak}}}.
$$

The numerator counts the declared model's required forward and backward arithmetic; the denominator is elapsed time multiplied by the relevant device peak. PaLM's definition excludes activation rematerialization from model work and discusses HFU as including implementation-dependent executed arithmetic. Optimizer work, accounting scope and precision conventions must also be stated explicitly. [@palm-mfu]

Three implications matter for CSA2:

1. **Unexecuted dense interactions cannot be counted as sparse model work.** Doing so inflates the numerator and overstates MFU. A separately labeled dense-equivalent throughput can be useful, but it is not this MFU.
2. **A learned indexer and compressor are part of the model.** Their required floating-point arithmetic belongs in the stated model-work convention. Top-k comparisons, address calculation, gather/scatter and network transfers mostly require other metrics. Calling all indexer work “overhead excluded from MFU” hides a consequential architecture cost.
3. **HFU is not a bandwidth or synchronization meter.** A large HFU–MFU gap can reflect recomputation or extra arithmetic. It does not identify gather traffic, idle time or All-to-All as the cause.

Suppose a hypothetical system has an aggregate peak of 1,000 TFLOP/s. A dense step needs 100 TFLOP and takes 250 ms: MFU is 40%. A sparse step needs 25 TFLOP and takes 100 ms: MFU is 25%, while the step is **2.5× faster**. This comparison assumes equally useful batches and adequate quality; it is arithmetic, not a DeepSeek measurement.

{{widget:infra-mfu}}

In this example, the lower MFU accompanies a shorter batch time. With model, precision, and batch fixed, MFU can track exposed overhead. Across architectures, it must be interpreted alongside the change in required work.

For mixed BF16/FP8/FP4 execution, report per-precision work or a declared equivalent-FLOP convention with a compatible peak. Attention sparsity does not license the use of a GPU's **2:4 structured-sparsity peak**. The V4.1 report's BF16-equivalent decode plot weights BF16, FP8 and FP4 work by 1, 0.5 and 0.25; those weights are a compute convention, not measured latency ratios. [@deepseek-v41-report]

The cited sources do not establish universal training-MFU ranges of “3–10% unoptimized CSA,” “20% after optimization,” or “35–55% dense attention.” Such percentages need a specified model, sequence length, batch, selected k, hardware, precision, topology, kernels, forward/backward scope, and peak convention.

## CED removes most decoder work from prompt processing {#ced}

In a conventional decoder-only model, prompt tokens traverse every layer because every layer needs to build its own KV. CED changes the dependency graph. The decoder's **global KV is projected from the final causal-encoder hidden states**; it does not require running every prompt position through every decoder layer.

Local SWA remains layer-specific, so the decoder still needs local state. With bounded replay, it processes a short prompt suffix to prepare that state. Ignoring unequal layer costs, projections and scheduling overhead, the report's large-prompt compute argument is:

$$
NL\quad\longrightarrow\quad
N\frac{L}{2}+\min(N,W)\frac{L}{2},
\qquad L=40,\ W=128.
$$

For N much larger than W, this approaches half the layer-token work. For short inputs, boundary work matters more. The result is a prefill mechanism, not a blanket 2× speedup for decoding, training, or every request. The approximation in local-state reconstruction is addressed below. [@deepseek-v41-report]

The CED boundary adds runtime costs omitted by the layer-work estimate. DeepInfer compacts retained hidden states, residual state and sparse routing rows there, then clears derived candidate-scheduling metadata. Under CP, the compacted contribution can require an all-gather and a second selection. Masked rows still cost compute if the GEMMs continue to process them. [@deepinfer-yoco]

This also changes capacity planning: use the measured input/output mix and cache-hit distribution to size prefill and decode pools. Do not insert “8B active” into a generic training formula; training the backbone still involves encoder and decoder work and their gradients.

## CSA2 reduces how often the model stores and searches history {#csa2}

CSA2 decouples **KV sharing** from **selection sharing**:

| Mode | Global main KV and indexer K | Top-k selection | Still local to each layer |
| --- | --- | --- | --- |
| Full | Generates a new shared store | Computes fresh scores and indices | Main Q and SWA KV |
| Reindex | Reuses the preceding store | Uses its own indexer Q to select again | Main Q and SWA KV |
| Reuse | Reuses the store | Reuses the latest indices for that store | Main Q and SWA KV |

The first two layers use SWA alone. The other 18 encoder layers form three groups: one Full plus five Reuse layers, with compression ratio 2. The 20 decoder layers use ratio 1: one Full layer, four Reindex layers, and 15 Reuse layers. In total, the backbone has **four global-KV producers, eight index-producing layers, and 30 CSA2 Reuse layers**. The zero-based source lists are KV: 2, 8, 14, 20; indexing: 2, 8, 14, 20, 24, 28, 32, 36. [@deepseek-v41-config]

CSA2 also simplifies the old compressor. It removes CSA's overlapping 2m-token compression neighborhoods and compression absolute positional embeddings. Indexer K is projected from main KV instead of using a separate hidden-state compression path.

In the decoder, the first Full layer both selects its own top-512 and constructs a larger candidate pool: up to **2,048 blocks × 8 positions = 16,384 positions**. Each block is scored by its maximum position score. Subsequent Reindex layers select their own top-512 inside this pool; Reuse layers do no new scoring. This restriction is introduced with corresponding post-training adaptation. [@deepseek-v41-report]

The remaining selection work can be estimated by counting index positions scored for one new token at decode context N. Ignoring block tails and masking details, the disclosed layout gives approximately:

$$
3\frac{N}{2}+N+4\min(N,16384).
$$

Indexing cost is not constant: the three encoder Full layers and the first decoder Full layer still scan their visible history. Only the later decoder indexers have a bounded search domain. Likewise, “top-512 attention” does not mean the entire layer reads only 512 historical entries.

The implementation distinguishes reusable scheduling metadata from fresh query-dependent scores and converts selected candidate-local positions back into cache addresses. **Layout metadata can be prepared in advance; arbitrary future top-k results generally cannot.** CSA2 reuses selections because the model explicitly permits it. [@deepinfer-indexer]

## Calculating 890 bytes per token {#cache}

The 890-byte figure is worth unpacking because the scale bytes and cross-layer sharing both matter. Combining the configuration with the cache-format definitions gives:

| Stored item | Payload and scales | Bytes per stored entry |
| --- | --- | --- |
| Main KV | 512 E2M1 values; one E4M3 scale per 16 values | 256 + 32 = **288** |
| Indexer K | 128 E2M1 values; one UE8M0 scale per 32 values | 64 + 4 = **68** |
| Local SWA KV | 512 FP8 values; one scale per 32 values | 512 + 16 = **528** |

The three encoder stores each add half an entry per original token; the decoder store adds one. Hence:

$$
b_{\mathrm{global}}
=\left(\frac{3}{2}+1\right)(288+68)
=890\ \mathrm{bytes/token}.
$$

At 1,048,576 tokens, this is **890 MiB, about 0.87 GiB**, of raw global-cache payload for one logical sequence across the backbone. It excludes SWA, page padding, metadata, temporary buffers, weights, draft state and parallelism-related replication. The scale bytes are essential to this calculation. [@deepinfer-cache-formats] [@flashmla-v41]

The two FP4 formats also serve different purposes. The indexer uses MXFP4 for low-precision arithmetic. Main KV uses E2M1 plus finer E4M3 scales, following the report's NVFP4-like layout without a second global scale; it is dequantized before attention. **A four-bit cache is not evidence that the attention GEMMs execute in FP4.** SWA stays FP8 because it is more quantization-sensitive. QAT for main KV is introduced during post-training. [@deepseek-v41-report]

“History read by this query” and “history retained for future queries” are separate quantities. Sparse selection mainly changes the first; compression, layer sharing and quantization change the second. This distinction is essential when moving from an attention speedup to an HBM capacity estimate.

## Make the remaining sparse path efficient {#kernels}

Sparse attention introduces selection, irregular loads and dequantization. It also removes a large, easy-to-count matmul workload, making fixed overhead more visible. Neither fact means every sparse tensor-core operation must be a tiny matrix.

The kernel optimizations can be grouped by the intermediate buffers or dependencies they remove:

| Path | Concrete optimization | What it reduces |
| --- | --- | --- |
| Top-k | DeepSelect scans contiguous blocks, filters by a rising threshold, and compacts candidates in shared memory | Global rereads and selection work |
| Sparse attention | FlashMLA fuses surrounding RoPE, attention, conjugate output RoPE and FP8 cast operations | Intermediate traffic and small launches |
| Residual mixing | Single-Pass mHC changes when mixing coefficients are consumed; Mega-mHC fuses residual update, mixing, prediction, pre-norm and conversion | A dependency-driven extra pass over residual state |
| Routing, casting and experts | Dedicated TileKernels and DeepGEMM paths, grouped/masked GEMMs and fused MoE | Packing/casting overhead, host dependence and intermediate buffers |

DeepSelect's algorithm reads the score input once in contiguous blocks while maintaining a much smaller candidate buffer. Its expected compaction-work analysis assumes random block order; the initial input scan remains linear. The implementation also uses bit masks and CTA clusters for appropriate small-batch cases. This regularizes **selection execution** without forcing the model to replace its final token-level selection with block attention. [@deepselect-algorithm]

Index sorting is a tradeoff, not a universal optimization. DeepSelect recommends disabling sorted indices or unused value output when downstream code allows it; the inspected DeepInfer path does request sorted indices. Removing that request requires checking downstream layout, numerical order and reproducibility. The advertised TopK speedup is relative to specific torch.topk cases, not the whole model. [@deepselect-current] [@deepinfer-indexer]

FlashMLA's current fused API includes an optional Q-normalization capability used by V4, **not the corresponding V4.1 path**. Weight-layout preparation is part of the CUDA integration. Pin the version: the inspected README explicitly says the September 2026 transition removed older-model and Hopper support from the current branch. [@flashmla-v41]

A historical example makes the hardware issue concrete. The V3.2/Hopper sparse-decoding note identifies dequantization on CUDA cores as a bottleneck, then shares dequantized KV between two query-head CTAs using distributed shared memory. The reported kernel rises from **250 to 410 TFLOP/s** on H800 at batch 128, 128 query heads, two query positions and top-k 2048. This is a sparse-kernel result under stated conditions, not V4.1 training MFU; it also demonstrates why a universal low utilization ceiling is unjustified. [@flashmla-hopper-sparse]

For mHC's four residual streams, the report's activation-traffic formula moves from (4n + 4)d to (2n + 2)d: **20d to 10d** at n = 4. This halves the stated residual-path traffic, not all layer traffic. It required shifting the mixing-coefficient dependency by one block, an architecture change rather than arbitrary compiler fusion. The report retains a multi-kernel implementation during pre-training and uses Mega-mHC for deployment. [@deepseek-v41-report]

After these changes, the report says a **CSA2 Reuse-mode layer** uses 15 kernels in prefill and 11 in decode. Full and Reindex layers do additional work. Public TileKernels and DeepGEMM interfaces expose the surrounding primitives, but their availability is not proof that every framework has integrated the same execution graph. [@tilekernels-current] [@deepgemm-current]

## MegaMoE expert-wave scheduling and communication limits {#moe}

A routed MoE forward logically contains:

**router → dispatch → expert gate/up/down work → combine.**

Dispatch and combine are two logical token exchanges per **forward** layer. Backward adds the corresponding reverse/transpose communication and other training collectives. Calling the entire training layer “two All-to-All operations” omits substantial work.

Nor is an All-to-All API inherently a full-device barrier. NCCL normally enqueues work asynchronously on its supplied stream. Dependencies, late ranks, output readiness and certain grouped multi-stream calls can still impose synchronization. An independent stream supplies scheduling freedom; it does not supply missing data or free bandwidth. [@nccl-stream-semantics]

V4 report §3.1 describes MegaMoE's more concrete schedule: partition experts into **waves**. When a wave's communication is ready, start its computation without waiting for every expert. Overlap current-wave compute with next-wave dispatch and completed-wave combine. The fused kernel spans the communication and expert-compute stages. This is especially relevant to small, uneven batches near an RL rollout tail. [@deepseek-v4]

The V4 report attributes 1.50–1.73× gains over its non-fused MoE baselines, and up to 1.96× in latency-sensitive cases. Those are author-reported results for that EP/MoE scheme, **not a V4.1 whole-model multiplier**. V4.1 explicitly lists Mega-MoE in its inference kernel flow, and the current DeepGEMM interface supports FP8 inputs with FP8/FP4 expert weights. [@deepseek-v41-report] [@deepgemm-current]

The compute-to-communication ratio gives an initial estimate of whether computation can fully hide communication. For a SwiGLU expert with hidden size h and intermediate size d, approximate forward work per token-expert pair is 6hd FLOPs. If dispatch uses one byte per element and combine two:

$$
\frac{V_{\mathrm{comp}}}{V_{\mathrm{comm}}}
\approx\frac{6hd}{h(1+2)}=2d.
$$

Under ideal overlap, hiding communication requires the available compute-to-network ratio C/B not to exceed that work-to-byte ratio. Substituting V4.1 Flash's d = 2304 gives **4,608 FLOPs/byte**. This is a rough balance check rather than a measured cluster threshold. It leaves out scales, metadata, expert imbalance, node aggregation, local experts, protocol overhead, latency and shared-resource contention.

A faster low-precision GEMM or a smaller expert leaves **less compute time in which to hide communication**. Better kernels can make the network constraint more visible. Fusion therefore increases the importance of checking topology and load balance together with compute.

The inspected DeepEP V2.x uses a NCCL Gin backend and explicitly requires SMs for EP dispatch/combine. Its old V1/NVSHMEM interfaces have been removed. Do not transfer an old “zero-SM” or API claim onto the current path. Separate communication kernels, fused MegaMoE and generic NCCL collectives are related implementations, not interchangeable labels. [@deepep-current]

## PP now carries shared attention state as well as activations {#pipeline}

Keep three granularities separate:

| Granularity | Scheduled unit | Dependency it can hide |
| --- | --- | --- |
| Outer pipeline parallelism | Layer stages and batch microbatches | Stage-boundary transfers and useful work from other microbatches |
| Virtual/interleaved PP | Multiple model chunks per physical rank | Some stage idle intervals, at additional scheduling/state cost |
| Inner MoE pipeline | Token chunks or expert waves inside a layer | Dispatch/combine beneath ready expert work |

A model with MoE usually has attention and MoE within its Transformer blocks. Alternating a “dense attention stage” and a “MoE stage” is not inherent. Balance stages by **measured forward/backward critical-path time, state lifetime and exposed communication**, including where Full, Reindex, Reuse and Engram modules land.

V4.1 creates a particular PP challenge: a shared KV/index producer and its consumers may occupy different stages. The report describes:

- **Shadow indexers:** lightweight executable replicas on participating stages, with a single logical parameter owner for optimization/checkpointing and the necessary parameter synchronization and gradient aggregation.
- **Extended P2P payloads:** intermediate representations and sparse routing information passed to downstream consumers, partitioned consistently with CP.
- **Per-microbatch state management:** retain shared state across forward, activation recomputation and backward until the last consumer finishes.

Cross-layer reuse also changes the lifetime of indexer outputs. Sharing saves arithmetic and duplicate KV, but some buffers now have to survive longer or cross a stage boundary. That can change peak training memory and PP balance. The four mHC residual streams also need to be counted before calling the stage-boundary activation small. [@deepseek-v41-report]

The topology lineage needs equally precise attribution. **V3's node-limited routing allowed each token to reach up to four nodes.** It did not constrain all selected experts to a single NVLink island. Its dispatch path exploited cross-node IB followed by intra-node NVLink forwarding; those reported hardware ratios are properties of that setup. DualPipe coordinates forward/backward computation and communication, with memory and placement tradeoffs beyond a basic 1F1B switch. None of this reveals an otherwise undisclosed V4.1 production PP degree or routing-node limit. [@deepseek-v3] [@dualpipe-current]

For a Megatron-based integration, the pinned Bridge guide documents `overlap_moe_expert_parallel_comm`, but also virtual-pipeline prerequisites when PP > 1, the `flex` dispatcher requirement for DeepEP/HybridEP, and incompatibilities with shared-expert overlap and some recomputation modes. Small EP can be flat or slower. The named switch is a starting point for a matched-stack profile, not proof of successful overlap. [@bridge-ep-overlap]

## Training infrastructure has more than attention and A2A to optimize {#training}

Attention and A2A explain only part of the training cost. Three other mechanisms in the report affect training capacity and scheduling.

**Separate vision execution from the LLM pipeline.** The report places the vision encoder outside the LLM parameter tree and organizes end-to-end training into vision forward, LLM forward/backward, and vision backward. During contrastive vision pre-training, the text and vision all-gathers can be placed under independent forward/backward work. For image-dense long sequences, balanced sharding across CP ranks avoids repeatedly loading each image or overwhelming one host.

**Keep lookup work predictable.** Engram lookup addresses depend on input tokens, so they can be prefetched before a stage processes its microbatches. This is an actual precomputable dependency, unlike future query-dependent CSA2 scores. Tables are row-sharded; optimizer states are further sharded across replicas. Gradients are buffered and returned to their owners after backbone backward. FP8 values and scales flow into the following GEMM.

**Budget optimizer state by parameter family.** The report uses Muon for suitable matrices, head-wise updates for Query/Key weights, and a momentum-plus-Sinkhorn update for Engram/embedding/head matrices. The latter avoids Adam's second moment buffer and maintains row/column scaling vectors to limit repeated full-table writes. Normalization and other non-matrix parameters retain AdamW. A single “bytes per parameter” assumption misses this heterogeneous state budget. [@deepseek-v41-report]

Engram placement also differs by workload. The deployment account describes deterministic host-memory prefetch over RDMA; the RL rollout account keeps tables in GPU memory to reduce host-memory pressure and fragmentation. Counting 196B entries as free because lookup is sparse, or assuming one placement everywhere, produces the wrong capacity estimate.

## VLM training experiments: mixed-grid batching and CUDA Graphs {#training-experiments}

The following measurements come from our own DeepSeek-V4.1-Flash VLM training experiments, rather than the official results cited above. The tests have different scopes: a reduced-expert throughput run on 16 GPUs; mixed-grid eager validation on 64 GPUs; single-GPU, MBS1 attention forward/backward comparisons; and DCP recovery checks on a small model across 64 GPUs. Together they do not constitute a full-scale training result for the original model.

The visual path first batches images with different grids. Patches from the same microbatch are flattened into one ViT call while preserving **per-image 2D RoPE coordinates and FA4 varlen sequence boundaries**. Outputs then pass through the aligner according to their original grids and return to the embedding sequence through precomputed indices. Batching execution must preserve the attention boundaries between images; a flattened patch offset cannot replace its original two-dimensional coordinate.

The packed SwiGLU patch-row count becomes a runtime argument to avoid repeated Triton compilation when token counts change. This and CUDA Graph bucketing address different constraints: the former reduces kernel specialization, while the latter fixes replay capacity and buffer addresses. A runtime row count does not guarantee that every shape, dtype, stride, or autotune configuration shares a compiled kernel. Triton's [JIT interface](https://triton-lang.org/main/python-api/generated/triton.jit.html) distinguishes runtime arguments, specialization, and explicit constexpr values.

ViT Graph buckets use `PATCHES:SEQUENCES` to fix both total patch capacity and the number of FA4 sequence slots, selecting the smallest eligible bucket for the input. Tail padding forms independent dummy sequences and is removed after replay; the aligner and embedding scatter remain outside the graph. Patch capacity alone is insufficient when many images exhaust sequence slots. Dummy boundaries, positions, and gradients must be isolated from real images, not merely cropped at the output. Capacity bucketing also does not establish that every grid has identical capture requirements: the actual shapes and varlen parameters still need checking.

The visual measurements for the RoboPoint packed layout are below. “Before/after” retains the original comparison; the individual contributions of mixed-grid batching, the SwiGLU change, and Graph execution have not yet been separated:

| Layout | Forward ms | Backward ms | Visual wall ms | Peak allocated GiB |
| --- | --- | --- | --- | --- |
| 8K / GBS256 | 1,136.4 → 504.6 | 2,283.2 → 1,670.7 | **3,377.0 → 2,175.1** | **23.49 → 10.76** |

Visual wall time falls by **35.6%**, or about **1.55×** speedup; peak allocated memory falls by about **54.2%**. This is not a 35.6% reduction in the complete training step, and the table does not attribute all savings to Graph execution. Forward, backward, and wall measurements are not directly additive: the original F+B values sum to 3,419.6 ms, versus 3,377.0 ms wall time. The raw measurements are needed to distinguish statistical aggregation from timing-window differences; the discrepancy alone does not establish overlap.

Bucket selection also depends on the actual patch/grid distribution. Oversized buckets spend more work on padding; too many buckets increase captures and resident Graph pools. A complete comparison includes input copies, the external aligner/scatter, handling of bucket misses, and capture cost amortized over subsequent replays. The [PyTorch CUDA Graph documentation](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-graphs) describes fixed addresses, warmup, and memory pools; the bucket scheme and graph boundaries here are choices in this training implementation.

## Packed CSA: document count and launch gaps {#packed-csa-training}

The single-layer CSA experiment fixes the packed document layout and the addresses of input and upstream-gradient buffers, copying fresh input before replay. Ordinary and compressed RoPE frequencies are prepared on the GPU using the training path's **FP32 convention**, removing CPU-to-GPU copies during Full/Reindex capture. Execution layout and addresses are fixed; scores and Top-K selections for each new input still follow the model's rules. Graph capture does not precompute selections for future queries.

The following comparison uses many short documents. Each entry is the **median F+B CUDA event time over 11 steady-state samples**, in ms. Input copies and capture are outside the timing window.

| Layer type | 8K: eager → Graph | Time reduction | 16K: eager → Graph | Time reduction |
| --- | --- | --- | --- | --- |
| L2 Full: produces global KV and indices | **55.31 → 17.64** | **68.1%** | **97.05 → 37.39** | **61.5%** |
| L24 Reindex: reuses global KV and recomputes indices | **46.39 → 16.55** | **64.3%** | **84.18 → 34.55** | **59.0%** |

These four cases give about **2.44–3.14×** single-layer speedups. With a three-document layout, the measured layer-time reductions are only about **1%–7%**. “8K” or “16K” alone therefore does not describe the Graph benefit; document count and the length distribution also matter. Many short documents can create more per-document scheduling and small kernel launches. A graph can reduce the exposed portion of that overhead, but it does not remove attention, teacher, or indexer computation still required by the training objective.

The full-model trace provides another measurement. At **PP8, 8K, step 16**, medians over **32 `attn_f` samples** are:

| Layer type | Main GPU-stream envelope ms | Pre-launch gap ms |
| --- | --- | --- |
| L0 Nothing | 17.90 | 5.63 |
| L38 Reuse | 19.49 | 5.78 |
| L2 Full | 66.93 | 37.74 |
| L24 Reindex | 56.99 | 31.22 |

Nothing names the global-CSA branch type; the layer still performs SWA and other work. Full/Reindex show substantially larger pre-launch gaps in this trace. The next investigation is per-document Python/C++ scheduling, metadata preparation, and dependency waits; a gap on the main stream does not mean every SM is idle. The previous table measures single-layer **F+B**, while this table measures **attention forward** within a full-model run, with different sampling. Subtracting values across the tables would not measure the CPU overhead removed by Graph execution.

The L2/L3 breakdown within the same 16K microbatch is more specific. Both sparse cores take about **1.9 ms**; L2 additionally spends **8.44, 4.93, and 2.53 ms** on the teacher, indexer score, and Top-K/sort, respectively. In this configuration, these training components and their launch behavior deserve investigation before further tuning of the sparse core. Reusing, fusing, or reducing teacher work depends on the supervision objective and implementation; its cost alone is not a reason to skip it.

CUDA Graphs and operator fusion address different costs. Graph replay mainly reduces repeated scheduling and submission overhead; fusion can also reduce intermediate tensor traffic and kernel count. They can be combined, but separate ablations are needed to avoid counting the same saving twice.

A single-layer graph also adds about **0.52–2.45 GiB of reserved memory**. This differs in both metric and test scope from the visual table's allocated memory, so the two cannot be subtracted. Full-model integration needs the peak with layers, buckets, and in-flight microbatches resident together. Whether Graph pools can share storage depends on replay order and lifetime.

## Long-document CP: halos, compressed pools, and gradient ownership {#training-cp}

This path remains in progress. The recorded design exchanges only a left-neighbor halo for main KV and all-gathers the compressed pool and indexer K. Backward reduce-scatters compressed-pool gradients to their owners in FP32. No correctness or speedup result is available yet for this path.

A local window and global compressed state need different communication. A left-neighbor halo is sufficient only if one neighboring shard covers the required window. Shorter shards or document boundaries within the window require checking neighbors, positions, and masks again. A global compressed pool can be smaller than raw KV while still incurring replication and all-gather traffic; this is not an entirely local communication scheme.

Backward ownership needs a corresponding check. Gradient contributions from ranks that consumed all-gathered state must return to the owner with the correct reduction, without an extra or missing division by CP size. Halo input gradients must also return to their source. A shared pool produced by a Full layer may have multiple Reindex/Reuse consumers. State cannot be released before the relevant contributions have accumulated; checking a single layer's communication is insufficient.

FP32 reduction can reduce low-precision accumulation error, but affects network traffic and buffer size and does not guarantee the same summation order as a single GPU. The next correctness comparison should fix inputs and upstream gradients, check outputs, input gradients, and parameter gradients against a no-CP reference, and vary document boundaries, local windows, and compression groups across shards. Performance measurements also need exposed all-gather/reduce-scatter time and peak memory.

## DCP recovery: next-step equivalence at the same topology {#training-recovery}

Same-topology DCP recovery passed **64-GPU small-model validation** at **PP8/EP8/ENP8**, covering three optimizer paths:

- AdamW;
- hybrid Muon + `column_a2a`;
- hybrid Muon + `peer_read`.

For each configuration, 64 ranks save state and new processes load it before the next update. The recorded next-step result is bitwise identical. This refers to each configuration's own recovery comparison, not equality between AdamW and Muon or between the two Muon communication paths.

The test goes beyond checking whether a checkpoint can be opened: it checks whether restored state supports the next update. Its result is still limited to this same-topology, one-step comparison. DCP provides distributed state-dict and resharding mechanisms, as described in the [PyTorch DCP documentation](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html). Custom Muon state, parallel groups, and parameter mappings need separate validation when topology changes. One matching update does not replace multi-step, RNG, data-cursor, or interrupted-save recovery tests.

Graph input, output, and gradient buffers must also be rebuilt or rebound after recovery; CUDA addresses from the previous process cannot be reused as checkpoint state. Testing complete training continuation requires these runtime states and the next real packed batch, rather than weight loading alone.

The 16-GPU reduced-expert run has a separate throughput reading of **406 TFLOP/s**. The current record does not specify the GPU model, precision, or whether the value is per GPU or aggregate, so no MFU is derived here. Reducing expert count also changes routing load, GEMM shapes, and the communication fraction; this throughput cannot be directly extrapolated to the original model size.

Single-layer savings ultimately need evaluation on the full-model critical path. If the optimized component originally occupies fraction f of the step, its local speedup is s, and new exposed overhead is fraction δ of the original step, with other work unchanged, a simplified estimate is:

$$
S_{\mathrm{step}}\approx\frac{1}{(1-f)+f/s+\delta}.
$$

Here δ should include copies, padding, work outside the graph, and amortized capture cost omitted from the single-layer table. With PP, check whether the slowest stage changed: accelerating another stage may barely affect the steady-state step. Validation should proceed from a same-input numerical comparison to layer-level profiling, then full-model step time and useful tokens/s at the same model configuration, batch, packing, and topology. The visual wall-time speedup of 1.55× and one CSA layer's 3.14× cannot be multiplied into a full-model speedup.

## Bounded replay buys persistent-cache savings with approximation {#replay}

The two reported cache ratios have distinct meanings:

- **Approximately 1/4 global-KV footprint versus V4-Flash:** cross-layer storage sharing and precision/layout changes.
- **Approximately 1/8 persistent-cache footprint under the compared workloads:** the global-cache saving plus removal of SWA from long-lived persistent storage, where SWA previously represented nearly half the capacity.

V4.1 retains long-lived global KV separately from short-lived encoder SWA state. The disclosed system uses a distributed pool provisioned from 10% of each host's DRAM for the latter, with a minutes-scale lifetime, while global KV has a much longer retention policy. Decoder SWA is prepared for decoding and is not prefix-cached. Removing SWA from persistent SSD storage does not remove its runtime memory. [@deepseek-v41-report]

If encoder SWA is missing on a global-prefix hit, replay the last W tokens of the cached prefix together with the uncached suffix. Replayed tokens rebuild local SWA while reusing, without overwriting, cached global KV. For the decoder, run its layers over the final W prompt tokens. These avoid the much longer receptive-field replay needed for exact local-state reconstruction.

**Bounded replay is approximate**, with errors potentially depending on the cache boundary. SWA dependencies accumulate across layers; replaying only W = 128 truncates them. The report explicitly says the reconstructed states differ mathematically from a full forward pass and can depend on where the cache hit ends. It reports negligible observed quality degradation and post-training adaptation, while leaving some boundary cases untested. The reported quality–cost tradeoff therefore needs additional evaluation at those boundaries. [@deepseek-v41-report]

The current DeepInfer example retains **140** tokens for its compact decoder path, covering the SWA window plus backtracking allowance. The difference from the report's 128-token mathematical window is an implementation constraint, not evidence that the model's SWA window changed. The open release also explicitly leaves the full cache service and disaggregated serving orchestration to integration work. [@deepinfer-runtime]

## EPD disaggregation and DSpark speculative decoding {#serving}

The report's **Encoder–Prefill–Decode disaggregation** separates *vision encoding*, language-model prefill and decoding. Here “Encoder” is the vision service; it should not be confused with CED's 20-layer causal encoder inside the language backbone.

Separate pools let input-heavy and output-heavy traffic scale differently. A smaller global cache reduces storage pressure and cache-transfer payloads, while CED reduces uncached prompt work. Whether this increases SLO goodput depends on cache misses, network placement, weights, concurrency and queuing—not just attention FLOPs.

DSpark tackles a different repeated cost: target decode iterations. Its three-block drafter proposes five positions per pass, with a lightweight Markov head for dependencies. A confidence head estimates acceptance, and a scheduler combines prefix-survival estimates with profiled engine throughput curves to choose verification lengths under the current load. It is trained after backbone pre-training and kept aligned during post-training. [@deepseek-v41-report]

This connects to the [DFlash analysis](dflash.html): the useful unit is **time per committed token**. Longer drafts can improve acceptance yield while hurting concurrent throughput. For V4.1, confidence scheduling belongs in the same profile as sparse attention, bounded replay, changing batch shapes and the target model's MoE traffic.

## Async RL improves fleet use while changing the consistency problem {#rl}

The V4.1 report describes **colocated, time-shared rollout and training**. Asynchronous sample generation does not mean separate rollout and learner GPU fleets execute simultaneously. Sample-level dispatch maintains in-flight concurrency; once sufficient data accumulates, training preempts generation at token boundaries.

It also preserves token-level rollout state across checkpoint changes, reuses stored KV on resumption, and concatenates routing from the actual rollout segments during training. Dataset-level concurrency control, early-short-sample handling, off-policy limits and stale-token loss masks address related distribution changes. [@deepseek-v41-report]

Retained KV needs a record of the weights that produced it. A fresh forward under new weights can produce different state, and routing replay addresses only part of that mismatch. Evaluating this continuation scheme requires behavior probabilities, state provenance, accepted-sample statistics, and learning quality alongside the prefill saving.

A separate vLLM report describes kernel-order and precision alignment for V4.1 Flash, including sparse attention, SWA and cache behavior, with bitwise-zero log-probability differences in its stated fixed-stack experiment. That establishes a specific consistency result. It does not prove that arbitrary checkpoint switching, replay boundaries or async lag preserve the same policy distribution. [@vllm-async-2026]

The [slime/verl comparison](slime-verl.html) and [GPU fleet plan](gpu-budget.html) discuss the corresponding resource allocation: measure **model quality and checkpointed training progress at a fixed GPU-hour budget**, including the costs of rollout, weight publication, state retention, and recovery.

## Measurement plan {#measurement}

A reproduction needs pinned checkpoint and revision, framework and kernel commits, GPU/driver/compiler versions, precision formats, cache layout, CP/TP/EP/PP groups, physical topology, routing policy, speculative settings, and replay mode. Measurements can then be separated by the resource each change is intended to save:

| Experiment | Hold fixed | Measure | Failure exposed |
| --- | --- | --- | --- |
| Training step | Valid tokens, packing, quality objective and model | Model-work convention, step time, optimizer/recompute cost, per-stage idle time | Inflated MFU, bad stage placement, long-lived shared-state buffers |
| Uncached prefill | Prompt/image lengths and batch distribution | TTFT distribution, encoder/decoder work, boundary compaction and CP transfers | Theoretical skipped work still executes; gather or host work dominates |
| Sparse path | Valid selected entries and quantized inputs | Indexer/TopK/gather/dequant/attention time, bytes/s, tensor-core issue rate | Selection or conversion dominates despite fast attention GEMMs |
| MoE | Routing trace and expert-token distribution | Dispatch, GEMM and combine timeline, exposed communication, skew, SM/network/HBM contention | Added overlap competes for resources or amplifies tails |
| Decode | SLO, output distribution and concurrency | p50/p95/p99 TPOT, committed tokens/GPU/s, rejection and verification costs | Peak throughput worsens user latency |
| Prefix reuse | Same tasks at varied hit/eviction boundaries | Cache bytes and traffic, replay work, log-probability deltas and task quality | Approximate reconstruction causes boundary-dependent failures |
| Async RL | Same fleet and held-out evaluation | Accepted groups, lag/state provenance, GPU-hours, learning quality and recovery | Faster generation produces less useful training data |
| VLM mixed-grid / Graph | Original grids, patch/image counts, batch and loss | Numerical comparison, bucket hits, work inside/outside the graph, allocated/reserved peaks | Cross-image attention, padding cost, incorrect scatter, too many buckets |
| Packed CSA training | Document layout, layer type, inputs and upstream gradients | Eager/Graph F+B, launch gaps, teacher/indexer, copy and amortized capture | Document count obscures cost; faster layers fail to shorten the full step |
| CP / DCP | Parallel layout, parameter mapping, inputs and optimizer configuration | CP outputs/gradients; resumed updates, data cursor, Graph reconstruction | Incorrect reductions or owners; only part of training state is restored |

For a same-model optimization, progressively enable changes and measure **exposed critical-path time**, not the sum of overlapping trace durations. For CED, CSA2 sharing, quantization or bounded replay, also test quality: these alter architecture or numerical/state semantics and require compatible training/checkpoints.

CSA2 shares stores and selections; CED skips much of the decoder’s prompt work; bounded replay reduces retained state; MegaMoE overlaps ready expert computation with continuing traffic. These savings address different constraints and carry different correctness conditions. Their combined value is the service capacity or learning progress a fixed fleet delivers at the required quality.

*Source note.* The technical report was accessed through its public Hugging Face mirror after direct access failed, and checked against the released configuration and selected official source files. Those snapshots were checked on 1 December 2026 (UTC+8). Performance results from public reports belong to the cited authors. The added training sections use experiment records and trace screenshots supplied by our team, compiled on 4 December 2026. Their arithmetic and implementation mechanisms were checked for this article; these GPU experiments were not rerun.
