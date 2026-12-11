{
  "slug": "gpu-budget",
  "lang": "en",
  "number": 18,
  "date": "2024-01-18",
  "title": "GPU Fleet Allocation: Serving Capacity and Trainable Model Size",
  "description": "A worked 256-H100 budget: reserve serving capacity under an SLO, then check the training deadline, token budget, and per-rank memory before choosing model size.",
  "category": "Systems",
  "kicker": "Serving demand meets training budget",
  "tags": [
    "GPU allocation",
    "Capacity planning",
    "Goodput",
    "MFU",
    "Chinchilla",
    "ZeRO",
    "TP",
    "PP",
    "DP",
    "RL rollout",
    "H100",
    "总卡量",
    "训练规模"
  ],
  "thesis": "Reserve serving replicas for the workload and SLO, then check the training deadline, per-rank memory, parallelism, and data budget to estimate feasible model sizes.",
  "visual_alt": "A GPU fleet divided into serving, platform reserve, and training, followed by separate compute and memory constraints on model size.",
  "updated": "2026-12-04",
  "date_event": "DistServe paper",
  "date_source": "distserve"
}

---

Allocating a fleet between serving and training starts with the serving workload. Its arrival trace and latency requirements determine how many complete replicas must remain available. The remaining devices, together with the training window, set a compute budget for the next model.

A fixed serving/training percentage does not account for either requirement. The replica count depends on latency requirements and the prompt/output mix; the training bound depends on data tokens, achieved efficiency, and memory per rank. Changing any of them can reverse the allocation.

The worked example uses a **hypothetical 256-H100 fleet**. The workload and efficiency values are assumptions, not cluster measurements. The calculator and Python script expose those inputs so the same calculation can be repeated with an actual profile.

## Define the workload before counting devices {#inputs}

The calculation needs two configurations: the model already serving traffic and the model planned for training. They need not have the same architecture, size, or precision.

| Input | Why it changes the answer |
| --- | --- |
| GPU type, HBM, interconnect, and node layout | Determines available kernels, state capacity, and feasible parallel groups |
| Peak arrival trace and model mix | Average requests per second can hide overload periods |
| Prompt/output distributions, cached prefixes, images, and tools | Changes prefill, decode, encoder, and resident-KV demand |
| TTFT, token-latency, and request-level SLO attainment | Determines useful service capacity rather than unconstrained throughput |
| Failure, upgrade, and platform reserves | Prevents normal traffic from consuming the last deployable replica |
| Training deadline and available hours | Converts remaining hardware into a compute budget |
| Data tokens, target quality, optimizer, and parallelism | Determines whether a candidate is meaningful and fits per rank |

Here “training” initially means full-parameter dense pretraining. SFT, LoRA, continued pretraining, MoE, loops, and RL require modifications described below.

## Size serving with capacity measured under the SLO {#serving}

Define `q_SLO` as the maximum sustainable arrival rate **per complete serving replica** for a specified workload and target fraction of compliant requests. A replica may span several GPUs. Measure it with open-loop arrivals or replayed traffic, so an overloaded server cannot quietly reduce the offered load by slowing the benchmark client.

Include queueing in TTFT. Report decode stalls or token deadlines as well as mean TPOT. Two independently good latency percentiles do not necessarily imply that the required fraction of requests satisfies both constraints.

DistServe explicitly optimizes service rate under TTFT and TPOT constraints, separating prefill and decode placement when useful. Sarathi-Serve instead uses chunked prefill and carefully composed batches to reduce the throughput–latency conflict. These are workload-dependent alternatives, not universal rules that every deployment should separate the two phases. [@distserve] [@sarathi-serve]

ConfluxServe offers a newer comparison: co-executing prefill and decode with different parallelism choices inside a batch. Its evaluation defines request compliance through token deadlines and measures capacity at over 95% attainment. Its reported experiments use a **single instance** on four or eight H100s; global cluster routing is outside that test. This is useful evidence for profiling the right unit, not a measured capacity value for our example. [@confluxserve-2026]

For homogeneous replicas, a first sizing rule is:

$$
R_{\mathrm{serve}}=
\left\lceil\frac{\lambda_{\mathrm{peak}}}{\alpha q_{\mathrm{SLO}}}\right\rceil
+r_{\mathrm{failure}},\qquad
G_{\mathrm{serve}}=g_{\mathrm{replica}}R_{\mathrm{serve}}.
$$

`α ≤ 1` is an optional operating margin; `r_failure` reserves whole replicas. If the capacity measurement already includes the desired operating margin, use `α = 1` rather than discounting it twice. Size failure reserve by the actual failure domain: one GPU, an eight-GPU host, and a zone failure are different events. With zero traffic, the calculator allocates no service replicas; add required idle standby to platform reserve.

For multiple models, add their independently required replica pools unless measured shared serving supports pooling. For disaggregated serving, profile prefill and decode pools plus KV-transfer bandwidth together. Dividing total tokens per second by a GPU headline throughput does not replace this step.

KV memory is another admission constraint. PagedAttention improves allocation efficiency, but prompt/output growth still consumes state. Little's law, `concurrent requests ≈ arrival rate × residence time`, helps check a steady-state trace; it is not a tail-capacity guarantee for bursty arrivals. [@pagedattention]

## The concrete fleet split {#allocation}

Use these **assumed** inputs:

| Quantity | Value |
| --- | --- |
| Fleet | 256 H100 SXM GPUs |
| Serving replica | 8 GPUs |
| Peak arrival rate | 24 requests/s |
| Per-replica capacity under the chosen SLO | 4 requests/s |
| Operating margin | 80% of that capacity |
| Failure reserve | One complete replica |
| Other platform reserve | 8 GPUs for evaluation, deployment work, or other committed use |
| Training allocation granularity | 8 GPUs |

The calculation is `ceil(24 / (0.8 × 4)) + 1 = 9` replicas: **72 serving GPUs**. After the separate eight-GPU platform reserve, **176 GPUs remain for training**.

For a training group size `g_t`:

$$
G_{\mathrm{train}}=
g_t\left\lfloor
\frac{G_{\mathrm{total}}-G_{\mathrm{serve}}-G_{\mathrm{platform}}}{g_t}
\right\rfloor.
$$

Apply this only when the numerator is nonnegative. Otherwise the serving plan itself is infeasible. Rounding can also leave idle cards that cannot form a required training group. In the example, 176 cards form 22 eight-GPU nodes; this still assumes the necessary inter-node connectivity and placement are available.

Keeping all other assumptions fixed:

| Peak requests/s | Serving GPUs | Training GPUs | Dense parameter bound for 1T training tokens in 30 days, under the compute assumptions below |
| --- | --- | --- | --- |
| 12 | 40 | 208 | 32.0B |
| 24 | 72 | 176 | 27.1B |
| 48 | 128 | 120 | 18.5B |
| 96 | 248 | 0 | No training allocation |
| 120 | 312 required | Infeasible | Serving plus reserve exceeds the fleet |

The allocation must be recalculated when traffic changes. A percentage that looked comfortable at 24 requests/s can leave no training gang at 96 requests/s under these assumptions.

## Convert available time into useful model computation {#compute}

For homogeneous devices and a stable allocation:

$$
C_{\mathrm{available}}=
G_{\mathrm{train}}F_{\mathrm{peak}}\,
\mathrm{MFU}_{\mathrm{active}}\,u_{\mathrm{time}}\,T.
$$

`F_peak` is the relevant **dense** peak at the chosen precision, not a sparsity-enabled marketing number. `MFU_active` is useful modeled training FLOPs divided by peak during active training; `u_time` covers downtime outside those measured active steps, such as unavailable windows and checkpoint/restart gaps.

Multiplying these factors requires checking the interval used to measure MFU. If it already includes the same downtime, applying another utilization discount counts that downtime twice. The numerator must also match the training-work estimate below: recomputation can depress MFU, so including it again in a work multiplier would double-count the overhead.

NVIDIA lists H100 SXM BF16 Tensor Core throughput with a sparsity footnote. This example uses approximately **989 TFLOP/s dense BF16**, rather than the roughly 1,979 TFLOP/s sparse figure. Actual sustained performance must come from the intended model and parallel configuration. [@h100-spec]

Assume 40% active MFU, 90% time availability, and 30 days:

$$
C=176\times989\cdot10^{12}\times0.40\times0.90
\times(30\times86400)
=1.6242\cdot10^{23}\ \mathrm{FLOPs}.
$$

For time-varying allocation, integrate achieved useful throughput over the available windows. Equal aggregate GPU-hours can deliver different progress when one allocation is fragmented, repeatedly preempted, or too small for a model-parallel gang. Mixed GPU fleets need calibrated group throughput; summing vendor peaks hides stragglers and communication.

## Infer parameters only after specifying the data budget {#parameters}

For a dense Transformer, the familiar parameter-multiply approximation is:

$$
C_{\mathrm{required}}\approx 6ND.
$$

It counts roughly one forward and two backward matrix-multiply equivalents. Long-context attention adds work; see the [attention cost model](sparse-attention-cost.html#flops). The calculator uses an explicit correction `κ ≥ 1`:

$$
N_{\mathrm{compute}}=\frac{C_{\mathrm{available}}}{6\kappa D}.
$$

This correction and MFU must use a consistent numerator. If MFU was already computed using the 6ND proxy and measured elapsed time, it already absorbs omitted work; do not then charge the same omission through `κ`. Prefer direct tokens/s measurements for a shortlisted model.

At **D = 1 trillion tokens and κ = 1**, the example gives **27.07B dense parameters**. This is a compute screening bound under the assumptions, not a validated training configuration. A 70B model on the same 1T tokens requires **77.58 days**, before any additional cost not captured by those inputs.

If data quantity is a decision variable, suppose instead that `D = ρN`:

$$
N_{\rho}=\sqrt{\frac{C_{\mathrm{available}}}{6\kappa\rho}},
\qquad D_\rho=\rho N_\rho.
$$

The Chinchilla study motivates jointly allocating compute to model size and tokens. An illustrative **ρ = 20 tokens/parameter** yields **36.79B parameters and 735.80B tokens** here. Twenty is not a universal minimum, fixed optimum, or quality guarantee. These are **two different plans**: 27.07B with fixed 1T data versus 36.79B with a different data budget. Do not take the smaller number as if they were independent constraints on the same run. [@chinchilla]

The parameter bound is meaningful only with a data or capability requirement. Tokens differ in quality, repetition, and domain coverage. A single optimizer step would formally count as training, but would say little about the resulting model’s usefulness.

## Check memory per rank, not just total HBM {#memory}

Take a particular mixed-precision Adam layout: BF16 weights (2 bytes), BF16 gradients (2), FP32 master weights (4), and two FP32 moments (8). That is **16 bytes per parameter** before activations and buffers. FP32 gradients, alternative optimizers, and offload change the accounting.

Under balanced tensor/pipeline partitioning, let `p = TP × PP` and `d = DP`. The idealized model-state memory per GPU is:

| Sharding | Bytes per parameter of the local model partition |
| --- | --- |
| No ZeRO | 16 |
| ZeRO-1 | `4 + 12/d` |
| ZeRO-2 | `2 + 14/d` |
| ZeRO-3 | `16/d` |

Multiply the coefficient by `N/p`. ZeRO stages partition optimizer state, then gradients, then parameters. They also change communication and transient materialization, which the state formula does not predict. [@zero]

For the 176 training GPUs, choose **TP = 8, PP = 1, DP = 22**, with ZeRO-1. Suppose profiling has left a **40 GiB per-rank model-state budget after activations, workspaces, and safety reserve**:

$$
N_{\mathrm{state}}=
\frac{40\cdot2^{30}\cdot8}{4+12/22}
=75.59\cdot10^9.
$$

This state bound is larger than the 27.07B compute bound. Memory therefore does not bind first **in this assumed layout**. With no ZeRO and the same budget, the state bound is only **21.47B**.

Actual feasibility requires the maximum-memory rank, the largest gathered layer, optimizer/update peaks, activation shape, pipeline imbalance, and supported parallel divisibility. Megatron's analysis explains why TP, PP, and DP must be chosen with topology and scheduling together. A cluster-wide sum of “free HBM” is not enough. [@megatron-scaling]

`min(compute bound, model-state bound)` is an initial screening rule. A representative warmed-up training segment at the intended sequence length, microbatch, and checkpointing setting can then supply step time and peak memory to replace the rough bounds.

## Try the assumptions, including infeasible cases {#calculator}

{{widget:fleet-budget}}

The model uses decimal **B = 10⁹ parameters**, **T = 10¹² tokens**, and binary **GiB = 2³⁰ bytes**. TFLOP/s uses 10¹² FLOP/s. The explicit attention/work multiplier defaults to one; the resulting example deliberately exposes the simple 6ND estimate.

Download the [standalone Python calculator](resources/gpu_budget.py). It implements the same assumptions, uses only the standard library, and prints the fleet allocation and both parameter estimates. It performs arithmetic; it does not submit a training job or benchmark hardware.

    python gpu_budget.py --total-gpus 256 --peak-rps 24 \
      --replica-rps 4 --replica-gpus 8 --days 30 --tokens-t 1

The full parameter set is available with `--help`. Saving the workload profile and measured training step beside the output makes a planning decision reproducible. That makes the inputs reviewable when traffic, software, or the target model changes.

## Estimating costs for MoE, loops, and fine-tuning {#variants}

For MoE, **total parameters** largely determine weight/optimizer residency; **activated computation** better approximates arithmetic. Shared experts, attention, routing, and expert imbalance add terms. For a 200B total / 20B active MoE, compute cost and model-state memory need separate estimates; the two parameter counts are not interchangeable. Expert-parallel sharding also changes which DP group owns each state.

For looped models, tied weights save unique parameter storage but repeated core visits still execute arithmetic and may retain separate state. A “compute-equivalent dense size” is neither the checkpoint size nor a guarantee of its knowledge capacity.

For SFT and continued pretraining, the incremental data budget can be much smaller, but the base model still occupies memory. LoRA saves trainable optimizer state; forward execution, much of backward propagation through the frozen backbone, activations, and base weights remain. Substituting only adapter parameters into `6ND` is incorrect.

These distinctions connect directly to the [latent-reasoning implementation guide](latent-reasoning.html) and the [Looped Transformer cost analysis](looped-transformers.html).

## If “inference” means RL rollout, use a pipeline model {#rl}

If “inference” means RL rollout, the allocation needs a different model. Customer traffic has a service commitment; rollouts supply a learning pipeline. That pipeline also pays for learner updates, reward/verifier work, any reference or critic, environments, and policy synchronization. The dense-pretraining budget has not covered them.

HybridFlow/verl explicitly studies placement and actor resharding between generation and training. Colocation can reuse memory across phases; separate pools can overlap work but duplicate states or incur transfer cost. The best allocation depends on the actual dataflow. [@hybridflow]

For a synchronous iteration, write the dependent stage times explicitly. For an asynchronous pipeline, a first balancing condition is:

$$
G_r q_r\approx\frac{G_\ell q_\ell}{e}.
$$

`q_r` is produced rollout tokens/s/GPU; `q_ℓ` is processed learner tokens/s/GPU; `e` is the number of learner passes over each produced token. Convert prompt work and masking into a consistent token-work unit before using the relation.

As an **illustrative rate example**, `q_r = 20`, `q_ℓ = 400`, and `e = 4` imply `G_r/G_ℓ ≈ 5`. With 176 cards and eight-card groups, 144 rollout plus 32 learner cards gives capacities of **2,880 versus 3,200 fresh-token equivalents/s**, before auxiliary stages. Those values are not measured GPU benchmarks or a recommended universal ratio.

Then check reward throughput, environment latency, rollout-length tails, weight-update traffic, bounded policy staleness, and actual memory placement. If the pipeline is synchronous, balancing overlapping rates is insufficient; compare whole-iteration time, including resharding. Neither analysis permits lending the same serving reserve to training while also counting it as immediately available failover capacity.

## Conditions for borrowing idle serving GPUs {#elastic}

An elastic policy can reserve a stable training core and borrow off-peak capacity for checkpointable jobs, data generation, evaluation, or specialized auxiliary work. Reclaim latency and checkpoint/restart time belong in the budget. Monitor serving SLOs under contention; spare arithmetic units do not imply spare HBM bandwidth or network capacity.

ZO-Curv is an instructive recent proposal: forward-only devices estimate curvature while first-order training continues elsewhere. The paper studies 125M–1.5B models; its main timing counts the training critical path and excludes concurrent curvature evaluations. It also reports a split **four-GPU learner plus four-GPU forward-only pool** on an eight-H100 node. [@zo-curv-2026]

This result concerns time to a target loss. A separate fleet-level comparison is total GPU time against assigning all devices to ordinary training. Live serving also needs an interference test. Capacity that would otherwise sit idle can still have a reclaim cost and a deadline.

## Recompute the split for the model that will actually serve {#decision}

If the new model will serve this workload later, its serving requirements feed back into the allocation. Each candidate size, architecture, and data budget needs its own `q_SLO(N)` and serving footprint. Recompute the remaining training allocation, then check the deadline again. The smaller model’s request capacity cannot justify the larger model’s future split.

Beyond Chinchilla-Optimal explicitly includes inference demand and finds regimes favoring smaller models trained longer. Its long-data-ratio experiments also warn against extrapolating a scaling fit far beyond the regime used to estimate it. Training-compute optimality and lifetime cost optimality are different objectives. [@beyond-chinchilla]

The result can be a short list of candidate configurations, each specifying the model, data, service replicas, parallel layout, predicted finish date, peak memory, measured quality, and uncertainty range. Sweep traffic, active MFU, training availability, and output length. Repeat profiling after changing attention, quantization, speculation, or loop count; their effect on service capacity can change the allocation itself.

For the stated example, the arithmetic answer is **72 serving GPUs, eight platform-reserve GPUs, and 176 training GPUs; about 27.1B dense parameters on 1T tokens in 30 days under the stated compute assumptions**. The allocation still needs validation through workload replay and a representative training run with the chosen model.
