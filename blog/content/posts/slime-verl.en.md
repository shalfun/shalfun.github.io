{
  "slug": "slime-verl",
  "lang": "en",
  "number": 19,
  "date": "2025-07-09",
  "title": "slime and verl: Scheduling, Policy Lag, and Recovery",
  "description": "Comparing slime and verl through rollout placement, trajectory reduction, policy correction, weight publication, and recovery on a fixed GPU budget.",
  "category": "RL systems",
  "kicker": "Scheduling, policies, recovery",
  "tags": [
    "slime",
    "verl",
    "Agentic RL",
    "Async RL",
    "Megatron",
    "SGLang",
    "vLLM",
    "GRPO",
    "PPO",
    "Policy lag",
    "GPU allocation",
    "强化学习"
  ],
  "thesis": "An RL scheduler changes which experience reaches the learner, how old it is, and which policy anchors the update. Comparing slime and verl requires checking sampling, updates, and persistence, then measuring learning quality and GPU-hours on the same total GPU allocation.",
  "visual_alt": "Rollout, a queue of versioned trajectory groups, and a learner, with a weight publication loop and a durable checkpoint boundary.",
  "updated": "2026-12-04",
  "date_event": "slime public introduction",
  "date_source": "slime-readme"
}

---

An RL framework connects sampled actions to optimizer updates through tool execution, reward computation, group assembly, policy statistics, and weight publication. Scheduling these stages affects both throughput and the experience that reaches the learner.

**slime exposes a fairly direct Megatron–SGLang path, with rollout and data contracts close to the underlying stack. verl puts a broader engine abstraction in front of those choices, alongside schedulers for colocated and separate resources.** Both have substantial async machinery. Their abstraction boundaries leave different integration work to the user, depending on the model, objective, and recovery requirements.

This comparison extends [Agentic RL](agentic-rl.html) and [GPU fleet planning](gpu-budget.html) to concrete implementations. The focus is how scheduler, serving-engine, and queue decisions affect learning quality per unit of compute.

## Fix the version before comparing the frameworks {#snapshots}

The comparison uses the following snapshots, inspected on **30 November 2026**. Pinning the version matters because the async paths are changing:

| Repository | Pinned commit | Commit time, UTC |
| --- | --- | --- |
| THUDM/slime | [e3b669fd1919](https://github.com/THUDM/slime/tree/e3b669fd1919b12e9c30749cbb11becfd6a271ce) | 27 November 2026, 08:04 |
| verl-project/verl | [90b3f11fd7bf](https://github.com/verl-project/verl/tree/90b3f11fd7bf85ba4ab2ce7dbf8d7922bb145fd0) | 30 November 2026, 04:53 |

The code links point to those commits. Their timestamps identify the inspected versions, rather than the original publication dates of the documents. The comparison combines code analysis, published results, and a small arithmetic model; it does not include a new hardware benchmark of the two frameworks.

For verl, the HybridFlow paper explains the original hybrid programming and resource-management argument. The current entry point selects a V1 trainer and `AgentLoopManagerTQ`; the old paper does not establish the behavior of every current async path. [@hybridflow] [@verl-trainer-dispatch]

## Backends, data exchange, and agent interfaces {#architecture}

| Boundary | slime, in the inspected path | verl, in the inspected path |
| --- | --- | --- |
| Learner | Megatron, with direct access to its model and parallelism configuration | Engine Workers wrapping a common engine interface; several training backends |
| Generation | SGLang engines and routing | vLLM or SGLang through rollout/server interfaces |
| Data exchange | Ray object-store path, or straw queues and stored payload references | V1 controller, TransferQueue, replay-buffer policy, and AgentLoop |
| Agent customization | Per-execution generation/reward hooks; a whole-rollout hook for orchestration changes | AgentLoop implementation and output contract; model-engine and scheduler configuration |
| First integration question | Does the exact model work through Megatron, SGLang, and the weight conversion path? | Does the exact engine × model × rollout × scheduler combination work? |

slime's README and system guide organize the core around training, rollout, and a Data Buffer. Direct Megatron arguments and `--sglang-*` forwarding make the underlying stack visible. Moving payloads through straw changes transport and persistence; it does not remove the training/serving interface. [@slime-readme] [@slime-system-guide]

verl's current Engine Workers guide puts `TrainingWorker` over `BaseEngine`/`EngineRegistry`, with FSDP/FSDP2, Megatron, Automodel, TorchTitan, and VeOmni entry points. The hybrid worker composes actor, rollout, and optional reference roles. This interface makes backend changes easier, but not every combination of architecture, precision, weight transport, and async mode has necessarily been tested. [@verl-readme] [@verl-engine-workers]

One instructive slime detail connects directly to [attention cost](sparse-attention-cost.html): its Qwen3-Next GDN adapter replaces layer specifications **inside Megatron**. The guide says the custom GDN parameters and gathered computation are replicated across TP/CP ranks. A launch accepting TP does not imply that these layers receive native TP memory or compute savings. “Architectures beyond Megatron” describes model adaptation, not a replacement training backend. Likewise, upstream slime's reference to the separate vLLM-based **vime** project does not establish upstream vLLM support. [@slime-layer-adapters]

## “Async” refers to several independent decisions {#scheduling}

The resource schedule depends on four separate decisions often grouped under “async”:

1. **Placement:** do learner and rollout use the same GPUs or separate pools?
2. **Admission and consumption:** are many generation requests concurrent, and can the learner consume completed groups while generation continues?
3. **Continuation:** can unfinished trajectories retain their prefixes and resume after a boundary or weight update?
4. **State ownership:** does unfinished work live in a process, an object store, or a recoverable queue?

A synchronous trainer can issue asynchronous HTTP requests. A separate rollout pool can still wait at a batch barrier. Partial rollout can help a synchronous loop avoid discarding a slow prefix. None of these choices alone proves training and generation overlap.

slime's `train.py` looks sequential: consume a batch, train, checkpoint when due, update weights. Its fully async rollout hook starts a background producer that survives those calls. The default object-store route uses a manager-local worker; the straw route selects distributed producers. Those CPU generation actors submit to GPU engines—they are not extra model replicas. The collector drains the required number of complete groups, retains surplus work, and applies backpressure. Aborted/pending members are retried while completed siblings can be retained. Weight publication still coordinates admission. The inspected fully async hook explicitly rejects `evaluation=True`, so evaluation needs a separate supported path. [@slime-driver] [@slime-scheduling] [@slime-async-implementation]

verl V1 names three modes. `sync` provides the baseline. `colocate_async` uses the shared pool with warmup and partial generation; it does not mean two full workloads simultaneously own all the same GPU memory. `separate_async` uses standalone rollout GPUs. In the current implementation, trainer GPUs host **no rollout engine by default**; `hybrid_rollout.enable_switch=True` adds the ability to lend them to generation during suitable idle intervals. `hybrid_engine=False` disables that switching, and the inspected switching path rejects rollout prefill/decode disaggregation. [@verl-v1-async] [@verl-separate-trainer]

These mechanisms need separate tuning. Producers can overlap tool waits, subject to serving capacity; prefetch can reduce the effect of long tails, at the cost of increased policy age; persistence simplifies recovery while adding serialization and I/O. Increasing queue length requires checking both throughput and training-data staleness.

## Trajectory fields, loss masks, and sample reduction {#trajectory-contract}

For agent RL, retain at least the sampled token IDs, model-action mask, behavior log-probabilities, reward provenance, group identity, execution identity, and policy-version information. Also retain multimodal preprocessing and tool/environment state needed by the intended continuation contract.

slime's `Sample` distinguishes `group_index`, `index`, and `rollout_id`. An execution split by compaction or subagents can yield several training segments. Giving siblings the same `rollout_id` lets the reducer average within the execution instead of treating every segment as a new independent rollout. The schema also carries masks, rollout log-probabilities, and weight versions. [@slime-sample-contract]

The segment reducer determines sample weighting. Suppose one execution splits into four segments and another remains one. Averaging all five losses equally gives the first execution four times the representation. This weighting needs to be part of the intended loss definition; otherwise serialization changes the objective.

slime's agent guide recommends starting with a per-execution generation hook and using the whole-rollout hook when scheduling itself must change. Tool results, observations, and template text need appropriate loss masking; decoding and re-tokenizing the final conversation can break the alignment with the actions actually sampled. [@slime-agent-contract]

The current verl `AgentLoopOutput` similarly carries `prompt_ids`, `response_ids`, `response_mask`, and optional `response_logprobs`. Its `as_dict` maps the latter into `rollout_log_probs`. The inspected base `run` contract returns one `AgentLoopOutput`; continuous-token merge helpers align masks and log-probabilities as turns are added. “Continuous Token” here is a token-boundary construction mechanism, not continuous-vector latent reasoning. A custom fan-out or compaction pipeline must explicitly check how it becomes grouped learner data; an older overview's discussion of future multi-output support is not a reliable current compatibility verdict. [@verl-agent-contract]

Masking a tool observation removes its direct policy-gradient contribution. The observation still affects subsequent model actions. Similarly, masking an old partial-rollout prefix does not make the rest of the trajectory fully on-policy: later actions still condition on that prefix.

## There are three policies before there is a correction ratio {#policy-mismatch}

At a sampled history, distinguish:

- **q:** the behavior distribution that actually produced the action, including the relevant serving/sampling semantics;
- **p₀:** the frozen learner-side policy chosen as the proximal anchor;
- **pθ:** the policy being optimized now.

Ignoring clipping and treating these as probabilities of the same token at the same history:

$$
r_t=\frac{p_\theta(y_t\mid h_t)}{p_0(y_t\mid h_t)},\qquad
\rho_t=\frac{p_0(y_t\mid h_t)}{q_t(y_t\mid h_t)},\qquad
r_t\rho_t=\frac{p_\theta(y_t\mid h_t)}{q_t(y_t\mid h_t)}.
$$

The first ratio controls the learner update relative to its anchor; the second addresses behavior mismatch. **Same-version train/serve numerical differences and old-version sampling are different sources of mismatch.** MoE routing replay can reproduce selected expert IDs without reproducing every floating-point operation. The KL reference model, when present, is another role and must not be confused with the proximal anchor. [@slime-policy-mismatch] [@verl-rollout-correction]

This algebra has conditions. A server may expose log-probabilities before temperature or top-p processing; those are not automatically the actual sampling probabilities. Top-p can remove support. Verify the engine's contract and what the chosen objective assumes. Tokenwise ratios evaluated on observed prefixes do not, by themselves, correct the distribution of entire prefixes. Clipping and rejection introduce further bias/variance tradeoffs.

The exact implementation also matters. In the inspected slime loss helpers, vanilla TIS clamps the correction weight. IcePop instead makes the weight zero outside its interval and retains the ratio inside. Both return the original masks in these helpers; zeroing a contribution is not necessarily removing it from the loss denominator. Custom rejection hooks can alter masks, and the surrounding reducer has explicit normalization handling. A similarly named clipping threshold can therefore produce a different estimator. [@slime-policy-loss] [@slime-importance-weights]

A saved batch allows direct checks of token IDs, action masks, log-probability deltas, ratio tails, clipping/rejection fractions, and the loss denominator. These expose estimator changes that may not be apparent from an aggregate reward curve.

## Old-policy snapshot and restore costs {#old-policy-cost}

verl's decoupled path recomputes learner-side old log-probabilities. Its bypass path directly uses recorded rollout log-probabilities as `old_log_probs`. Bypass saves the extra forward pass, but changes the anchor to the behavior policy; it is not an identical objective with a redundant operation removed. [@verl-trainer-base]

The separate-async implementation makes the storage cost unusually concrete. For **N = `parameter_sync_step` > 1**, the first mini-batch saves p₀ to CPU. Each later mini-batch saves the current learner weights, restores p₀, computes old log-probabilities, then restores the current weights. For N = 4, the controller issues **four image-save calls and six restore calls per publication cycle**. These are API-level counts, not measured copy times; tensor layout and backend implementation determine the actual traffic. N = 1 explicitly skips the unused snapshot, and bypass avoids this snapshot path. [@verl-separate-trainer]

The enforced batch relation in this mode is:

$$
\texttt{train\_batch\_size}
=\texttt{parameter\_sync\_step}\times\texttt{ppo\_mini\_batch\_size}.
$$

Increasing the sync interval N amortizes publication costs, but also changes lag, the batch-size relation, and the number of old-policy restores. Once the CPU link or host memory dominates, extra GPU compute has little to do. Choosing N requires separate timings for old-logprob forward, snapshot/restore, actor update, and publication.

## Policy-lag control is also a data-selection policy {#staleness}

Partial continuation can combine actions from several policy versions. With a boundary after token k:

$$
q(y\mid x)=\prod_{t\le k}q_{v_0}(y_t\mid h_t)
\prod_{t>k}q_{v_1}(y_t\mid h_t).
$$

The original per-action probabilities remain relevant. Re-labeling the whole response with its final version loses provenance. Rebuilding KV for a saved prefix also has a cost; retaining prefix tokens does not imply retaining valid KV under changed weights. [@slime-scheduling] [@verl-v1-async]

A subtle verl implementation detail: the async replay buffer records the prompt tag's `global_steps`. Its `drop` gate checks **current step − prompt step + 1 > threshold** for terminal groups. Its `wait` gate blocks consumption when an in-flight prompt reaches the threshold. This prompt-step age is not interchangeable with diagnostics about the newest/oldest token weight versions within a trajectory, nor with elapsed seconds. `null` disables this version-control gate. [@verl-replay-buffer]

Stale, dynamically filtered, and failed groups are combined for eviction; async refill replaces the number of removed groups. This preserves the requested count, not necessarily the task distribution. As an analytical consequence,

$$
P(x\mid\mathrm{retained})\propto P(x)\,P(\mathrm{retained}\mid x).
$$

One possible selection bias is toward easier coding tasks when difficult tasks call slower tools and expire more often. Balanced prompt categories would not rule this out: reward and length filters can change the trajectory distribution within a category. Group-aware collection preserves the comparison unit, but the retention policy still selects the training population.

Log admission, completion, filtering, and consumption by task type, length, tool latency, and reward. Compare the retained population with the offered workload. `wait` trades fewer age-based drops for learner stalls; `drop` spends generated work and can change coverage. Neither is a universal default for every agent environment.

## Compare the same fleet before claiming overlap savings {#fixed-fleet}

With fixed phase allocations, an ideal pipeline changes a serial R + T into a steady-state max(R, T). But a colocated baseline may let **both phases use the entire fleet**, while the pipeline gives each phase only a fraction. Its R and T must be remeasured.

The following small model compares overlap at a fixed GPU count. Let G GPUs take R₀ seconds for rollout and T₀ seconds for learning, per retained batch. Allocate g to rollout and G − g to learning, with scaling exponent β and an additional discarded-group fraction d in split mode:

$$
R(g)=\frac{R_0(G/g)^\beta}{1-d},\qquad
T(G-g)=T_0\left(\frac{G}{G-g}\right)^\beta.
$$

Then, under deliberately simplified additive overheads,

$$
C_{\mathrm{colocate}}=R_0+T_0+H_c,\qquad
C_{\mathrm{split}}=\max(R(g),T(G-g))+H_s.
$$

The first split batch takes R + T + Hs in this model; the max describes subsequent pipeline cadence. It assumes enough buffering and tolerable lag. It omits topology changes, replica minimums, reward bottlenecks, memory feasibility, and correlation between discard probability and generation cost. Actual measurements must replace the scaling curves.

{{widget:rl-fleet}}

With 64 GPUs, R₀ = 120 s, T₀ = 60 s, β = 1, and no overhead or rejection, the continuous optimal split is **42⅔ rollout GPUs and 21⅓ learner GPUs**. Both phases then take 180 s—the same as full-fleet serial execution. Under this linear scaling assumption, overlap does not increase the total compute capacity of a fixed fleet. With eight-GPU allocation groups, 40/24 gives a 192 s bottleneck even before overhead.

Real async gains can still be substantial. Smaller pools may scale more efficiently; a persistent producer can hide variable tool latency and reduce batch-tail waste; partial generation can preserve work; sharing can incur expensive offload/reload. Conversely, split pools duplicate resident model state and can reduce batch capacity. The case for async comes from the measured inefficiencies it removes, after accounting for its own costs.

## Allocate rollout GPUs by usable groups, then check learning quality {#allocation}

For an initial split estimate, measure **retained complete groups per second** on rollout and consumed groups per second on the learner. Balance these rates at the intended lag budget. Raw tokens/s can increase because responses become longer, even when useful training progress slows.

If one retained batch needs B groups, rollout capacity is uR groups/s, and learner time is T, the simplest bottleneck check is B/uR versus T. The retained rate must include tool failures, reward execution, dynamic filtering, and age-based rejection. Group size and slow siblings matter: eight independently fast sample slots do not guarantee one fast group of eight.

Start with placement that fits actor/optimizer/activation state, rollout weights/KV, and any critic, reference, or learned reward model. In verl's checked separate-async path, a learned reward model requires its own resource pool; non-network weight transports such as `naive` and `vllm_ipc` are rejected for this mode. “The sum of GPU counts fits” is not a topology or memory proof. [@verl-separate-trainer]

Then sweep valid parallelism groups at constant **total allocated GPUs**. Include idle GPUs in GPU-hours. Inspect queue depth and policy age as well as rate balance. An always-full queue can be evidence of excessive production and stale experience, rather than a healthy pipeline.

Dynamic borrowing is attractive when imbalance changes over time. verl's switcher tries to lend idle learner GPUs to rollout when the expected waiting time justifies the transition. Evaluate its weight load, request abort, cache reset, and switch-back overhead against the amount of useful rollout work recovered. Better balance should precede more elaborate switching. [@verl-v1-async]

## Publishing weights is a consistency protocol {#weight-publication}

A learner's optimizer step and a serving engine's visible model version are different events. Between them lie tensor conversion, sharding redistribution, transfer, loading, and coordination with in-flight generation.

slime's distributed updater increments a weight version, pauses engines, optionally flushes caches, sends weights, performs applicable quantization processing, and resumes generation with barriers. The pause mode differs when flushing versus retaining state. Cache retention is a configured tradeoff; one should not silently assume every continuation sees KV recomputed with fresh weights. Behavior provenance can depend on cache history as well as a version label. [@slime-weight-publication]

The optional delta-weight path is also more specific than “send fewer bytes.” Its guide describes a disk-based path with shared storage, host-local checkpoints, and a patched `/pull_weights` endpoint. A full checkpoint seeds the chain, including after recovery; ordered deltas reconstruct and verify the target before reload. XOR patches need the correct base and exactly-once application. Overwrite patches are idempotent at the patch-operation level, but the enclosing version protocol still matters. [@slime-delta-weights]

The useful comparison is:

$$
T_{\mathrm{full\ transfer}}\quad\text{versus}\quad
T_{\mathrm{snapshot+diff+encode}}+T_{\mathrm{delta\ transfer}}
+T_{\mathrm{decode+reconstruct+verify}}.
$$

Include the reload and synchronization costs required by each path. Sending only changed bytes can help on a slow link, but may not shorten the critical path when CPU processing or reload dominates. Fewer transmitted bytes do not establish a shorter publication pause.

## Recovery needs a durable training boundary {#recovery}

Finishing an optimizer step in memory is not the same as committing model, optimizer, data cursor, and replay state together.

slime's recovery guide distinguishes replacing training workers while retaining serving actors from losing the Ray cluster. Retained-serving recovery requires the Ray cluster to survive; it does not automatically resubmit a failed trainer job. Durable rollout data or debug dumps support replay, and topology changes can alter RNG behavior. [@slime-recovery-guide]

The straw checkpoint path waits for model writes and rollout state, then publishes an immutable joint commit marker. The recovery manager retains raw/converted batches until a durable checkpoint permits their release. Training completed after the last committed boundary may need to run again. Queue capacity released at runtime does not prove that replay data can be discarded safely. [@slime-joint-checkpoint] [@slime-training-recovery]

verl V1, when its installed TransferQueue supports checkpointing, saves queue state alongside model and dataloader state. The restore path retains finished groups and reissues pending/running prompts from their saved inputs, clearing those prompts' old trajectories. That is different from continuing every interrupted external environment at the exact previous instruction. [@verl-trainer-base]

Recovery is where the agent environment becomes hard to abstract away. Saved token text cannot undo a tool's side effect or reconstruct an arbitrary sandbox. Recovery needs a retry identity, an environment reset or snapshot policy, and a definition of which tool requests can be repeated safely. The ability to resume a live partial rollout says little about these process-death cases.

## verl’s reported timings and comparison conditions {#reported-results}

The V1 async guide publishes two sets of **project-reported results**. Its first comparison uses the same four-node budget for 150 steps, Qwen3.5-35B-A3B, Megatron TP2/PP2/CP2/EP4, vLLM TP4, DAPO-Math-17k, 2,048 prompt and 32,768 response limits, batch 64, mini-batch 16, sync interval 4, and **decoupled PPO enabled**. [@verl-v1-async]

| Mode | Resources in the reported experiment | 150-step time | Aggregate tokens/s | Mean response length |
| --- | --- | --- | --- | --- |
| sync | 4 hybrid nodes | 22.79 h | 12,053 | 12,720 |
| colocate_async | 4 hybrid nodes | 14.72 h | 18,852 | 12,854 |
| separate_async | 2 hybrid + 2 standalone nodes | 14.10 h | 18,829 | 12,288 |

The table supports a substantial improvement for those runs. Response lengths differ, and equal steps do not imply equal generated tokens or equal held-out quality. The text accompanying this first experiment does not identify a GPU model/count; importing H100 hardware from the next experiment would invent a condition.

The second experiment explicitly uses **3 × 8 H100**, with two trainer/hybrid nodes and one standalone rollout node, EP8, **decoupled PPO disabled**, and the first 100 steps. Switching reduces reported time from **13.15 h to 11.79 h**; mean rewards are **0.7755 and 0.7762**, respectively. That is a different experiment, not an additional multiplicative speedup to apply to the first table.

Neither table compares slime with verl. They also do not replace repeated runs, time-to-held-out-target measurements, or a failure-recovery test. Validation timing in this scheduler shares rollout capacity with unfinished training trajectories, so it includes contention rather than isolated evaluation generation.

## Choosing for the existing stack and integration cost {#selection}

| Situation | A reasonable starting point | What could reverse the choice |
| --- | --- | --- |
| Existing Megatron + SGLang stack; substantial custom rollout logic | Prototype the complete path in slime | Model conversion, adapter replication, or the required continuation/recovery path becomes expensive |
| Need to compare training backends or retain a vLLM serving investment | Prototype the exact combination in verl | The desired engine/model/async combination lacks a verified export, memory, or recovery path |
| Tight memory budget, short and predictable rollouts | Establish a colocated synchronous baseline in either system | Offload/switch costs or long tails dominate, making partial or separate scheduling worthwhile |
| Tool-heavy tasks with variable latency | Evaluate persistent producers, grouping, partial continuation, and then overlap | Stale filtering changes coverage; tool retries and environment resets cost more than the saved GPU time |
| Long expensive runs with meaningful failure probability | Inspect durable queue/model boundaries before tuning peak throughput | Recovery replays too much work or cannot reproduce the environment contract |

A useful first step is to run one batch and list the remaining integration work. A common interface helps when backends need to change; direct integration can be easier to maintain for a team familiar with Megatron–SGLang. Estimate the changes needed for model export, trajectory reduction, and recovery separately, since these often determine the actual integration cost.

## Designing the comparison {#experiment}

1. **Pin the executable stack.** Record both repository commits, engine and Megatron versions, model/tokenizer revision, precision, topology, objective, group size, sampling parameters, tools, and reward implementation. Keep a reproducible launch configuration for each supported combination.
2. **Validate one saved batch.** Inspect original action IDs, masks, version provenance, log-probability semantics, segment/group reduction, and reference-policy roles. Compare train/serve distributions with weights held fixed before attributing every discrepancy to policy lag.
3. **Establish a learning baseline.** Use the same starting checkpoint, prompt distribution, data order/seeds where feasible, and held-out verifier. Run synchronous training first. Separate an intended algorithm change from an intended scheduler change.
4. **Sweep the same total fleet.** Measure full-pool phase times, then valid rollout/learner splits, partial rollout, and optional borrowing. Keep batch semantics explicit when changing the sync interval. Include host transfers, reward workers, publication, checkpointing, warmup, and validation.
5. **Audit the accepted data.** Record offered/completed/retained groups, model-action tokens, retries, discarded compute, task coverage, queue age, per-token version spans, ratio tails, and correction-weight effective sample size. The last is a weight-degeneracy diagnostic, not a count of independent successful tasks.
6. **Measure learning and failure cost.** Plot held-out quality against wall time and allocated GPU-hours over multiple seeds. Interrupt a producer, learner, and queue owner in a controlled environment; check the restored cursor, retained groups, committed optimizer state, and repeated tool effects.

The end-to-end comparison is held-out quality against total GPU-hours, including recovery. Export memory, trajectory reduction, retention of difficult tasks, and checkpoint replay costs can each affect that curve. Tracing a batch through these stages helps attribute a difference to the framework component that produced it.
