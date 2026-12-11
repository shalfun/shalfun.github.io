{
  "slug": "model-architecture",
  "lang": "en",
  "number": 6,
  "date": "2026-05-16",
  "title": "LLM Architectures: MoE, Attention, and Persistent State",
  "description": "MoE, MLA, recurrent depth, and hybrid attention move costs between weights, compute, KV cache, and communication. Parameter count hides most of those choices.",
  "category": "Architecture",
  "kicker": "Architecture and cost",
  "tags": [
    "Architecture",
    "MoE",
    "Attention",
    "OpenAI",
    "Anthropic",
    "Gemini",
    "Meta Muse",
    "Kimi",
    "DeepSeek",
    "GLM",
    "MiniMax",
    "ERNIE"
  ],
  "thesis": "The important architectural question is where expensive state lives, how often it moves, and which information a cheap selector can prevent the rest of the model from seeing. Parameter count alone answers none of these questions.",
  "visual_alt": "Four model resource costs: weights, computation, historical state, and communication.",
  "updated": "2026-12-04",
  "date_event": "Architecture survey on KV sharing, mHC, and compressed attention",
  "date_source": "raschka-architecture-2026"
}

---

Comparing dense, MoE, and hybrid models requires separating resident weights, active computation, KV state, and communication. Their relative costs depend on context length, batching, and hardware topology.

These architectures often combine MoE, KV compression, sparse attention, and computation reuse. Each reduces a different cost: active parameters, cache storage, history access, or repeated work. Each can also lose information. If a sparse selector misses a crucial token, more computation in later layers may not recover it.

The comparison below covers OpenAI, Anthropic, Gemini, Meta’s Muse, Kimi, DeepSeek, GLM, MiniMax, and ERNIE. The public reports are uneven: some expose modules and layouts, while others mainly establish capabilities. Those disclosure gaps limit which architectural comparisons can be made.

## Weights, computation, KV cache, and communication {#four-accounts}

| Resource | Main costs | Common omissions |
| --- | --- | --- |
| Resident weights | All weights that must be available, plus representation overhead | Few active experts can still require many devices |
| Active computation | Expert MLPs, attention, routing and other operations for this token | Active parameters omit some context-dependent work |
| Persistent state | KV caches, recurrent state, media embeddings and runtime buffers | A long window is multiplied by concurrency |
| Communication | Moving activations, expert dispatch, reductions and cache transfers | Fewer FLOPs can expose a network bottleneck |

For a toy comparison, store a 200B-total/20B-active MoE and a 70B dense model in two-byte weights. Their raw weight storage is about 400 GB versus 140 GB. Their parameter-multiply work per token is roughly proportional to 20B versus 70B before attention and other overhead. The first comparison favors the dense model; the second favors the MoE. Neither is a complete latency prediction.

{{widget:architecture}}

A rough serving guide is to compare compute time, HBM traffic time and interconnect time:

$$
T_{\mathrm{step}}\approx\max\left(\frac{F}{C},\frac{D_{\mathrm{HBM}}}{B_{\mathrm{HBM}}},\frac{D_{\mathrm{net}}}{B_{\mathrm{net}}}\right)+T_{\mathrm{unhidden}}.
$$

This optimistic model assumes substantial overlap. `F` is work, `C` achieved compute rate, `D` bytes moved, `B` achieved bandwidth, and the final term covers overhead that is not hidden. Dependencies, load imbalance and queueing can make reality much worse. A vendor's peak FLOPs should not be inserted as if they were the achieved rate of an irregular workload.

Evaluating an architecture proposal requires identifying the dominant term in this budget and the information it gives up to reduce that term.

## Compute and communication bottlenecks in MoE {#moe}

Sparse experts allow a model to carry more capacity than it executes on one token. DeepSeek-V3's report describes routing and load-balancing choices alongside numerical and training infrastructure, illustrating why an MoE is more than a collection of smaller MLPs. Which expert is active affects both learning and dispatch. [@deepseek-v3]

A router that sends too much traffic to a few experts can leave devices idle while others queue. Increasing expert parallelism can lower per-device weight residency while increasing communication. Batch size changes how efficiently each expert's work is grouped. Those are coupled decisions.

The vLLM implementation report for Muse Spark Open describes 816B total parameters, 42B active per token, latent projections around its experts, and a mix of local and global attention layers. Active parameters mainly affect computation, total parameters determine weight storage, and the attention pattern affects KV cache. These details apply to **Spark Open**; whether closed Muse variants use the same design is undisclosed. [@vllm-muse-2026]

An MoE result therefore needs to specify its parallelism plan. Experts spread across a slow interconnect can be expensive even when few parameters activate. A denser model with fewer synchronization points may win at the intended batch size. The deployment is part of the comparison.

## What efficient attention saves and what it can lose {#attention}

Efficient attention covers several optimizations with different effects on computation and storage.

| Mechanism | What becomes cheaper | What needs checking |
| --- | --- | --- |
| Shared KV heads or latent KV | Stored state per token | Which distinctions the compressed representation retains |
| Sliding windows plus global layers | Access to distant history in many layers | Where long-range information can enter the computation |
| Recurrent or linear-attention state | Maintaining a bounded summary of history | Whether a later query needs a detail already overwritten |
| Sparse token/block selection | Expensive attention over all stored history | Whether the selector finds the decisive evidence |
| Hierarchical compression | Storing and consulting distant history | Whether coarse summaries preserve the relevant granularity |

DeepSeek-V2's MLA compresses the per-token attention state. V3.2's DSA changes which history receives expensive attention. V4 adds compressed attention designs. These are not three names for the same optimization: a compressed state can still be searched densely; sparse access can still depend on a substantial cache. [@deepseek-v2] [@deepseek32] [@deepseek-v4]

Kimi K3's hybrid attention and MiniMax's Lightning Attention lineage combine cheap state propagation with more expressive access at selected layers. MiniMax Sparse Attention explores block selection and kernel design. GLM-5 uses sparse attention in a system built for agentic engineering. The reports expose different operating choices, rather than a single universally best substitute for full attention. [@kimi3] [@minimax01] [@minimax-sparse] [@glm5]

A selector can impose a **recall ceiling** on downstream reasoning. Suppose an expensive reasoner would solve a task if it saw the correct block, but its retrieval or sparse selector misses that block 10% of the time. Improving the expensive reasoner cannot fix those misses without changing the access path. This is a thought experiment; real models can have redundant routes and distributed information. It suggests testing retrieval and downstream reasoning separately.

A useful stress test places a correction in an unremarkable sentence far from the original fact. Ask for a decision that must reverse because of the correction. Vary distance, repetition and compression. A model that retrieves salient names but loses the correction has passed the wrong test for a persistent agent.

## Public architecture details across nine model families {#families}

The following table highlights public mechanisms useful for this discussion. A row is a selected lineage, not a complete inventory or a “latest model” leaderboard.

| Family | Main reports and releases | Disclosed designs and remaining unknowns |
| --- | --- | --- |
| OpenAI | GPT-3 → GPT-4/4o → reasoning system cards; gpt-oss as a separate open branch | Product capabilities and evaluations evolve substantially. gpt-oss exposes MoE and attention details; these do not establish proprietary GPT internals. [@gpt4] [@gpt-oss] [@gpt6] |
| Anthropic | Constitutional AI; Claude system cards; agent engineering reports | Feedback, tool use and execution design are visible research axes. Complete current attention and optimizer recipes remain undisclosed in the cited cards. [@constitutional] [@claude-current] |
| Google / Gemini | Gemini → 1.5 → 2.5; later model cards | Native multimodality, sparse capacity, long context and reasoning effort can be studied through public reports. A model card's capability claim is not a full block diagram. [@gemini1] [@gemini15] [@gemini25] [@gemini3] |
| Meta / Muse | Llama lineage; Chameleon/Transfusion; Muse Spark Open and Muse product releases | Early fusion, alternative generation objectives and an open serving architecture are concrete. Muse here is Meta's frontier family; closed-product memory mechanisms remain unknown. [@meta-llama4] [@transfusion] [@muse-open] [@muse-wonder] |
| Kimi | k1.5 → K2 → K2.5 → K3 | RL budgets, large MoE training, visual agents and hybrid attention are distinct stages of the lineage. Coordinator behavior and attention design solve different problems. [@kimi15] [@kimi2] [@kimi25] [@kimi3] |
| DeepSeek | V2/V3 → V3.2/V4; R1 as a reasoning line | KV compression, routing, MTP, sparse access and post-training can be examined separately. R1-Zero alone does not describe the full R1 pipeline. [@deepseek-v3] [@deepseek-r1] [@deepseek-v4] |
| GLM / Z.ai | GLM → GLM-4.5 → GLM-5 | Objectives evolve toward agent/reasoning/coding workloads; the later report connects sparse attention with an agent-training system. [@glm] [@glm45] [@glm5] |
| MiniMax | MiniMax-01 → M1; Sparse Attention | Recurrent-style efficiency, long reasoning and selected global access illustrate different context-cost compromises. Maximum context is not a memory correctness guarantee. [@minimax01] [@minimax-m1] [@minimax-sparse] |
| ERNIE / Baidu | ERNIE 3.0 → 4.5 → 5.5 Flash Base; VHA, Multi-View MoE, ECHO | Knowledge objectives, staged multimodal sharing, head/routing efficiency and future-token supervision have separate mechanisms. A base-model report does not reveal a deployed assistant's entire training recipe. [@ernie3] [@ernie45] [@ernie55] [@ernie-vha] [@ernie-multi-router] [@ernie-echo] |

Some reports disclose capabilities and training stages without specifying the architecture. A closed model’s improvement does not identify how much came from architecture, data, or optimization. The internals of a related open release cannot be assumed to apply to the closed model.

## How training design affects inference {#co-design}

Multi-token prediction illustrates why architecture cannot be read from inference alone. DeepSeek-V3 uses future-token supervision during training and describes reusing the MTP module for speculation. ERNIE's ECHO explores shared recursive computation. A method can improve representations even when deployment does not activate its drafting path. Training benefit and serving acceleration require separate evidence. [@deepseek-v3] [@ernie-echo]

Numerical consistency between training and rollout also needs checking. Recent vLLM work measures and aligns log-probabilities produced by identical weights under the two execution paths. Kernel changes can affect both throughput and the probabilities used in training; the gains need to be compared at the same configuration. [@vllm-consistency-2026]

Multimodal serving placement also depends on the architecture. Encoder/prefill/decode separation lets serving resources follow an image-heavy or speech-heavy workload independently. A shared backbone does not force all stages onto one device, or make encoding free. [@vllm-epd-2026]

A resource-based comparison separates the effects of different architectural changes. Raschka's recent technical survey separates residual-path changes, compressed attention and active-parameter ratios; making it easier to compare their effects on computation, memory, and communication. [@raschka-architecture-2026]

## Comparing operating points {#prediction}

For long-running agents, relevant costs include **state storage, selective access, and state transfer**. Batch-one interaction, batched reasoning, and audiovisual streaming place different demands on these operations, so an architecture comparison needs explicit operating points.

Each design has costs. Better kernels keep extending the useful range of dense attention. Recurrence can discard decisive evidence, and routing can consume the time saved by sparse arithmetic. A better data or training recipe can also outweigh a modest systems advantage on the tasks that matter.

One comparison fixes the required quality and sweeps context length, concurrency, and topology. Weight residency, cache growth, communication, prefill, decode, and tail latency belong on the same worksheet as failures caused by moving or correcting evidence. In a training comparison, data and optimization budgets need to be as closely matched as practical.

Plot task quality against latency and GPU-hours, then inspect failed examples at each configuration. This helps identify the effects of compression, routing, and state transfer.

For worked examples, see [Sparse Attention and Cost](sparse-attention-cost.html) separates arithmetic, KV traffic and complete runtime; [GPU Fleet Planning](gpu-budget.html) turns serving demand and the remaining training window into conditional model-size bounds.
