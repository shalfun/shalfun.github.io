{
  "slug": "latent-reasoning",
  "lang": "en",
  "number": 16,
  "date": "2024-12-09",
  "title": "Latent Reasoning: Supervision, Recurrent Updates, and Inference Cost",
  "description": "Coconut, CODI, Soft Thinking, and recurrent depth carry intermediate computation differently. A comparison of their supervision, gradient flow, stopping criteria, and inference cost.",
  "category": "Reasoning",
  "kicker": "Representation, supervision, depth",
  "tags": [
    "Latent reasoning",
    "Continuous CoT",
    "Coconut",
    "CODI",
    "Soft Thinking",
    "Looped Transformer",
    "Huginn",
    "Ouro",
    "Know-how",
    "隐式推理"
  ],
  "thesis": "Latent reasoning changes the interface that carries intermediate computation. A useful representation must be learnable, stable under repeated use, and worth its serial cost. Fewer visible tokens and a decodable hidden state establish none of those conditions on their own.",
  "visual_alt": "Three reasoning paths: discrete tokens, continuous state feedback, and repeated shared layers, each with its own computation and state.",
  "updated": "2026-12-04",
  "date_event": "Coconut paper",
  "date_source": "coconut"
}

---

Latent reasoning covers several feedback mechanisms: passing a hidden vector to the next position, feeding back a mixture of token embeddings, or applying shared layers repeatedly. A textual scratchpad hidden by the interface still uses discrete tokens and belongs to a different category.

Coconut, CODI, Soft Thinking, and recurrent-depth models provide concrete ways to examine supervision of the feedback path, stability under repeated updates, and the cost of serial computation. The [Looped Transformers essay](looped-transformers.html) takes the recurrent-depth cost calculation further.

## Types of latent reasoning {#map}

| Family | What passes between reasoning steps | What adds computation | Main constraint |
| --- | --- | --- | --- |
| Hidden textual reasoning | Discrete token IDs, even when the text is not displayed | Autoregressive token generation | Text length, sampling, and growing KV |
| Continuous sequence reasoning | A hidden vector or a mixture of vocabulary embeddings | Additional, causally dependent sequence positions | Training the feedback interface; sequential execution |
| Recurrent depth | A hidden state revisited by shared layers | More layer executions at a sequence position | Stability, state per recurrence, and depth scheduling |
| Internalized CoT / extra workspace | Reasoning learned into ordinary states, or fixed pause/filler positions | Sometimes extra workspace, sometimes no extra inference step | Whether the learned algorithm generalizes beyond the training distribution |

Quiet-STaR learns **discrete rationales** that help predict subsequent text, using parallelized rationale sampling, a mixing head, and REINFORCE. Its “internal thoughts” are not continuous-vector feedback. Pause-token work instead adds learned workspace tokens during training; simply inserting a pause into a model that was never trained to use it is a different experiment. [@quiet-star] [@pause-tokens]

These mechanisms can be combined: a looped model can emit explicit CoT, and continuous thoughts could run through a recurrent core. Comparing their steps requires accounting for the operations and state dependencies each step executes.

## Coconut: hidden-state feedback and curriculum {#coconut}

In ordinary autoregressive reasoning, the last hidden state becomes vocabulary logits, a token is selected, and its embedding becomes the next input. Coconut removes that discrete interface during a designated latent interval:

$$
z_{t+1}=h_{\theta}(x,z_{1:t}),\qquad e_{t+1}=z_{t+1}.
$$

This is schematic: the base model, positions, attention mask, and cache still define the actual transition. The final hidden state has passed through the model's final normalization. It is not an arbitrary vector sampled from “semantic space.”

Training uses a staged **curriculum**. Begin with explicit CoT supervision. In later stages, replace initial reasoning steps with continuous thoughts, and apply cross-entropy to the remaining textual continuation and answer. Mask the question and latent positions. The objective encourages a latent state useful for the future; it does not require a literal compression of each removed sentence. The paper also resets optimizer state between stages—part of that recipe, not a universal optimizer rule. [@coconut]

The reported comparisons depend on the model and dataset. In the GPT-2-based Table 1, Coconut reaches **34.1% on GSM8K**, versus **42.9% for explicit CoT** and **16.5% for no-CoT**. On ProsQA, it reaches **97.0% versus 77.5% for CoT**, but iCoT reaches **98.2%**. Removing the curriculum gives **14.4% on GSM8K**. These comparisons support latent computation and training guidance; they do not establish universal superiority to textual reasoning.

ProsQA’s graph structure makes the search interpretation inspectable. Coconut’s probes suggest that alternatives can remain available before commitment. Extending this explanation to a new task requires testing whether the same mechanism persists; the probes do not establish breadth-first search over arbitrary programs.

## CODI: hidden-state alignment at the answer boundary {#codi}

CODI supplies supervision for latent states without assigning each thought a target token. One shared model performs an explicit teacher task and a latent student task. The student learns answer prediction; the teacher learns CoT; an additional loss aligns their hidden states at an answer-boundary token. Teacher features are stop-gradient targets. The paper uses layerwise normalization of the alignment loss and an MLP with layer normalization on the feedback path. [@codi]

A schematic objective is:

$$
\mathcal L=\alpha\mathcal L_{\mathrm{teacher}}
+\beta\mathcal L_{\mathrm{answer}}
+\gamma\sum_{\ell}\left\|
\operatorname{sg}(\bar h_{\mathrm{teacher}}^\ell)
-\bar h_{\mathrm{student}}^\ell
\right\|_1.
$$

Two implementation details need attention. First, alignment occurs at corresponding functional boundaries, not arbitrary equal sequence indices: teacher and student prefixes have different lengths. Second, the paper removes the final CoT step that directly supplies the answer, reducing a shortcut in the teacher representation. Otherwise, the student may learn to copy an answer from the teacher representation without learning the required reasoning.

CODI reports near-explicit-CoT accuracy on GSM8K at GPT-2 scale, with a different outcome at Llama-1B scale. Its reported **2.7× and 5.9×** inference speedups concern compact and verbose CoT datasets, respectively, measured at **batch one on an A100**. These are more informative than token-compression ratios alone, but remain specific experiments. Its OOD table also shows Llama-1B CODI below explicit CoT on SVAMP, GSM-Hard, and MultiArith.

CODI’s training recipe specifies what the answer needs from the latent prefix and supervises that interface. Simply removing the rationale and keeping answer loss asks the model to discover much more of the representation on its own.

## Soft Thinking: embedding mixtures and top-1 dominance {#soft}

Soft Thinking uses another feedback path:

$$
p_t=\operatorname{softmax}(W h_t/\tau),\qquad
e_{t+1}=\sum_{v\in V}p_t(v)E_v.
$$

It retains the vocabulary projection and creates an embedding mixture instead of choosing one token. This constrains feedback to the convex hull of token embeddings, unlike unrestricted hidden-state feedback. The original method is training-free and adds a “Cold Stop” mechanism to limit degeneration; its own discussion recognizes that mixed embeddings create an inference distribution shift. [@soft-thinking]

The claim that a mixture preserves multiple meanings needs a second argument: does the next nonlinear computation actually preserve and use those alternatives? Generally,

$$
f\!\left(\sum_v p_vE_v\right)\ne \sum_v p_v f(E_v).
$$

Nor is the embedding map generally an invertible encoding of an entire vocabulary distribution. A compact vector is not an explicit collection of independently evolving branches.

The follow-up *LLMs are Single-threaded Reasoners* finds top-one dominance in its tested Soft Thinking settings. It compares soft-input predictions with predictions from the top-one and top-two tokens, and introduces controlled stochasticity to counter a greedy feedback effect. This challenges automatic “parallel search” explanations; it does not invalidate all forms of trained latent reasoning. [@soft-single-thread]

DLaR, a November 2026 preprint, takes stochastic exploration further by adapting perturbation strength across latent steps and training progress in a GRPO-based setup. Its reported evaluations are on small Llama/Qwen backbones and mathematical tasks. This requires distinguishing **representational breadth from exploration diversity**. [@dlar-2026]

Adding RL requires an explicit definition of the stochastic policy. If the state update is deterministic, the LM head’s categorical probability cannot be treated as the vector’s sampling probability. The noise distribution, reparameterization, rollout probability, and importance ratio need to describe the executed path. This is a substantive change to a token-level GRPO implementation, not just a new input type.

## Stability and stopping in recurrent updates {#loops}

Recurrent-depth models reuse a core:

$$
h^{r+1}=g_\theta(h^r,x),\qquad y=f_{\mathrm{out}}(h^R).
$$

Huginn and Ouro make this route concrete. Unlike Coconut-style sequence expansion, depth recurrence can spend more computation without appending one new sequence position per thought. It can still require recurrence-specific historical state. Unique parameters, executed depth, and cache size must be counted separately. [@recurrent-depth-2025] [@ouro-2025]

The two approaches also impose different training costs. Standard teacher-forced CoT can process known target tokens in parallel. Coconut must generate each latent input from an earlier forward computation, introducing sequential work during training. A looped core serializes repeated layer applications and needs a backpropagation policy across them. Neither avoids differentiation cost by hiding the intermediate result.

More steps can make an answer worse. *Rethinking Fixed-Horizon Latent Reasoning* studies Coconut, CODI, and SIM-CoT on GPT-2/Llama-1B arithmetic tasks. It distinguishes a retrospective oracle stopping point from a deployable predictor trained to estimate remaining progress. “Without retraining the LLM” still includes fitting an auxiliary estimator from labeled trajectories and a reference distribution. Latent-step reductions are not automatically end-to-end latency reductions. [@fixed-horizon-2026]

*Rectifying Latent Dynamics inside Looped Transformers* studies initial overshoot and later drift in Ouro and LoopVL. It adds depth modulation, a residual rectifier, and update clipping while freezing the base model. Its experiments use particular small looped backbones and adapters; they suggest diagnostics, rather than a guarantee that arbitrary depth extrapolation becomes safe. [@rectified-loop-2026]

Stopping diagnostics can plot accuracy against depth alongside state and update norms, separating the trained range from extrapolation beyond it. A small update could mean useful convergence, a dead representation, or a stable wrong answer. The norm alone cannot choose among them.

## Feedback, masking, and gradient flow {#implementation}

The official Coconut snapshot implements this feedback directly. Its forward path computes latent positions incrementally, feeds the preceding last-layer hidden state back, and manages cache offsets. It avoids an in-place modification that would interfere with autograd. Its provided `generate` path supports batch size one, and subsequent answer generation recomputes the accumulated embedding prefix. That code is a research reference, not evidence for optimized continuous batching. [@coconut-code]

The dataset code and model wrapper jointly define the training behavior. Step replacement, latent markers, variable-length alignment, and label masks determine what receives supervision. A wrapper copied without those conventions can look like Coconut while training a different objective. [@coconut-data]

| Decision | Practical starting point | Failure to look for |
| --- | --- | --- |
| Initialization | Start from a working explicit-CoT baseline; preserve its data and answer format | Latent failure caused by a weak teacher or inconsistent targets |
| Feedback interface | Match hidden width, normalization, dtype, positions, and the trained projection | State-norm drift, repeated-vector collapse, embedding mismatch |
| Gradient path | Verify gradients reach early latent steps; document full versus truncated unrolling | Accidental `detach` silently changes the learning problem |
| Supervision | Mask latent placeholders; align teacher/student answer boundaries | Cross-entropy on meaningless latent IDs; answer leakage |
| Cache | Test incremental execution against a full-prefix reference with identical masks | Off-by-one positions, detached training caches, invalid shared KV |
| Budget | Train and validate several latent lengths; then calibrate a stopping policy | Untrained depth extrapolation; post-hoc oracle selection |
| Batching | Bucket latent lengths and measure padding, compaction, and stragglers | A batch-one gain disappearing at realistic concurrency |

An implementation sketch makes the causal dependency explicit:

    state, cache = prefill(question_and_begin_marker)
    for step in range(trained_latent_budget):
        embedding = feedback_adapter(state)
        state, cache = forward_one_position(embedding, cache)
    answer = decode_after_end_marker(state, cache)

This sketch only shows inference. Training also requires the answer loss and a defined gradient path through the unroll, including any truncation and cache operations. Gradient checkpointing trades recomputation for lower memory use.

If a server only accepts token IDs, it needs an explicit latent execution path, state storage, and scheduling support. A client-side prompt cannot reproduce hidden-state feedback. Persist model version and latent format when checkpointing; vectors from changed weights are not automatically compatible.

## Total cost of prefill, latent steps, and answer generation {#cost}

A rough decomposition of total latency is:

$$
T=T_{\mathrm{prefill}}+K\,t_{\mathrm{latent}}
+A\,t_{\mathrm{answer}}+T_{\mathrm{control}}.
$$

Real step times change with context, batch, and recurrence; the equation is an accounting aid. The baseline also pays prefill, explicit reasoning tokens, answer tokens, and its own overhead. Coconut-style latent positions generally still add KV entries. Soft Thinking still evaluates the vocabulary head and a weighted embedding. A looped step can cost several layer passes.

{{widget:latent-cost}}

The static example uses a 200 ms prefill, 100 explicit reasoning steps at 10 ms each, and 20 answer tokens. Replacing them with 20 latent steps at 15 ms each plus 20 ms control overhead gives **1,400 ms versus 720 ms**, or **1.94×**. Increasing latent cost to 60 ms gives **1,620 ms**, making it slower despite fewer intermediate positions. These are arithmetic assumptions, not timings from a real model.

The relevant comparison is **quality at a latency or GPU-second budget**, together with peak memory and tail latency. Changing latent-step cost reverses the result in this toy example, so visible answer length is insufficient to estimate the saving.

## A controlled comparison {#experiment}

1. **Keep a strong baseline.** Use the same base model, task split, answer verifier, and training-data provenance for direct answer, explicit CoT, pause tokens, and the latent candidate. Record both training FLOPs and elapsed GPU-hours.
2. **Begin with supervised compression.** Try a Coconut curriculum or CODI-style boundary distillation before adding RL. Sweep a small set of trained latent budgets and several seeds. Preserve each ablation's total optimization budget.
3. **Test causal use of the state.** Zero, shuffle, or replace latent states; control for changed scale and distribution. Intervene on an intermediate quantity with a known counterfactual answer. A readable probe is evidence of information, not evidence that the policy used it.
4. **Separate interpolation from generalization.** Hold out problem templates, numbers, graph structure, reasoning depth, and domains. Test corrections and tool observations that arrive after an initial hypothesis.
5. **Measure serving under the intended regime.** Include cache growth, feedback kernels, stopping overhead, batching, and answer decoding. Compare at fixed quality and fixed device budget; report the frontier when neither model dominates.

Calibrated Latent Reader provides a recent example of inexpensive, task-conditioned state readout. Its candidate-based prediction and conformal calibration are useful for specified targets under exchangeability assumptions. They cannot reconstruct the model’s full reasoning algorithm, and a verbalizer can add information from its own prior. [@latent-reader-2026]

A practical design can assign a specific function to the latent state while retaining explicit interfaces for tools, evidence, and handoffs. Training ablations then test whether the state performs that function; serving measurements determine whether the continuous steps improve the quality–cost tradeoff.

The next two notes connect this argument to [sparse attention and state cost](sparse-attention-cost.html), then to [allocating a GPU fleet between serving and training](gpu-budget.html).
