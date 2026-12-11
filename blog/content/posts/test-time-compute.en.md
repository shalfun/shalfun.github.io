{
  "slug": "test-time-compute",
  "lang": "en",
  "number": 3,
  "date": "2024-08-06",
  "title": "Test-Time Compute: Search, Verification, and Budget Allocation",
  "description": "Eight attempts can contain a correct answer without returning it. The harder question is how to identify the answer worth returning.",
  "category": "Reasoning",
  "kicker": "Compute allocation",
  "tags": [
    "Test-time compute",
    "Reasoning",
    "Verification",
    "OpenAI",
    "Gemini",
    "Kimi",
    "DeepSeek",
    "Meta Muse"
  ],
  "thesis": "Additional inference compute can supply new evidence, explore different candidate solutions, or improve selection. Its benefit needs to be measured against the computation it adds; a longer reasoning trace alone does not establish improvement.",
  "visual_alt": "Serial draft, inspect, revise, and test steps are contrasted with parallel candidate paths feeding a selector.",
  "updated": "2026-12-04",
  "date_event": "Test-time compute scaling paper",
  "date_source": "test-compute"
}

---

Under independent sampling, a per-attempt success probability of 0.25 gives roughly a 90% chance of including a correct answer in eight attempts. This is an oracle selection bound. The accuracy of the returned answer also depends on the selector, which usually has no correctness label for a repository change or research report.

Test-time compute can be allocated to additional candidates, longer trajectories, or better verification and selection. The appropriate allocation depends on which of these stages limits task success.

## Depth, width, and new information {#three-directions}

There are at least three ways to spend inference budget:

| Direction | Operation | Expected benefit | Common failure |
| --- | --- | --- | --- |
| Serial depth | Inspect, revise, or extend one trajectory | Resolve dependencies; repair a discovered mistake | Repeating the same assumption at greater length |
| Parallel width | Generate multiple candidate trajectories | Explore different hypotheses or solutions | Correlated errors; an unreliable selector |
| External evidence | Search, execute code, inspect a file, call a tool | Obtain information absent from the current context | Bad sources, tool errors, irrelevant observations |

These can be combined. A coding agent might generate two designs, run a test on each, and revise the more promising one. The test can supply feedback absent during generation, such as a concrete failing case.

The compute-optimal scaling study finds that the best policy depends on problem difficulty and available budget. It does not establish that inference compute universally replaces a stronger pretrained model, especially on the hardest tasks. [@test-compute]

That boundary is intuitive. If the base policy rarely generates a necessary concept, repeatedly sampling the same policy may not uncover it efficiently. More attempts can exploit existing capability; they cannot be assumed to manufacture missing knowledge.

## The gap between pass@N and final accuracy {#selection-gap}

Assume independent, identically distributed candidates, each correct with probability `p`. An oracle that knows which answers are correct succeeds with probability:

$$
P_{\mathrm{oracle}}(N)=1-(1-p)^N.
$$

Let `q(N)` be the probability that the system selects a correct answer **conditional on at least one correct candidate existing**. If it returns one of those candidates, delivered success is:

$$
P_{\mathrm{delivered}}(N)=q(N)\,[1-(1-p)^N].
$$

This factorization makes the selection problem explicit. At `p = 0.25` and `N = 8`, the oracle opportunity is about 90.0%. If the conditional selection rate is 75%, delivered accuracy is only about 67.5%.

{{widget:compute}}

Real candidates are correlated, and `q` can change with `N`. A verifier that occasionally rewards a polished but false answer gets more chances to encounter that answer as the candidate pool grows. Optimizing for the maximum verifier score can amplify its errors. More candidate generation may therefore yield diminishing or even negative improvements in the final selection.

Self-consistency aggregates final answers across different reasoning paths. It works best when successful paths agree and incorrect paths disperse. A shared misconception can make every candidate vote for the same wrong answer. Process supervision offers a different source of selection evidence by evaluating intermediate steps, but a mathematical step verifier is not automatically a reliable grader of arbitrary agent actions. [@self-consistency] [@process-supervision]

The gap between pass@N and selected-answer accuracy measures how often successful generation fails to produce a correct final selection. A large gap motivates comparing additional sampling with improvements to the selector under the same budget.

## When to stop sampling or continue verification {#stopping-rule}

Under the independent-candidate model, the extra oracle success probability from candidate `N + 1` is:

$$
\Delta_N=p(1-p)^N.
$$

At `p = 0.25`, a ninth candidate adds only about 2.50 percentage points of oracle opportunity after eight candidates. It adds less delivered value if selection is imperfect. The value also depends on the stakes: a small gain may justify an expensive check on a consequential decision and be wasteful for a routine rewrite.

A useful conceptual controller compares expected gains against cost:

$$
\text{continue if }\quad
\mathbb E[\Delta U\mid h,\text{next operation}]>\lambda\,\Delta C.
$$

Writing the inequality is easy; estimating its left-hand side is the difficult part. Failed tests, unresolved contradictions, disagreement between approaches, and gaps in retrieval give the controller something to work with. A run of operations that changed nothing is also evidence. These signals can be calibrated against outcomes; a bare statement that the model is “90% confident” provides no such calibration.

For serial reasoning, progress can mean eliminating a hypothesis or discovering a counterexample rather than adding text. A stopping policy should distinguish “the task is solved,” “another check is valuable,” and “the current strategy is stuck.” Sometimes the right continuation is a tool call; sometimes it is a different model or a request for missing information.

Reserve budget for verification and integration before starting the search. If candidate generation uses every available token, the result may be an untested patch or material that has not been assembled into a report.

## Training makes the budget meaningful {#training-budget}

Inference controls do not operate independently of training. DeepSeek-R1 learns reasoning behavior through verifiable rewards and a multi-stage pipeline. Kimi k1.5 explores long-context RL and long-to-short transfer. They support the idea that a model can learn how to spend a reasoning trajectory, rather than benefiting automatically from arbitrary extra tokens. [@deepseek-r1] [@kimi15]

The s1 study combines a small curated supervised dataset with budget forcing. Its use of a continuation cue such as “Wait” is a method in that trained setting. It is not evidence that appending the same cue to any model will reliably improve arbitrary tasks. Gemini 2.5 likewise describes RL-trained thinking with controllable budgets. [@s1] [@gemini25]

OpenAI’s GPT-5 system card is particularly useful for separating levels of abstraction. It describes a unified product containing a fast model, a reasoning model, and a router; the Pro setting uses parallel test-time compute. A unified interface is not proof that every mode is a single identical network. The later GPT-6.2 card continues to describe RL-based reasoning without disclosing the full private optimizer or architecture. [@gpt5] [@gpt6]

Kimi K3 makes effort part of specialization: three broad domains crossed with three effort levels produce nine experts before on-policy consolidation. This suggests an important design question: are low and high effort merely truncations of one behavior, or have they been trained to use their budgets differently? The report provides one explicit answer, not a universal description of other vendors. [@kimi3]

## Latency and total computation with parallel agents {#parallel-agents}

Parallelism changes wall time differently from total computation. For `K` independent workers:

$$
T_{\mathrm{parallel}}\approx\max_i T_i+T_{\mathrm{coord}},\qquad
C_{\mathrm{total}}=\sum_i C_i+C_{\mathrm{coord}}.
$$

Four workers taking 20 seconds each with 10 seconds of coordination could complete in about 30 seconds rather than 80 seconds, while consuming roughly 90 worker-seconds including coordination. This is a scheduling example, not a measurement of a model. Resource contention, stragglers, and dependency chains can erase the latency benefit.

Kimi K2.5’s PARL optimizes an orchestrator while freezing sub-agents, explicitly engaging with critical-path efficiency. Meta’s Muse Spark release also describes parallel sub-agents at the product level. The former discloses a training construction; the latter establishes a product behavior, not the same optimizer. [@kimi25] [@muse-spark]

Decomposition is most useful when subtasks have separable evidence or independent checks. Asking four identical agents to solve the same problem from the same premise may produce four highly correlated wrong answers. Asking one to derive, one to test edge cases, and one to inspect the original source can create different evidence—but that benefit must still be measured.

The coordinator is a potential bottleneck. It can lose a crucial caveat while compressing worker outputs, merge incompatible assumptions, or accept an answer without checking its provenance. The integration step deserves budget and evaluation just as much as the workers do.

## When to move compute back into training {#amortization}

Expensive inference is attractive for rare, difficult tasks. For repeated workloads, repeatedly rediscovering the same strategy can become wasteful. Distillation moves some of that cost into an upfront learning stage.

Let `D` be the cost of distillation and validation, `Ct` the expensive inference cost per request, and `Cs` the student cost. Ignoring maintenance and assuming acceptable quality parity, the simple break-even request count is:

$$
N_{\mathrm{break-even}}>\frac{D}{C_t-C_s}.
$$

Quality parity is the hard assumption. A cheaper student may lose rare reasoning behaviors; traffic may drift; a teacher’s mistakes can be copied. Keep a difficult holdout and evaluate the actual student at its deployed budget.

Kimi k1.5’s long-to-short work and DeepSeek-R1’s distilled models illustrate this direction. DeepSeek-V4’s final multi-teacher on-policy distillation is a different, richer consolidation setting. These methods support transferring useful behavior, not a claim that all search can be compressed without loss. [@kimi15] [@deepseek-r1] [@deepseek-v4]

This connects inference and training budgets: pay to discover a strategy, train a cheaper policy on verified outcomes, and keep the expensive path for cases the student cannot handle. The break-even calculation has to be repeated as traffic and quality requirements change.

## How rollout caps affect inference behavior {#budget-internalization}

Rollout caps can affect learned stopping behavior. A model may learn to finish within the training horizon even when a larger test-time budget could improve its answer.

The November 2026 *Budget Internalization* preprint reports a particularly useful counterexample to “better reasoning checkpoint.” On its tested small models and tasks, fixed-budget RLVR improves performance near the training cap but can reverse the ranking against the base model at larger evaluation budgets. Its truncation and SFT comparisons suggest that censored training trajectories matter, beyond the choice of a particular RL objective. This is a result to test on a new model, not a claim that every frontier checkpoint behaves this way. [@budget-internalization-2026]

The practical implication is that `accuracy at 4K` and `ability to use 64K` are separate properties. A team can successfully optimize the first while damaging the second. Reporting only one budget hides the tradeoff. An effort control is useful only if training has made different amounts of computation productive. Raschka's technical discussion offers possible budget-conditioned training mechanisms, while explicitly distinguishing open examples from guesses about proprietary systems. We should keep that distinction. [@raschka-effort-2026]

A controlled comparison needs at least three curves: the base model, fixed-cap post-training, and training with a distribution of budgets. Hold the task split and selection method constant; report both actual consumed tokens and allowed tokens. A model that is permitted 64K but always stops near 4K has not actually received 64K of useful inference computation.

With a hard latency deadline, specialization near that deadline may be appropriate even if it reduces performance at much larger budgets. This is an improvement at a particular operating point; the full budget–quality curve is still needed to characterize the tradeoff.

## Allocating budget to tools and independent verification {#evidence-budget}

Imagine a 100-unit compute budget. A baseline spends 90 units producing candidates and 10 on a judge that reads their explanations. A second system spends 60 on candidates and 40 inspecting the resulting artifacts. The second is not automatically better, but inspecting the artifacts can supply feedback unavailable from reading the candidate explanations alone.

The recent *Agent-as-a-Verifier* proposal makes this explicit through claims, obligations and evidence certificates. It asks the verifier to reconstruct what would establish the result and inspect the delivered state. The paper also says the system is **not an end-to-end proof system**: semantic decomposition and evidence selection remain model-mediated. A certificate is useful only as far as its checks actually cover the claim. [@agent-verifier-2026]

This creates a useful division of labor. Spend a cheap check on an easily falsifiable claim; spend execution on behavior; spend independent retrieval on missing facts. Add another long explanation only when it is likely to change the hypothesis or the check. If candidate errors are strongly correlated, checking a shared assumption can be worth more than sampling twenty more variants.

Self-play adds another possibility. *Test-Time Self-Play* trains a proposer and solver on target-conditioned practice problems, grounded by an execution environment. “Without a verifier” refers to the target problem's verifier; the synthetic practice loop still relies on feedback. It also updates weights, so its total cost includes more than output tokens. Its coverage limitation is as instructive as its gains: a near-zero chance of generating the needed solution remains a hard regime. [@ttsp-2026]

A hypothesis worth testing is that long tasks benefit from reallocating compute between proposing, checking, practicing, and consolidating state. Longer serial reasoning is the baseline this idea has to beat. Both sides need to be charged for tool CPU, verifier calls, and any weight updates; otherwise, the supposedly better allocation may simply have a larger bill.

## Four comparisons under a fixed budget {#evaluation}

A minimal comparison can include four settings: one answer, one longer trajectory, several candidates with a fixed selector, and a policy that can spend part of its budget on tools. They should see the same held-out tasks under explicit context, output, access, and retry limits. Match total cost where possible and report wall time separately. Equal token counts across models do not buy equal FLOPs or equal money.

Plot delivered success against total cost and latency. Add oracle success only when ground truth permits it, making the selection gap visible. For agents, grade the final state or artifact. Repeat runs to distinguish “can succeed” from “reliably succeeds,” following the pass@k versus pass^k distinction emphasized in agent evaluation. [@anthropic-evals]

Break the results down by task difficulty and error type. Easy tasks may saturate immediately. Medium tasks may benefit from search or revision. Very hard tasks may need a stronger model or new information. A single average can conceal all three regimes and recommend the wrong budget for most users.

In the opening example, comparing a better selector with a ninth sample would measure the value of improving selection versus increasing coverage. Other tasks may benefit more from an additional test or an independent source. These alternatives need to be compared at matched cost, including the work required to verify the final answer.
