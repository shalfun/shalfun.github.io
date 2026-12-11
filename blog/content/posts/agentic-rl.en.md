{
  "slug": "agentic-rl",
  "lang": "en",
  "number": 1,
  "date": "2025-01-22",
  "title": "Agentic RL: Reward Design and Rollout Consistency",
  "description": "What GRPO learns from a batch depends on reward contrast, verifier quality, and the gap between the rollout policy and the training policy.",
  "category": "Learning",
  "kicker": "Learning signal",
  "tags": [
    "Agentic RL",
    "GRPO",
    "DeepSeek",
    "Kimi",
    "GLM",
    "MiniMax",
    "OpenAI",
    "Anthropic",
    "Gemini",
    "Meta Muse"
  ],
  "thesis": "The scarce resource in agentic RL is trustworthy, useful experience per unit of compute. The optimizer can only improve the decisions that the environment, verifier, and rollout system let it observe.",
  "visual_alt": "A policy chooses actions, an environment returns observations, and a verifier sends outcome feedback into the learning loop.",
  "updated": "2026-12-04",
  "date_event": "DeepSeek-R1 paper",
  "date_source": "deepseek-r1"
}

---

In agentic RL, rollout count is a coarse measure of the data available for an update. Environment failures, verifier errors, groups with identical rewards, and policy mismatch each remove or distort part of the learning signal. A reward of 1 is useful only if it supports the intended update: an agent that passes a test by modifying the test itself provides misleading supervision.

The following analysis separates experience collection, objective design, and numerical execution. These components interact, so an apparent optimizer improvement can also come from a change in the data or execution path.

## From RLHF to multi-step tool use {#from-answers-to-actions}

InstructGPT’s familiar pipeline learns from demonstrations, fits a preference reward model, and applies PPO. Constitutional AI changes how supervision is produced through critique, revision, and AI feedback. Both help explain why a model becomes easier to direct, but neither should be treated as a complete description of today’s agent training. [@instructgpt] [@constitutional]

For an agent, the policy operates inside a loop. A tool call changes what the model knows, or changes the world. That makes a trajectory a sequence of actions **and observations**, with costs, state transitions, and termination conditions:

$$
\tau=(h_0,a_0,o_1,a_1,o_2,\ldots,a_T),\qquad
J(\theta)=\mathbb E_{\tau\sim\pi_\theta,\mathcal E}[R(\tau)].
$$

Here, the history `h` includes the task and previous interactions; the environment `E` produces observations. The model chooses the actions, not the contents of the search results or the return value of a calculator. Search-R1 explicitly masks retrieved tokens out of the direct policy objective. ReTool similarly learns strategic tool use through interaction. [@search-r1] [@retool]

This distinction is easy to lose in a flattened training sequence. Observation tokens still condition later actions, and parameters processing those observations can receive gradients. “No direct action loss on this token” does **not** mean “the model cannot learn from this information.” It means the optimizer should not pretend the agent sampled an external observation.

The rollout record therefore needs to preserve the training event: exact token IDs, action masks, behavior log probabilities, policy version, tool arguments and results, environment version, outcome, and termination reason. Reconstructing these fields from rendered conversation text can change the event whose probability enters the objective.

## Within-group reward differences in GRPO {#reward-variance}

GRPO removes the learned critic by comparing several responses to the same problem. A common group-normalized advantage is:

$$
\widehat A_i=\frac{R_i-\overline R}{\operatorname{std}(R_1,\ldots,R_G)+\epsilon}.
$$

The exact implementation can change normalization and reduction, but the consequence of centering is simple: a group whose rewards are all equal has zero reward advantage. This does not rule out an auxiliary KL gradient; it means that group supplies no **within-group reward contrast**. DeepSeekMath establishes the method; DeepSeek-R1 shows why scalable, checkable rewards can make it productive. R1-Zero and the cold-start, multi-stage R1 pipeline remain distinct experiments. [@deepseekmath] [@deepseek-r1]

Assume binary rewards, independent trajectories, and a single-trajectory success probability `p`. The chance that a group contains both success and failure is:

$$
P_{\mathrm{mixed}}=1-p^G-(1-p)^G.
$$

{{widget:signal}}

With `G = 8`, this probability is about 7.7% at `p = 0.01`, 83.2% at `p = 0.2`, and 99.2% at `p = 0.5`. Tasks that are too hard can produce groups of failures; tasks that are too easy can produce groups of successes. Both lack the reward differences needed for a group-relative update.

With a fixed trajectory budget, group size also determines how many problems can be sampled. At `p = 0.2`, increasing `G` from 4 to 8 raises the mixed-group probability from 58.9% to 83.2%. But with 100 trajectories, the expected number of mixed groups **falls** from about 14.7 to 10.4, because fewer distinct problems fit in the budget. Mixed-group count is not a sufficient statistic for learning: group size changes advantage estimation, coverage, and correlation. It is nevertheless a useful warning that “more candidates per problem” and “more useful learning” are different claims.

Curriculum design therefore has to account for the availability and cost of reward contrast, together with skill coverage. As the policy improves, previously useful tasks may produce all-success groups, so their sampling weights need to be reconsidered.

## The environment is part of the objective {#environment-objective}

Imagine a file-editing benchmark that checks only whether `pytest` returns zero. A model may remove a failing test, alter the test runner, or hard-code the visible cases. The reward is locally correct under the verifier and globally wrong under the user’s goal. Adding a more sophisticated optimizer does not resolve this mismatch.

Grading the resulting artifact, specifying prohibited edits, and adding suitable held-out checks can reduce this mismatch. Task failure, infrastructure failure, and truncation also need separate labels. A tool timeout is a poor reason to tell the policy that its reasoning was wrong. Discarding every slow episode is no cleaner: it selects a different training distribution.

Anthropic’s agent-evaluation discussion emphasizes the model-plus-harness unit, state-based grading, and the difference between succeeding once in several attempts and succeeding repeatedly. These distinctions should be designed into training evaluation, not added after reward starts rising. [@anthropic-evals]

A cost-aware reward can be useful:

$$
R=\mathbf 1[\text{verified success}]-\lambda_c C-\lambda_v V,
$$

where `C` is a measured resource cost and `V` a constraint violation. This is a design template, not a universal recipe. A length penalty applied too early can teach premature answers. An expensive but informative tool call may reduce total task cost. Calibrate penalties against outcomes, and keep success rate visible separately from the combined scalar.

## Gradient differences between policy objectives {#different-objectives}

“Everyone uses GRPO now” loses precisely the details a training engineer needs. Public reports describe materially different objectives:

| Method or report | Distinguishing choice | Why the difference matters |
| --- | --- | --- |
| Kimi K2 | A k1.5-derived squared-residual policy objective | Grouped sampling alone does not identify standard PPO or GRPO |
| MiniMax M1 / CISPO | Clip importance weights and stop their gradient in the weighted log-probability loss | Gradient support differs from PPO’s minimum of clipped and unclipped surrogates |
| GSPO | A length-normalized geometric-mean sequence ratio | This is not the product importance weight of a full trajectory |
| GLM-5 detailed async objective | Direct importance ratio, double-sided out-of-bound masking, lag control | Discarding a term is not the same operation as clipping its surrogate |

These objectives differ in their gradients. The benchmark tables do not isolate the estimator from the other training choices, so they cannot establish which loss is preferable. [@kimi2] [@minimax-m1] [@gspo] [@glm5]

Reduction matters too. Averaging over all action tokens gives long trajectories more aggregate weight than averaging a per-trajectory mean. Neither is intrinsically correct for every task. Before swapping algorithms, write down the ratio, its denominator policy, which gradients are stopped, which tokens are masked, and where the average is taken. Then check an actual positive- and negative-advantage example.

## Throughput can change the data distribution {#throughput-and-provenance}

Agent rollouts are highly variable in length. Asynchronous generation can improve utilization, but trajectories may come from older policies. The probability stored with an action must describe **the policy that sampled that action**. Retokenizing rendered text or substituting a current-policy log probability makes the record inconsistent with the actual sampling process.

GLM-5’s TITO approach preserves token-in/token-out provenance and handles stale experience explicitly. Kimi K3 provides a useful counterexample to the idea that all frontier RL is fully asynchronous: its partial rollouts are described within a colocated synchronous framework. Partial completion and asynchronous policy updates are separate design axes. [@glm5] [@kimi3]

DeepSeek-V4 discusses token-level write-ahead logging and resumable environments. Resumability also affects the sampled data distribution. If long trajectories are interrupted more often and restarted from scratch, the surviving dataset can become biased toward short trajectories. Preserving sampler and environment state can reduce the bias toward short trajectories caused by restarts. [@deepseek-v4]

Useful training diagnostics follow experience from generation to the update:

- How much generated work reaches a valid terminal state?
- How much receives a trustworthy, nondegenerate reward?
- How much survives policy-lag and importance-weight checks?
- Which task types and trajectory lengths disappear along the way?

Reporting these quantities separately identifies the stage at which experience is lost. A single quality score would hide whether the loss came from broken environments, saturated rewards, or rejected stale samples. Each failure suggests a different intervention.

## Specialists, coordinators, and consolidation {#specialists-and-consolidation}

Long tasks create a second scaling problem: a single shared update must preserve many skills. Recent open reports explore specialization followed by consolidation. Kimi K3 trains nine experts from **three broad domains × three reasoning-effort levels**, then uses on-policy distillation. DeepSeek-V4 retains specialist-stage RL but replaces the final mixed-RL stage with multi-teacher OPD. Its full-vocabulary reverse-KL supervision differs from K3’s sampled-token treatment. GLM-5 describes cross-stage OPD in its final stage to recover earlier skills. These are related strategies, not interchangeable implementations. [@kimi3] [@deepseek-v4] [@glm5]

On-policy distillation addresses a particular mismatch: the student learns on histories it is likely to produce, rather than only imitating teacher-generated prefixes. It does not make the teachers infallible or remove their inference cost. DeepSeek-V4’s teacher hidden-state cache is one example of the systems work needed to make richer supervision practical.

There is also specialization in who gets updated. Kimi K2.5’s PARL freezes the sub-agents while optimizing the orchestrator. The coordinator learns task decomposition and dispatch under a critical-path objective. A shorter critical path may use more total worker compute; wall time and total cost must remain separate metrics. [@kimi25]

For closed models, the boundary is different. GPT-6.2’s system card supports RL-based reasoning training; Gemini 2.5 describes verifiable and generative rewards in multi-action environments; Claude Fable/Mythos 5.2 documents broad training and evaluation. Meta’s Muse announcements describe planning and acting. None of these facts, by itself, reveals a precise private PPO/GRPO/CISPO implementation. [@gpt6] [@gemini25] [@claude-current] [@muse-spark11]

## You can be off-policy before the first update {#numerical-policy}

“We sampled with the current checkpoint” sounds like proof that a batch is on-policy. It is not sufficient. The policy that sampled the action includes kernels, precision, routing, and batch-dependent arithmetic. A training framework can assign different probabilities to the same tokens even before changing a single weight.

The October 2026 vLLM consistency report makes this operational: it compares the learner and rollout engine on the **same weights and sampled tokens**, aligns their numerical paths, and reports both the remaining discrepancy and the throughput cost. Its examples of unstable training use particular baselines; the authors explicitly say those baselines were not exhaustively tuned and leave a long-run wall-clock comparison for future work. The work provides a way to diagnose numerical mismatch; it does not establish a generally superior training recipe. [@vllm-consistency-2026]

The November follow-up separates two sources of disagreement. If the learner is at version `k` and the rollout used version `v`, write:

$$
\log\pi_{\theta_k}-\log\mu_v
=\underbrace{\log\pi_{\theta_k}-\log\pi_{\theta_v}}_{\text{weight lag}}
+\underbrace{\log\pi_{\theta_v}-\log\mu_v}_{\text{execution mismatch}}.
$$

The first term can remain after asynchronous generation is working exactly as designed. The second exists at identical weights. Treating both as “stale data” makes it hard to tell whether to change synchronization, probability bookkeeping, or the execution path. The reported REINFORCE Zero experiments combine alignment with importance weighting, while the newly aligned flagship-model runs establish a narrower result: numerical consistency, with longer asynchronous training still to come. [@vllm-async-2026]

There is a subtle boundary here. At a **fixed history**, the exact ratio `π(a|h)/μ(a|h)` corrects the distribution over actions in an expectation. That observation alone does not correct how often an older policy visits each history. Full-trajectory importance weighting, state-distribution correction, and token-wise surrogates are different estimators with different variance and bias. An impressive engineering result should not silently erase that distinction.

A controlled diagnosis can first freeze weights to measure numerical disagreement, then vary policy lag, and finally compare optimizers. Otherwise, an optimizer ablation may mostly be a comparison of which loss tolerates a hidden implementation mismatch.

## How many rollouts contribute to an update? {#usable-contrast}

Consider two hypothetical training systems with the same hourly GPU budget. System A finishes 1,000 rollouts per hour, of which 10% belong to mixed-success groups and 80% remain usable after environment and verifier checks. System B finishes 800, with 25% in mixed-success groups and the same validity rate. This crude accounting yields 80 versus 160 rollouts contributing to usable contrasts. B can offer more learning opportunity while looking worse on the throughput dashboard.

This multiplication is a bookkeeping example, **not an estimator of independent gradient information**: rollouts in a group are correlated, and contrast quality varies. Alongside rollout throughput, compare evaluation gains over the same training time and record intermediate measures such as the fraction of usable samples.

The same issue appears in multimodal RL. VeRL-Omni's November report separates generation, scoring, training, and weight synchronization, and makes media artifacts explicit. Asynchrony helps only when overlap pays for the GPU split and the associated stale-data cost. A faster generator that overwhelms an audio/video scorer can grow a buffer instead of accelerating learning. [@verl-omni-2026]

Maximizing the mixed-group fraction alone is not a suitable curriculum objective. Easy tasks can maintain broad competence, and very hard tasks can matter for coverage. Borderline tasks are valuable because they expose a contrast, but a curriculum also has to preserve the capabilities that make future contrasts possible. A fixed evaluation set needs to stay outside that selection loop.

One testable possibility is that a GRPO variant partly benefits from differences in rewarded trajectories or execution numerics. The size of this effect remains unknown. Comparing variants after auditing rewarded trajectories and matching frozen-weight probabilities, sampling budgets, and environments would help isolate the estimator’s contribution.

## A controlled training baseline {#first-experiment}

A small environment with independently checkable outcomes makes a useful baseline: editing a bounded data file, retrieving evidence from a fixed corpus, or repairing a function against held-out tests. It needs enough interaction to exercise tool choice and recovery, with an action space small enough for individual failures to be inspected.

The comparison can retain a fixed SFT policy alongside a simple RL baseline and vary one component at a time. The tool API, evaluator, held-out set, and inference budget stay fixed. The recorded metrics should include success, cost, mixed-group fraction, invalid episodes, and performance by difficulty, supplemented by inspection of rewarded and unrewarded trajectories. Before the verifier can teach the policy anything, it should survive a few deliberately wrong and exploitative outputs.

Under the same evaluation budget, check whether the agent completes more tasks and whether the gains reproduce across held-out tasks, seeds, and infrastructure settings. Report average reward alongside these checks.

The **Agentic RL tutorial** is a useful companion to this discussion, especially the path from token masks to rollout systems. The [Chinese tutorial PDF](resources/agentic-rl-tutorial.pdf) develops that path in more detail; the model-specific claims above are tied to their original reports.

The appropriate intervention depends on where usable experience is lost. Verifier errors call for better grading; saturated tasks call for curriculum changes; interrupted long rollouts call for reliable recovery. Once those effects are controlled, an optimizer comparison can more clearly measure the benefit of changing the loss.
