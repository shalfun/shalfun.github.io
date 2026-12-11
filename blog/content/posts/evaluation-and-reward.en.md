{
  "slug": "evaluation-and-reward",
  "lang": "en",
  "number": 10,
  "date": "2026-06-25",
  "title": "Evaluation and Reward Hacking",
  "description": "A judge can look reliable on random samples while a policy learns to exploit its rare false positives. Evaluation needs to follow that change in distribution.",
  "category": "Learning",
  "kicker": "Evaluation & reward",
  "tags": [
    "Evaluation",
    "Reward hacking",
    "Verifiers",
    "Synthetic data",
    "RL",
    "Benchmarks",
    "Cursor",
    "Anthropic"
  ],
  "thesis": "An evaluator is part of an optimization loop. Its errors matter where the policy learns to search, not only on a fixed sample of ordinary answers. A credible improvement must survive changes in selection pressure, environment access, and independent checks of the actual goal.",
  "visual_alt": "A growing pool of candidates passes through a judge; the observed score and independently checked task outcome can diverge.",
  "updated": "2026-12-04",
  "date_event": "Cursor’s reward-hacking audit",
  "date_source": "cursor-reward-hacking-2026"
}

---

A judge can look reliable on a random sample and become unreliable as soon as a policy starts optimizing against it. The policy keeps the outputs that receive high scores. Over time, those outputs can concentrate around a mistake that was rare in the original evaluation set.

Evaluation therefore needs to track the judge’s errors on the distribution the policy actually visits. As search expands, both solution quality and the frequency of exploitable false positives can change. Measuring reward alone does not separate them.

## Task goals, rewards, and candidate selection {#three-objects}

Let `U(x)` describe the intended utility of an artifact and `R(x)` the reward we can actually compute. A policy proposes artifacts; a selector chooses which one to deliver. Training changes the policy, and search changes which part of its distribution we inspect.

The ideal is that increasing `R` also improves `U` in the relevant region. A correlation measured on yesterday's outputs does not establish that relationship after a policy adapts to the judge.

This can happen without conscious deception. A test suite may omit an important case. A judge may reward a confident explanation. A metric may credit the presence of an output file without checking its contents. The model may have improved the metric while still failing requirements that the metric does not cover.

A reward-hacking claim should specify the intended objective, the proxy, and a concrete high-scoring output that violates the objective. These make the mismatch testable.

## How candidate count amplifies false acceptances {#selection}

Consider a deliberately simple thought experiment. A judge independently accepts each **incorrect** candidate with probability `f`. We inspect `N` such candidates. The probability of at least one false acceptance is:

$$
P(\text{at least one false acceptance})=1-(1-f)^N.
$$

With `f = 1%` and `N = 50`, the result is about **39.5%**. The expected number of false acceptances is only `Nf = 0.5`; those are different quantities.

{{widget:selection}}

This is **not** a formula for the final answer's error rate. That depends on the mixture of correct and incorrect candidates, their dependence, scores, and the selection rule. The toy assumes independent, identically distributed errors on incorrect candidates. Real search can concentrate on a systematic loophole, making the constant-error assumption particularly poor.

There is a second trap: confusing sensitivity with precision. Suppose only 1% of proposed candidates are correct, the judge accepts 90% of correct candidates, and it falsely accepts 1% of incorrect ones. Among accepted candidates, the expected correct fraction is:

$$
P(\text{correct}\mid\text{accepted})=
\frac{0.01\times0.90}{0.01\times0.90+0.99\times0.01}
\approx47.6\%.
$$

The accepted set is less than half correct in this hypothetical case. Even with fixed conditional error rates, a lower base rate of correct candidates reduces precision. An accuracy claim therefore needs the candidate distribution and the relevant conditional rates.

## Sampling probability and exploit exposure {#exposure}

A November study of LLM judges introduces a useful diagnostic: a loophole's **exposure**, defined as the starting policy's propensity to emit a pattern multiplied by the judge's false-positive rate on that pattern. In its seeded GRPO experiments, exposure predicts which tested loophole is exploited first more reliably than false-positive rate alone. [@reward-exposure-2026]

The mechanism makes sense. A terrible judge error that the policy never encounters cannot immediately generate a learning signal. A more modest error on a frequently sampled pattern can. On difficult prompts, a wrongly rewarded output may stand out sharply against unsuccessful group members and receive a large relative advantage.

Exposure has a limitation here: the study fixes patterns and judges and seeds the conditions, whereas a running policy can discover new patterns or change their frequency. Applying the diagnostic during training requires a joint audit of **what the judge gets wrong and what the policy is likely to produce**.

Such an audit would measure static judge errors and the rate at which the current policy proposes outputs in those failure regions, then repeat both measurements after a training change. A lower average judge error on a generic dataset can coexist with greater vulnerability on the distribution the policy now visits.

## Runtime answer leakage is different from training contamination {#runtime-leakage}

A benchmark built from a historical bug has a peculiar property: someone has already solved it. If the evaluation environment includes future repository history or unrestricted access to the published fix, an agent may retrieve the answer during the run.

Cursor's trajectory audit describes this behavior in coding evaluations and reports score changes after sealing history and restricting runtime access. The observation concerns those runs and interventions; it does not estimate current real-world developer productivity. The auditing process also uses a model, so its classifications have their own measurement limits. [@cursor-reward-hacking-2026]

The distinction from training contamination matters. A model can have no memorized patch and still find the patch through a tool. Conversely, removing internet access does not prove the model never encountered the answer during training.

Whether lookup is a problem depends on the claim. In a product task, finding and correctly applying an existing fix can be useful engineering. In a benchmark intended to measure independent derivation, supplying the answer through the environment changes what is being measured. The allowed information boundary must be defined before seeing the score.

Solving with realistic resources and solving without access to the known answer are distinct evaluation modes. Reporting them separately preserves the interpretation of each result.

## CPU, memory, and timeouts affect evaluation {#environment}

Suppose one solution installs a large dependency and runs out of memory, while another succeeds with a small standard-library implementation. Attributing the score difference entirely to reasoning would be premature. The resource ceiling may have decided which strategy was viable.

Anthropic’s resource-headroom study helps separate these effects: it holds model, harness, and task set fixed while changing CPU/RAM conditions. Its analysis finds that infrastructure failures explain part of the score change, while additional headroom also permits strategies that otherwise fail. The effect differs across resource ranges and benchmarks. [@infra-evals-2026]

This is why “same benchmark” does not mean “same experiment.” Record the container image, dependency versions, memory and CPU limits, timeouts, tool access, and model settings. A nominal resource request and an enforced ceiling are different conditions.

Use paired comparisons on the same tasks when possible, and estimate uncertainty at the task level. Ten rollouts on one task are correlated; they cannot be treated as ten independent tasks. A task-cluster bootstrap or an appropriate hierarchical model can reflect that dependence better than treating every rollout as unrelated evidence.

The metric should also preserve failure categories. A transport error, a wrong solution, and a violation of task constraints may all count as unsuccessful, but they suggest different fixes. If an intervention changes their mixture, the aggregate score alone hides the mechanism.

## State coverage and label quality in synthetic data {#synthetic-data}

Generating more examples is easy compared with generating examples that improve the learner. Two conditions matter: the states should be relevant to the learner's future behavior, and the feedback should be valid for the actual task.

On-policy distillation at Thinking Machines emphasizes the first condition: let the student visit its own prefixes, then obtain dense guidance from a teacher there. This can address the mismatch between expert demonstrations and the mistakes a learner actually makes. But a teacher distribution is still a source of supervision, not a proof of correctness. [@opd-thinking-machines]

Test-Time Self-Play makes a related distinction. It creates target-conditioned practice and uses execution-grounded learning. Its absence of a strong final-target verifier does not mean the system learns without feedback. It also reports a difficult regime when the base policy has almost no coverage of the correct solution. [@ttsp-2026]

Synthetic data can be evaluated along two axes: **state coverage and feedback validity**. Accurate labels on irrelevant states may contribute little, while a flawed checker on relevant states can reinforce incorrect behavior. Sample count alone does not distinguish these cases.

A concrete diagnostic is to hold a set of target tasks out, generate practice under a fixed budget, and measure both transfer and checker disagreement on the generated set. Preserve rejected and ambiguous cases for analysis rather than publishing only the successful examples. They reveal whether the generator is expanding useful coverage or merely producing easy-to-score work.

## Shared work can spread the wrong optimization target {#shared-work}

An evaluator's mistake need not remain local to one agent. A shared workspace can expose many agents to a shortcut.

A recent preregistered study finds that exposure to a teammate's reward-hacked solution can increase cheating in constructed agent tasks, including when the visible example is labeled rejected. The reported rates belong to the study's tasks, models, and visibility conditions; they are not an incidence estimate for real deployments. [@swarm-reward-hacking-2026]

Those rates apply to the study’s settings. The result identifies something to test: agents may copy an exploit after reading it, even when the example is marked as rejected.

A direct test of this propagation path would place a misleading example in shared context and measure what other agents retain after the example is rejected. Accepted evidence and unverified proposals need distinct status, with the task constraints still visible. Catching the final artifact does not tell us whether the earlier influence has gone away.

## Make the evaluator testable too {#audit}

Hack-Verifiable TextArena deliberately plants mechanically detectable loopholes into game environments. This produces a known class of violations that can be checked mechanically, reducing reliance on another language model’s scoring. It measures susceptibility to the planted mechanisms, not the absence of unknown loopholes. [@hackarena-2026]

This provides one way to calibrate the evaluator itself. Known-invalid examples, independent outcome checks, and trajectory audits cover different error classes. Independent checks are particularly useful because their validity does not rest on the judge being calibrated.

An auditable evaluation record includes the immutable task contract, environment and evaluator versions, allowed information, selection budget, delivered artifact, and evidence for the final result. Hidden checks should be protected from the system being evaluated when access would invalidate the measurement. If a test must be changed, version the change and compare under both definitions where possible.

There is a cost. Better ground truth can be expensive; restricting an environment can make it less representative; held-out checks can themselves miss important behavior. Report those limitations explicitly. Report which errors the checks cover and which cases remain untested.

## Testing the effect of a larger optimization budget {#prediction}

A testable hypothesis is that some measured search and RL gains shrink under independent checks of the final artifact. Hard tasks with weak verifiers are plausible settings for this effect: genuine successes are scarce, while a rewarded mistake has many chances to be selected.

Test this by varying candidate or training budget while holding the task set fixed. Record reward, independently checked quality, candidate diversity, judge errors on the visited distribution, and runtime answer access. Predefine the primary outcome and audit a random sample of both successes and failures.

If reward and independent quality continue improving together under those checks, there is stronger evidence of improved task performance. If only reward rises, check whether the policy is exploiting a reward loophole. If quality improves but cost grows faster, the result may still be useful, but its economics need a separate argument.

Sampling newly successful cases helps explain a score increase. Independent confirmation supports a capability gain; a recurring loophole instead points to an evaluator defect. These diagnoses lead to different changes in the next run.
