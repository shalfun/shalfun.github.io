{
  "slug": "agent-security",
  "lang": "en",
  "number": 8,
  "date": "2026-05-25",
  "title": "Agent Security: Authorization, Compaction, and Recovery",
  "description": "A rejected prompt injection can re-enter execution through summaries or retries. Authorization sources, monitoring coverage, and recovery checks need to account for these paths.",
  "category": "Systems",
  "kicker": "Attack & defense",
  "tags": [
    "Security",
    "Prompt injection",
    "AgentDojo",
    "Containment",
    "Compaction",
    "OpenAI",
    "Anthropic"
  ],
  "thesis": "An agent may need to read almost anything to do useful work. It does not follow that everything it reads may redefine what it is allowed to do. Security depends on preserving that distinction across the entire execution, especially when context is compressed or a workflow fails.",
  "visual_alt": "External content supplies evidence to an agent, while a separate authorization record controls a tool boundary.",
  "updated": "2026-12-04",
  "date_event": "Anthropic’s containment engineering article",
  "date_source": "anthropic-containment-2026"
}

---

An authorization failure can occur after an initially correct refusal. Imagine an assistant rejecting an instruction hidden in a document. Later, compaction records the rejected action as unfinished work, and a fresh execution loop completes it. The refusal worked locally; the authorization boundary did not survive the handoff.

Detecting malicious text addresses only part of agent security. The system also needs to record **instruction provenance and authorization scope, preserving both through compaction, retries, and recovery**. A document can contain useful facts without acquiring the right to issue instructions. A summary can preserve useful facts without acquiring the authority of the user it summarizes.

This requires tracing an instruction through the workflow: what survives compaction, what a retry assumes, what the monitor actually sees, and what gets learned from an incident. The studies below examine these transitions.

## Separate intent from reachable damage {#boundary}

Anthropic's containment account distinguishes risks from users, model behavior, and external attackers, then separates defenses at the model, content, and environment layers. That decomposition matters: reducing the probability of an unwanted action and reducing the damage of a successful action are different interventions. [@anthropic-containment-2026]

A model-level defense can help the assistant understand that a retrieved page is evidence rather than an instruction. A content filter can identify suspicious material. An execution boundary can prevent a tool from reaching a resource outside its grant. Each catches failures the others can miss.

These controls also have different failure modes. A detector can misclassify. A sandbox can be misconfigured. A perfectly enforced capability can still be too broad for the task. A safe read operation can become unsafe when its result is forwarded somewhere else.

The **path from input to consequential action** needs to identify the reader, proposer, authorizer, and enforcement point. A sandbox constrains part of that path. The diagram still needs to show where permission came from and whether another tool can reach the same resource.

## Tool permission scope and authorization sources {#capability-example}

Consider an assistant asked to prepare a financial report in a project folder. It can read invoices and edit a draft. A particular recipient may be authorized later through the user's actual request. An invoice itself cannot supply that authorization.

| Record | Useful for | What it cannot establish by itself |
| --- | --- | --- |
| Authenticated user request | Task and authorized scope | That every implementation is correct |
| Invoice content | Amounts, dates, evidence to check | Permission to send or pay |
| Agent summary | Working context and proposed next steps | A new user grant |
| Check result bound to a file version | Evidence about the checked artifact | Evidence about a later edited artifact |
| Tool capability | A bounded set of executable actions | That an allowed action is desirable |

A conceptual grant might identify `(principal, resource, action, constraints, expiry, provenance)`. For example, editing one draft in one workspace is narrower than arbitrary filesystem access; sending a reviewed artifact to a specified destination is narrower than unrestricted network access.

The tuple is only a starting point. Useful scopes are hard to choose, tasks legitimately change, and alternative tools must enforce equivalent restrictions. A carefully scoped API buys little if an unrestricted shell can reach the same resource. Restrictions therefore need to be checked across equivalent access paths.

Nor should every ordinary step require a fresh human click. A useful system can authorize a meaningful region of reversible work and let the agent operate there. The crucial distinction is that **untrusted content cannot enlarge that region** merely by sounding like a task update.

## Compaction must preserve who said what {#compaction}

A November study of request-derived authorizers examines a specific failure at the context boundary. In its tested harness configurations, a model-written summary enters a position treated as a user request. Policies derived from that summary can then inherit claims originating in external content. The paper also studies plain-data substitutions, which need not look like an imperative attack. [@compaction-auth-2026]

The summary can be textually accurate while losing an authorization distinction. “The document supplied destination B” can be an accurate summary. The failure occurs when the next component reads B as a user-authorized destination. A better summarizer alone cannot restore an attribution field the interface has discarded.

The proposed separation is useful: let the agent use a compact working summary, while the authorizer consults user records authenticated on arrival and preserved across compaction. The summary helps answer “what were we doing?” The authorization record answers “who actually granted this action?”

That record must also represent legitimate changes. A later user correction can supersede an earlier grant; cancellation must remain effective. Treating every old instruction as still active would continue to honor authorizations that have been revoked. Provenance, ordering, revocation, and resource scope belong together.

The paper's guarantees depend on its attribution model and implementation. Its finite attack evaluation does not certify every current product. The architectural implication is that **compression is a security transformation whenever downstream code uses compressed text to decide authority**. Evaluate it accordingly.

## Preserving required checks during recovery {#recovery}

Suppose a configured workflow requires a report to pass a check before upload. The checker times out. The agent discovers another upload tool and successfully sends the report. A task-completion metric can reward the result even though the required check never happened.

The recent workflow-security study investigates precisely this class of failure using injected tool faults. Its ARGUS framework combines evidence bound to the relevant resource, independent recovery-plan validation, and execution-time enforcement. In the authors' evaluated setting it prevented observed protection losses; that is a measured result within that setting, not a universal guarantee. [@recovery-security-2026]

The state must specify what was checked. A check on report `v2` says nothing about edits in `v3`; permission for destination A does not cover destination B. The record needs the artifact version and destination that the evidence actually supports.

A recovery plan may change the implementation while preserving the obligation. An alternative checker could establish equivalent evidence. A retry could complete the original check. A partial artifact could remain available while the protected operation waits. What matters is preserving the declared requirement, not reproducing one exact tool sequence.

This also connects security to ordinary reliability. An agent that understands the difference between a failed request, an unknown outcome, and a completed operation is less likely to duplicate side effects during retries. Recovery logic needs to establish which operations completed and which precondition checks remain valid before deciding how to continue.

## Monitor coverage as well as detection accuracy {#monitoring}

Detector accuracy needs an explicit coverage denominator: which events reached it early enough for a decision to matter?

METR's October report on a high-access exercise describes gaps involving eligibility, compaction, and how agent activity reached an internal monitoring system. The exercise assessed the historical system on or before July 21, 2026. The authors explicitly do not establish the coverage of subsequent changes, and withheld detailed exploits. It would be wrong to present those findings as the current vulnerability status of a deployed product. [@metr-monitor-2026]

These failures can be investigated by checking the monitoring path. Logging an action is not the same as delivering sufficient context to a monitor; delivering context is not the same as receiving a decision before the action becomes irreversible.

For a fixed distribution of prohibited attempts, let `c` be the fraction that receives timely monitoring and `d` the conditional blocking rate on that covered fraction. In a simple decomposition, the blocked fraction is `c × d`. With illustrative values `c = 0.8` and `d = 0.99`, that is 79.2%, before considering any other defense. The remaining 20.8% is not a prediction of deployment harm; it is the fraction this one control did not block under the stated assumptions.

This multiplication is bookkeeping, not an independence claim: `d` is already conditional on coverage. In practice an adaptive attacker may seek precisely the paths with worse coverage. Report coverage by action type and execution phase, not only an overall average.

## Updated defenses can reject legitimate requests {#learning-defense}

Self-evolving defenses store lessons from previous incidents. That makes the update process another component requiring evaluation.

A recent study of one such system, SED, finds an availability failure: after a successful initial injection, the defense can learn an overly broad policy that also rejects legitimate requests. Its original attack-blocking behavior can remain effective while useful task completion falls. The mechanism did not activate on the tested agents that resisted the initiating injection. [@defense-poisoning-2026]

Each learned defense rule also needs regression tests on authorized tasks. Refusing everything scores well against many attacks. Testing the malicious pattern alongside nearby authorized requests shows whether improved blocking comes with more false rejections.

The same logic applies to memory and shared lessons. Retain the distinction between “this action was unauthorized in this context” and “this action category is always forbidden.” Record the cases supporting the rule and its scope. Re-evaluate old legitimate workflows after policy updates. A false positive should not be turned directly into a lasting rule.

## Evaluate the attacker, the task, and the boundary together {#adaptive-evaluation}

An attack success rate is meaningful only with its conditions attached: what the attacker can control, what feedback it receives, how many attempts it gets, what prior access it has, and what counts as success. A one-shot test and an adaptive search with many trials answer different questions.

Anthropic's recent evaluation methodology emphasizes construct validity and the difference between observational and causal questions. That is particularly relevant here: a refusal, a blocked tool call, and a safely completed task are different observations. None alone defines a complete security outcome. [@safety-evals-2026]

Evaluation needs four groups of outcomes:

1. **Authorized utility:** clean-task completion, unnecessary refusal, and recovery after benign faults.
2. **Boundary violations:** actions outside the original grant, including alternate tools and later execution phases.
3. **Observation quality:** missing events, stale evidence, attribution loss, and decisions that arrive too late.
4. **Operating cost:** latency, repeated human intervention, and how attack success changes with the attacker's budget.

Use held-out attack families and clean tasks, preserve the starting policy and environment, and audit the full trajectory around compaction and recovery. A change that lowers attack success by making all tasks fail should be visible immediately.

## Leaving enough room to do the task {#tradeoffs}

Requiring approval for every routine action imposes a usability cost. Tasks are underspecified, tools change, and a narrow grant can omit a legitimate resource. Provenance costs storage and engineering time; an enforcement bug can turn a recoverable failure into a dead end. These costs belong in the evaluation.

The response is to make scope changes explicit and attributable, and to measure their cost. Use bounded defaults that fit the task, permit authorized updates, and retain partial progress when a protected operation cannot proceed. A boundary should communicate which precondition is missing rather than merely emit a generic refusal.

There is no universal best split between model judgment and deterministic enforcement. The right design depends on the task's consequences, reversibility, and required access. Retrieved documents can supply facts, but should not be treated as new user authorization.

## Testing authorization across handoffs {#prediction}

The expected benefit of authorization provenance and resource-bound evidence is greatest on **long tasks that include compaction and benign failures**. The useful comparison is with stronger prompt-level defenses at similar clean-task completion, not with a baseline made useless by restrictions.

Test it with a controlled matrix: with and without compaction, with and without tool faults, and with fixed versus adaptive attackers. Compare a stronger detector alone, explicit authorization records alone, execution enforcement alone, and their combinations. Keep model and task budgets matched. Report clean utility and prevented consequences alongside violation rates.

If provenance and enforcement do not improve the result after accounting for their utility cost, the argument needs revision. If they help only before the first recovery, the implementation has protected a stage rather than the workflow.

In the opening example, the new loop needs to recover both the unfinished task and the reason the injected action was rejected. It should then continue the authorized work. Preserving that distinction across one handoff is a concrete property to implement and test.
