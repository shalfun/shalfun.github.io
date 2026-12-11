{
  "slug": "agent-harness",
  "lang": "en",
  "number": 9,
  "date": "2026-03-24",
  "title": "Agent Harnesses: State, Recovery, and Evaluation",
  "description": "Task state, versioned evidence, and recovery after interrupted agent runs, with controlled experiments for separating model and harness effects.",
  "category": "Systems",
  "kicker": "Long-running agents",
  "tags": [
    "Agents",
    "Harness",
    "Tools",
    "Recovery",
    "Cursor",
    "Anthropic",
    "ShellBench",
    "Delegent"
  ],
  "thesis": "The valuable output of a long-running agent is recoverable, verified progress toward the user's task. A harness should preserve what is required, what has changed, and what evidence remains valid when tools fail, context resets, or work is delegated.",
  "visual_alt": "An execution loop moves from a task contract through an artifact and versioned evidence to a recoverable checkpoint.",
  "updated": "2026-12-04",
  "date_event": "Anthropic’s long-running harness article",
  "date_source": "anthropic-harness-2026"
}

---

Resuming an interrupted agent run requires three pieces of state: the remaining task, the current artifact, and the checks that still apply. A conversation log may contain all three, but recovering them from the log is a separate, fallible operation.

The harness maintains this state around the model’s action loop. As files change, tools fail, and context is compressed, it has to track which work remains valid and where execution can resume.

## Effects of the model, tools, and runtime environment {#system}

Raschka's overview separates the model, control loop, tools, repository context, and continuity mechanisms. This is a helpful decomposition because “the agent failed” is otherwise too vague to diagnose. A model may misunderstand a tool, a tool may return malformed output, or the harness may silently drop the observation. Those are different interventions. [@raschka-harness-2026]

The same prompt and model can behave differently when one system provides accurate file state and another provides stale excerpts. Yet that does not imply that an arbitrary harness can make arbitrary models interchangeable. Interface design can expose a capability; it cannot assume the capability exists.

An agent run can be described by a tuple: model and settings, task contract, tools and permissions, context policy, execution environment, budget, and evaluator. Changing any component changes the experiment. Product comparisons usually change several at once.

## Keep task requirements separate from the execution plan {#contract}

The task contract is a compact record of what must be delivered and which constraints matter. It is distinct from the agent's current implementation plan.

Suppose the task is to add caching to an API while preserving its response semantics. Replacing the request path may be a sensible plan. Returning a fast response with different pagination, stale permission checks, or changed error codes still fails the task. The speedup does not erase those constraints.

A useful contract records the required additions, preservation constraints, acceptable side effects, and concrete completion evidence. The plan can change when new information arrives; the contract changes only through an attributable task update. A tool result can reveal a constraint or a fact, but should not impersonate a new user instruction.

For this example, a compact contract is sufficient: supported requests return equivalent results, authorization remains effective, invalidation follows the declared policy, and the latency comparison names the workload. These conditions identify failures that a latency-only evaluation would miss.

Anthropic's long-running app work describes decomposition and structured handoffs between planning, generation, and evaluation. It also discusses the cost of resets and the weakness of uncalibrated self-evaluation on subjective design. Task state and check results need to be carried correctly across sessions. [@anthropic-harness-2026]

## Evidence should name the artifact it checked {#evidence}

Here is a common failure sequence: tests pass, the agent makes one last edit, and the final response says “tests passed.” The sentence is historically true. It may no longer support the delivered artifact.

Evidence can be stored as `(artifact version, environment, check, result, time)` and invalidated when a relevant dependency changes. This lets the next process distinguish a supported claim from something that used to be true. It also avoids rerunning unrelated checks merely because a file changed.

| Event | Artifact state | What may be claimed |
| --- | --- | --- |
| Build passes on version A | A checked | A built in that environment |
| Version B changes an article title | B differs from A | Unrelated results may remain relevant; affected links need checking |
| Version C changes navigation logic | C differs from checked versions | Old navigation results do not establish C's behavior |
| A process exits without a result record | Outcome unknown | Neither success nor failure has been established |

Which checks need rerunning depends on the dependencies affected by the change. If a change cannot affect a numerical kernel, repeating a costly kernel test adds little. If it changes the identifier a language switch depends on, a cheap browser check is directly relevant.

The security version is sharper: evidence that authorizes a protected action must bind to the resource and constraints involved. Recent work on obligation-preserving recovery shows why an earlier check may no longer authorize the new operation after a workflow changes. [@recovery-security-2026]

## A timeout is not a terminal task state {#retry}

A request times out. There are at least three possibilities: the operation never started, it is still running, or it completed and the response was lost. Retrying all three in the same way is a reliability bug.

For a read, a duplicate call may only waste time. For an operation with side effects, a duplicate can change the result. Useful tools expose operation identifiers, status queries, and idempotency where appropriate. The harness should distinguish “failed,” “pending,” and “unknown outcome” instead of forcing every observation into success or failure.

Consider a toy job that generates a report. The first request returns an operation ID, then the connection drops. The next step should query that operation. Starting another job may duplicate expensive work; assuming completion may deliver nothing. If the process is unrecoverable, the harness needs enough saved inputs and output provenance to restart deliberately.

Retries also need a budget and a reason. A transient service error may justify a retry; repeating the same malformed arguments does not. A bounded retry policy can escalate to another implementation, preserve partial progress, or report the specific missing precondition. “Keep going” is not a substitute for classifying the failure.

## What to save in a checkpoint {#checkpoint}

A useful checkpoint answers: what is the task, which artifacts are authoritative, what has been verified, what is still uncertain, what is currently running, and what is the next action with a plausible chance of progress?

It should not merely retell the conversation. A readable summary can still omit the file path, active job ID, or reason a proposed change was rejected. Conversely, copying the entire log can bury the few facts the next execution needs.

Cursor's account of harness iteration provides a useful warning against equating a more expensive context mechanism with a better result. In one reported experiment, using a more expensive summarization model produced negligible quality gains at a cost they did not consider worthwhile. The same article separates offline evaluations from online signals such as retained code, while acknowledging these are proxies for usefulness. [@cursor-harness-2026]

A checkpoint can be evaluated through **resumption performance**: interrupt at a random point, then check whether the next process uses the right version, retains the constraints, and avoids repeating completed work. Summary fluency is only useful insofar as it supports those outcomes.

## Multi-agent delegation and context management {#delegation}

Delegation can shorten the critical path and reduce the context each worker needs. A worker solving one bounded problem does not need every low-level detail from every other branch. A coordinator can retain decisions and interfaces without carrying every intermediate trace.

Cursor's swarm report argues for this division and documents the costs: conflicting design assumptions, shared-file contention, merge problems, and growing coordination machinery. Its model comparisons also have prompt-tuning limitations. It is an engineering case study, not a universal law that more workers yield more progress. [@cursor-swarm-2026]

A delegated task’s result should identify the examined inputs, changed artifacts, check results, and remaining uncertainty. A reply saying “looks good” saves context but leaves the coordinator to reconstruct the evidence. Integration and the final task contract still belong to that coordinator.

Delegent explores another division: a frontier model remains responsible while smaller local models do focused legwork. Its reported savings concern frontier-model usage. Local hardware, energy, latency, and integration effort do not disappear because they are outside that billing line. [@delegent-2026]

The total cost can be divided into:

$$
C_{\text{total}}=C_{\text{lead}}+C_{\text{workers}}+C_{\text{coordination}}+C_{\text{rework}}+C_{\text{infrastructure}}.
$$

Delegation helps when the saved expensive work exceeds the added terms at comparable delivered quality. It can lose on tightly coupled tasks where every worker needs the same context and every change invalidates another worker's assumptions.

## Comparing model and harness contributions separately {#counterevidence}

The slogan is stronger than the evidence. ShellBench's November study compares 12 models, five harnesses, and three reasoning settings on a 100-task suite. Its aggregate analysis finds that model choice explains more performance variation than harness choice, while individual model–harness interactions still matter. Only a subset of tasks is designated for public release, which limits independent inspection of the full suite. [@shellbench-2026]

That does not contradict a successful harness intervention. A carefully matched tool interface might substantially help one model while the average difference among mature harnesses remains small. Conversely, a weak model may remain weak under every tested wrapper.

A crossed evaluation can separate the effects: run each model with each harness on the same tasks, match budgets and tool access, and record which prompts or components were tuned for each model. The interactions matter alongside the averages. Changing both pieces at once leaves the attribution unresolved.

Operating conditions need equal attention. Anthropic's infrastructure study changes resource headroom while holding model, harness, and tasks fixed. It finds changes in both infrastructure failures and which strategies can succeed. The reported effect size depends on the benchmark and resource range; it is not a universal correction factor for agent scores. [@infra-evals-2026]

A small loop with well-specified tools provides a useful baseline. Planners, reviewers, and memory services each add state that must remain consistent. Their value can be measured against the particular failures they are intended to address.

## Evaluating recovery with fault injection {#faults}

Recovery evaluation needs controlled interruptions that resemble the intended deployment. A clean benchmark measures ordinary execution; it provides little evidence about how much valid work survives a failure.

Inject a tool timeout, truncate an observation, restart after an artifact write, invalidate a cached file, or interrupt just after a test passes. The fault should be logged by the evaluator so that a model's response can be attributed to a known event. Start with faults that reflect the intended deployment rather than an arbitrary pile of adversarial surprises.

Measure completed tasks with valid evidence, duplicated side effects, lost work, time to resume, and additional compute. Also inspect whether the agent preserves scope during recovery. Finishing faster by dropping a required check is not a successful repair.

A useful dashboard separates model reasoning errors, invalid arguments, tool transport failures, environment limits, stale state, and evaluator uncertainty. These categories can interact, but collapsing them into “agent failure” hides the component that needs work.

## When the extra state machinery earns its cost {#prediction}

One hypothesis is that explicit state and evidence management become more useful as a task crosses more tool calls and context boundaries. Short clean tasks may show little benefit. An interrupted run is the stronger test because it asks another process to use what the first one left behind.

Compare a baseline loop against a harness with versioned evidence, resumable operations, and structured checkpoints. Hold the model and allowed actions fixed. Evaluate short and long tasks, both clean and interrupted. Include the extra bookkeeping cost and any regressions on simple work.

If the stronger state machinery does not improve completion under those conditions, or costs more than the failures it prevents, use the simpler system. If it helps only when human operators repair the checkpoint, the recovery claim is incomplete.

A successful recovery preserves the connection between the delivered result, valid checks, and the original constraints. Completion rate, recovery latency, and bookkeeping cost provide concrete criteria for comparing harness designs.
