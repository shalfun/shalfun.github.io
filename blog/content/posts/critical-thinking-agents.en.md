{
  "slug": "critical-thinking-agents",
  "lang": "en",
  "number": 15,
  "date": "2026-01-29",
  "title": "Working with Agents: Verification and Skill Retention",
  "description": "How verification, review cost, and retained understanding interact in agent-assisted work, and what existing productivity and learning studies establish.",
  "category": "Practice",
  "kicker": "Judgment and verification",
  "tags": [
    "Critical thinking",
    "Agents",
    "Anthropic",
    "Addy Osmani",
    "Verification",
    "Cognitive debt",
    "Skill formation",
    "METR",
    "Code review"
  ],
  "thesis": "Delegating production and routine checking can be rational. The capability worth preserving is to define the goal, recognize what the evidence does not establish, and reconstruct enough understanding to change course. Output volume does not measure that capability.",
  "visual_alt": "A task moves from a human expectation through agent output and independent evidence to a decision, with a separate loop for retained understanding.",
  "updated": "2026-12-04",
  "date_event": "Anthropic’s coding-skill formation study",
  "date_source": "anthropic-skill-2026"
}

---

An agent’s proposal can become a premise through repeated summarization. A database design is proposed, a summary calls it the agreed architecture, and later work treats it as a requirement. The design may be reasonable, but the decision and its supporting evidence are no longer distinguishable from the suggestion.

Oversight requires identifying which decisions need independent judgment, what evidence could change them, and whether the team can still obtain that evidence. Routine production and checks can be automated while retained understanding is measured separately from output volume.

## Do not treat agent suggestions as confirmed requirements {#ownership}

Addy Osmani's *Cognitive Surrender* distinguishes handing work to a tool while retaining ownership from accepting its output without an independent view. That is a useful practitioner framing, provided it is not turned into a universal diagnosis of everyone who delegates. [@osmani-surrender-2026]

For a low-consequence choice, accepting a good tool's recommendation without rebuilding every step can be sensible. For an architectural decision that constrains years of maintenance, the cost of being wrong is different. The important property is the ability to challenge or revise the answer when the situation calls for it.

The transition can happen through context. An agent proposes a database design; its summary calls that design “the agreed architecture”; a later agent treats the summary as a requirement. Nobody explicitly chose the tradeoff, yet the output has become a premise. The same happens to a human reader who remembers the conclusion but forgets which assumption supported it.

For consequential decisions, one possible intervention is to record an expectation before reading the proposed answer: a predicted edge case, a binding constraint, or a reason an alternative might fail. Agreement still could be a shared mistake, so this is a starting hypothesis to test, not proof that the human is right.

Ownership also need not mean memorizing an entire codebase. It means knowing which understanding is currently available, which must be rebuilt, and what would justify shipping or changing the result.

## What did the passing test actually check? {#evidence}

Anthropic's verification article advocates end-to-end, property and differential tests, along with evidence tied to a specific commit and review rules that a proposed change cannot quietly rewrite. These are valuable ways to move checking into executable processes. [@anthropic-verification-2026]

Each test still depends on an oracle. An end-to-end test can drive the wrong flow. A property can encode the wrong invariant. A differential test can faithfully preserve a bug in the old implementation. Test generation becoming cheap increases the supply of checks; it does not automatically improve their relationship to the task.

Consider an idempotent payment retry. The implementation mistakenly creates a second ledger entry, and an AI-written unit test asserts that the retry returns the same success message. The test passes. It checked response consistency, not idempotence of the side effect. A state-level invariant and an observed retry through the real interface address a different claim.

For this example, the relevant claim is “retrying request X left one ledger entry in version Y.” Recording the observation, oracle, and known gaps makes the claim inspectable. “Tests passed” omits most of those details.

Multiple reviewers do not remove the oracle problem by multiplication. If all consume the same misleading summary or adopt the same task interpretation, their errors are correlated. Different context, independent fixtures, failure injection and an external reference can add more information than another vote on the same evidence.

## The Claude Code team’s review process {#review}

*How the Claude Code team does code review*, by Addy Osmani, Morgan Westlee Lunt and Qing Wang, describes a process aimed at reducing human time without increasing reverts or incidents. It combines automated review, tests, risk-sensitive attention, staged rollout and recovery. The team reports more merged PRs and a lower revert share over its observed period; that engineering account is not a randomized causal estimate of the review process. [@anthropic-review-2026]

The account also documents rework caused by review findings. A false alarm can make an agent author rewrite code and trigger another review. The article describes an overnight PR that passed through more than 50 review/fix rounds, then changes intended to make review converge: caps, targeted re-review and avoiding repeated findings.

Human review time is therefore only one term:

$$
C_{\mathrm{delivery}}=C_{\mathrm{review}}+C_{\mathrm{rework}}+C_{\mathrm{incidents}}+C_{\mathrm{recovery}}+C_{\mathrm{lost\ learning}}.
$$

The final term is hard to price and should not be invented as a measured number. It matters conceptually because a process can save time today by consuming expertise that tomorrow's reviewers will need.

Revert rates need to be read alongside the total number of changes. In a toy team, doubling changes from 100 to 200 while reducing the revert rate from 10% to 6% raises the number of reverts from ten to twelve. That is not a claim about Anthropic's actual counts. It illustrates why review efficiency, output volume, absolute incident burden and severity should be tracked together.

Recovery capability also affects review policy. Small changes, clear owners, staged deployment, and effective rollback make some errors cheaper to discover after a controlled release. Changes that are difficult to reverse need stricter checks before release. Adopting a similar automated review process requires checking whether the deployment and recovery setup can support it.

## Evaluating delivery speed and skill formation separately {#learning}

Anthropic's January 2026 randomized study recruited 52 mostly junior Python developers unfamiliar with Trio. Participants using a sidebar AI assistant averaged 50% on an immediate comprehension quiz, versus 67% for the hand-coding group: a **17-percentage-point difference**. The roughly two-minute completion-time advantage was not statistically significant. [@anthropic-skill-2026]

This is meaningful evidence for that learning setting. It does not establish that every agent workflow erodes skill, or that a short quiz measures long-term professional competence. The observed interaction styles are also not randomized treatments: participants who asked conceptual questions performed differently, but that association alone does not prove that a particular prompting habit caused the difference.

Anthropic's earlier internal study surveyed 132 engineers and researchers, interviewed 53, and examined usage data. It reports both expanded capability and concern about reduced practice. Its supervision paradox is concrete: the skills needed to judge the assistant may be the skills whose exercise the assistant removes. But the company's self-reported productivity gains are not a population-wide causal effect. [@anthropic-work-2025]

A recent synthesis calls this the stock–formation measurement gap. Usage telemetry can show that existing expertise is being deployed productively while saying little about how future expertise is formed. Controlled learning experiments can measure retention and transfer more directly, but cover narrower settings. These data sources answer different questions. [@stock-formation-2026]

Skill maintenance has an opportunity cost. A useful priority is capabilities that support later judgment, recovery, or adaptation, followed by a check of whether delegation leaves enough practice to maintain them. A task’s traditional place in a job does not by itself establish that practicing it remains useful.

## Effects of interaction design and task type {#counterevidence}

A preregistered study of 704 participants practicing fraction arithmetic tested metacognitive feedback and an effort-based reward. Feedback reduced answer offloading and improved later unaided performance; the reward did not show an effect. The reported odds ratios are not percentage-point gains, and the task is far from professional coding. Interaction design is therefore worth studying as a variable that may affect the result. [@metacognitive-feedback-2026]

AI can explain, quiz, expose alternatives and make previously inaccessible systems understandable. A learner may practice better with a responsive tutor than with no support. An expert can delegate routine implementation and spend the saved time on a harder problem. Whether that happens depends on how the saved attention is actually used.

Productivity claims deserve the same calibration. METR's early-2025 experiment found slower completion among 16 experienced developers working on 246 tasks in familiar repositories, despite their perception that AI helped. That result is tied to its tools, tasks and population. [@metr-productivity-2025]

The February 2026 follow-up explains why its newer estimates became difficult to interpret: some developers and tasks were selected out because participants did not want a no-AI condition, compensation changed, and concurrent-agent work complicated time measurement. The authors call the signal unreliable for estimating the current effect. The original slowdown therefore cannot be directly extrapolated to current tools and workflows. [@metr-update-2026]

These studies do not support a single productivity or deskilling estimate across workflows. Assisted output can improve while learning moves in different directions for different users. Further analysis needs to separate the results of different interaction patterns and tasks; aggregate usage can miss those differences.

## Review capacity and queue growth {#queue}

Osmani's *The Orchestration Tax* argues that parallel agent generation does not create parallel human judgment. This is a useful systems observation even without assuming that all review must stay manual. [@osmani-orchestration-2026]

Take an illustrative workflow producing eight changes per hour. If a quarter require human attention, two reviews arrive per hour. If a reviewer can responsibly complete 1.5, the queue grows by half a review per hour, or four over an eight-hour day. Starting another generation session increases pending work unless some other term changes.

Let `λ` be generated changes per hour, `h` the fraction needing a person and `μ` the sustainable review capacity. A basic stability condition is:

$$
\lambda h<\mu.
$$

This is an average-flow condition, not a full queueing or fatigue model. Bursts, dependencies and service-time variation still matter. Reducing `h` is useful only if reliable checks justify the reduction; simply classifying more changes as “safe” can reduce the review backlog while increasing production failures.

Backpressure can mean reducing scope, batching related evidence, improving the checks that consume attention, or slowing the producer. Review time and time to rebuild context should appear in the work budget. Counting only “agent finished” omits pending review and rework.

## Checking your understanding of a change {#recovery}

Margaret-Anne Storey's cognitive-debt essay emphasizes the shared theory of a program: what it does, why it has its structure and how it can be changed. Code can be readable while this theory is absent from the team. The essay is a conceptual account with a classroom example, not a population estimate of deskilling. [@storey-cognitive-debt-2026]

For an unfamiliar change, understanding can be assessed with bounded tasks: trace an important state transition, predict an edge case before running it, or explain a rejected alternative. These test the ability to use a model of the artifact rather than recognize its explanation.

An agent can help reconstruct that understanding, with its explanation checked against the relevant code, data, or observed behavior. A second paraphrase of the same summary may improve clarity but does not add independent evidence.

For learning, require some retrieval from memory or transfer to a new case. Recognizing an explanation as familiar is weaker than using the idea. For shipping, focus on the properties whose failure would change the decision. These are different activities and need not be performed with identical intensity on every task.

Subjective judgments can also be made more specific. When rejecting a result, record an example, task constraint, visual reference, or executable check that explains what needs to change.

## Testing understanding and judgment on new tasks {#experiment}

A longitudinal study could track both delivery and independent capability. Randomized interaction designs—direct answers, conceptual help, evidence-first review, and prediction before assistance—would allow finer attribution than AI access alone, provided task difficulty and prior expertise are also accounted for.

Evaluate immediate output, delayed unaided retention, transfer to a novel problem, and the ability to find consequential seeded defects. Include a condition where the agent remains available, because rebuilding understanding with assistance is itself a useful capability. Separately record time, review burden, confidence calibration and the assumptions a participant can explain.

At team level, measure time to safely modify an unfamiliar component after a contributor leaves or a model changes. A team may ship more code while becoming less able to understand its existing system, or delegate more while still recovering that understanding quickly. Output and usage logs alone cannot distinguish these cases.

One policy worth testing is to automate routine checks while retaining a small set of demanding judgment exercises. Its effectiveness depends on measured transfer and defect detection, including after a contributor leaves or a tool changes. Continued practice alone does not establish that the required capability has been retained.

In practice, check whether a doubtful premise can still be investigated: locate the relevant code, design a test that distinguishes competing explanations, or find a more reliable source. An agent can help with each step; the decision should follow the evidence from those checks.

*Source note:* An unattributed critical-thinking excerpt also prompted this discussion. Its original title, byline, and URL remain unverified; attribution to Anthropic is therefore unconfirmed. The named research and engineering articles above are cited separately.
