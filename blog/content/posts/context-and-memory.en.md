{
  "slug": "context-and-memory",
  "lang": "en",
  "number": 5,
  "date": "2026-04-03",
  "title": "Long Context and Agent Memory",
  "description": "Long context holds more information; agent memory also needs to handle corrections, expiry, and deletion. KV costs, memory layers, and evaluation methods explain the differences.",
  "category": "Systems",
  "kicker": "State & retrieval",
  "tags": [
    "Long context",
    "Memory",
    "Attention",
    "RAG",
    "DeepSeek",
    "Kimi",
    "GLM",
    "MiniMax",
    "ERNIE",
    "Meta Muse",
    "OpenAI",
    "Gemini"
  ],
  "thesis": "Context capacity, evidence retrieval, and correct state use are separate abilities. A useful memory system manages which facts remain valid, why they are believed, and when they should influence an action.",
  "visual_alt": "A long context window feeds current working state and external memory with source, version, and retrieval information.",
  "updated": "2026-12-04",
  "date_event": "Letta’s agent memory analysis",
  "date_source": "letta-memory-2026"
}

---

At 09:00, a user sets a project budget to 100,000. At 10:30, they explicitly replace it with 60,000. At 11:00, a tool returns a quote for 80,000. The user asks whether the proposal is within budget.

Even with all three numbers in context, the model needs to identify **the current budget**. The limit changed from 100,000 to 60,000. A quote for 80,000 does not change that limit. Memory needs to retain the update relation.

## Capacity, retrieval, and use {#three-capabilities}

Long-context evaluation usually needs to separate three capabilities:

1. **Capacity:** the implementation accepts a sequence of that length.
2. **Retrieval:** the model can locate a relevant item inside it.
3. **Use:** the model can combine the relevant evidence, resolve its status, and make the correct decision.

Lost in the Middle demonstrates position-sensitive use of evidence in the models studied. RULER broadens evaluation beyond a single needle through multiple retrieval targets, tracing, and aggregation. These works do not establish the same failure curve for every current model; they establish why nominal length and effective use must be evaluated separately. [@lost-middle] [@ruler]

The budget example already asks more than a single-fact retrieval test. Adding four more relevant facts and a second correction makes the gap wider. Varying these operations tests state use; adding context padding tests capacity. The two measurements address different properties.

## The cost of KV storage and history access {#attention-evolution}

For a conventional KV cache, an approximate storage cost is:

$$
M_{\mathrm{KV}}\approx 2LBSH_{\mathrm{KV}}d_hb.
$$

`L` is the number of layers, `B` batch size, `S` cached sequence length, `Hkv` KV-head count, `dh` head dimension, and `b` bytes per element. The factor 2 represents keys and values. This estimate omits metadata, allocator overhead, and temporary buffers; compressed or hybrid architectures require a different calculation.

For 32 layers, one sequence, 128,000 tokens, 8 KV heads, head dimension 128, and two-byte elements, the cache is about **16.8 GB in decimal units**. That is for the cache alone. Multiple concurrent long requests multiply the cost even before considering model weights.

This pressure explains several architectural directions. They solve related but different problems:

| Direction | Mechanism | Resource reduced | Information tradeoff to inspect |
| --- | --- | --- | --- |
| KV-head sharing / latent KV | Share heads or store a compressed latent | Cache per token | How much head-specific information can be reconstructed |
| Local + global attention | Keep local access and periodic global access | Some attention work or stored history | Which long-range dependencies reach a global layer |
| Recurrent / linear attention | Maintain a bounded state rather than every KV pair | Sequence-dependent state | What the fixed-size state loses or overwrites |
| Sparse selection | Score or select a subset of past tokens or blocks | Expensive attention over all history | Whether the selector misses the decisive evidence |
| Hierarchical compression | Compress distant history more heavily | Cache and long-range attention cost | Whether fine-grained details survive compression |

DeepSeek-V2’s MLA directly addresses KV storage; DeepSeek-V3 combines that lineage with MoE, routing changes, and MTP. MoE changes per-token parameter activation, while MLA changes attention state—one does not substitute for the other. DeepSeek-V3.2 adds sparse attention, and GLM-5 also adopts DSA. [@deepseek-v2] [@deepseek-v3] [@deepseek32] [@glm5]

DeepSeek-V4 describes compressed sparse attention and more heavily compressed attention, with local access retaining finer details. MiniMax-01 and M1 combine efficient recurrent-style attention with full-attention components; MiniMax Sparse Attention emphasizes blockwise selection and kernel co-design. Kimi K3 uses repeating groups of three KDA layers and one gated MLA layer, plus a final global layer. These designs reduce state storage while retaining different levels of access to history. [@deepseek-v4] [@minimax01] [@minimax-m1] [@minimax-sparse] [@kimi3]

ERNIE 5.5 Flash Base combines multiple efficiency mechanisms, including hybrid attention and VHA. VHA’s linear mixing explores head diversity without simply increasing stored heads. OpenAI’s gpt-oss card discloses alternating attention patterns, but those details should not be projected onto proprietary GPT models. [@ernie55] [@ernie-vha] [@gpt-oss]

Each state representation also defines an access policy. Compression changes what survives; recurrence changes what can be overwritten; sparse selection changes what gets read. Loss of task-relevant distinctions needs to be measured at each stage, because a downstream reasoner may have no way to reconstruct it.

## Memory layers and update rules {#memory-policy}

A practical agent often needs several memory layers:

| Layer | Useful contents | Typical lifetime | Main failure |
| --- | --- | --- | --- |
| Current context | Immediate evidence and active reasoning | A request or working session | Attention dilution, stale instructions |
| Working state | Goals, constraints, unresolved issues, artifact status | A task | A summary drops a binding condition |
| External records | Versioned facts, documents, past events | Across sessions | Bad retrieval, stale writes, wrong permissions |
| Learned parameters or neural memory | Generalized behavior or compressed experience | Model-dependent | Hard-to-audit updates and interference |

MemGPT makes movement between memory tiers part of the agent’s control problem. Anthropic’s context-engineering discussion includes compaction, structured notes, and sub-agent patterns. Titans studies a different mechanism: updating a neural-memory module at test time. Saving a summary for retrieval, updating a recurrent hidden state, and updating memory parameters are not the same operation. [@memgpt] [@anthropic-context] [@titans]

Retrieval-augmented generation can bring an old document back into context, but retrieval alone does not determine whether it remains authoritative. A policy still needs to decide what to write, how to merge changes, when to retrieve, and what to remove.

## Remembering a correction {#versioned-state}

Return to the budget example. Compare three simple storage policies:

{{widget:memory}}

The first-summary policy retains a real fact that is no longer valid. The recent-window policy retains the quote and question but loses the budget. A versioned record can preserve the correction and its relation to the old value.

A minimal fact record might look like this:

```json
{
  "entity": "project:A",
  "field": "budget_limit",
  "value": 60000,
  "source": "user-message:10:30",
  "valid_from": "10:30",
  "supersedes": "user-message:09:00",
  "status": "confirmed"
}
```

This small schema separates the value from the event that made it valid. A real implementation would also need dated timestamps, time zones, currency, access control, and deletion semantics. Those fields and semantics depend on the application; this record is only a minimal example.

“Latest wins” is insufficient. A retrieved document dated later than a user instruction might discuss another project. A quoted passage may describe a hypothetical limit. A tool output may be incomplete or untrusted. An explicit correction from an appropriate source can supersede a fact; arbitrary recency should not.

This puts a lot of responsibility on the writer. Merge two projects by mistake, and a perfectly good retriever will faithfully bring back the wrong state. Attaching the original source to consequential updates makes an incorrect merge traceable and reversible.

## Keep constraints and update relations in the summary {#decision-preserving-compression}

A readable summary can still omit a constraint that determines the answer. Task summaries need to retain information that affects subsequent actions.

In the budget case, retaining 100,000 and 60,000 without the correction relation is insufficient. For a coding task, “tests run” is less useful than which commit they tested, which tests failed, and whether the artifact changed afterward. For a research task, a conclusion without its date and scope can become misleading when new evidence arrives.

A conceptual objective for a compressed state `M(H)` is to reduce downstream decision loss relative to the full history `H`:

$$
\mathbb E_{q\sim\mathcal Q}
\left[\ell\bigl(a(M(H),q),a^*(H,q)\bigr)\right].
$$

Here `Q` is the distribution of future questions and `a*` the appropriate action given the full evidence. This is an explanatory formulation, not a benchmark result. The difficulty is that future questions are partly unknown. No finite summary can preserve every possible detail.

One implementation is a compact working state backed by recoverable evidence. It can be optimized for likely next decisions without pretending to anticipate every future question. When the state cannot justify an answer, the system needs a path back to the original material.

## Persistent agents make memory observable {#frontier-memory}

Gemini 1.5’s report demonstrates a major expansion in the amount of multimodal context that can be supplied. This gives the model access to more evidence; it does not, by itself, define a cross-session write, revision, or deletion policy. [@gemini15]

Meta’s Muse Wonder announcement explicitly describes Active Memory across conversations and Active Focus on ongoing goals. That is relevant evidence about the product contract. It does not disclose whether storage uses retrieved text, summaries, learned state, or a combination. Muse Spark Open’s million-token context specification is a different kind of claim. [@muse-wonder] [@muse-open]

The distinction matters for how systems are evaluated. A product promising to remember a preference should be tested for whether a correction takes effect, whether a deleted preference returns through a derived summary, and whether one project’s information leaks into another. These are state-management tests, not merely larger needle-in-a-haystack tasks.

Summaries also become stale. If a tool changes a file after a summary was written, the next action needs to check the file version before relying on the recorded test results.

## Memory moves compute across time {#offline-memory}

Memory preparation can also be treated as **test-time compute paid before the test**. Organizing yesterday’s evidence may save tomorrow’s search or prevent a repeated mistake. But the saving has to happen often enough to repay the organization cost.

Anthropic's November 2026 memory report separates in-session notes from offline organization, which it calls dreaming. It describes checking a mistaken game note against the original transcript and building wikis over larger document collections. Its comparisons also show a useful negative result: a wiki did not clearly help when a task's evidence could be found in one document, and one wiki became larger than its source documents. More memory processing did not automatically produce a better abstraction. [@anthropic-memory-2026]

Let `Cbuild` be the cost of building a memory representation and `ΔCquery` the saving on each future query, in the same units. Ignoring maintenance and accuracy changes, the investment breaks even when:

$$
Q\,\Delta C_{\mathrm{query}}>C_{\mathrm{build}}.
$$

If organization costs 20 compute units and saves 0.5 per query, more than 40 comparable queries are needed. A frequently reused project can justify that cost. A one-off task may not. Real accounting must add refresh, deletion, storage and the cost of wrong decisions. A cached misunderstanding can be cheap to retrieve and very expensive to use.

Choosing what to keep requires estimating what later tasks will use. Letta's public essay argues that context assembly, compaction and state ownership belong to the harness; retrieval alone cannot control all of them. This describes an architectural responsibility; it does not establish the superiority of a particular product. A perfectly competent search component can still sit inside a memory system that loads stale instructions at the wrong priority. [@letta-memory-2026]

This also limits “just remember failures.” A successful trajectory can teach an invariant worth preserving; a failed one can contain a false diagnosis. The memory report's interventions found that forcing a failures-only rule could reduce the gains of stronger models. The right object to preserve is supported knowledge useful for future decisions, with enough provenance to revise it. [@anthropic-memory-2026]

## Deleting memory from summaries, indexes, and caches {#memory-deletion}

Suppose a preference appears in a raw conversation, a summary, a vector index and a preloaded profile. Deleting the profile entry while leaving the summary eligible for retrieval can make the preference reappear at the next consolidation. No component has to be malicious; a locally sensible write rule is enough.

The November *ForgetMeNot* preprint audits memory behavior using synthetic personas and distinguishes visible notes, observed recall and deletion behavior. Its evidence is behavioral and configuration-specific, rather than direct inspection of proprietary storage. That is exactly why a memory evaluation should specify what the interface claims to delete and which paths can still supply the information. [@forgetmenot-2026]

Deletion and supersession events need to reach every process that can write memory back. Evidence retained for an authorized audit may have a different status from information allowed to influence future answers. The product contract determines whether the raw records must also disappear; the implementation then has to carry that decision through every derived view.

The benefit of invalidation and provenance can be tested against a baseline that simply retrieves more text. Keep the corpus fixed, introduce corrections and deletion requests, and test later decisions at the same retrieval budget. If a large unversioned context handles those changes just as well, the extra state machinery may not be worth maintaining.

## Counterfactual tests for useful memory {#memory-evaluation}

A minimal counterfactual test changes only the correction: 60,000 becomes 90,000. The decision about the 80,000 quote should flip. Wording, history length, and distractors stay comparable. A system that keeps its answer may be relying on stale state or failing to use the new evidence in its decision.

Use several intervention families:

- **Position:** move the evidence without changing its content.
- **Revision:** add a valid correction and preserve the old record.
- **Entity separation:** interleave two similar projects with different constraints.
- **Temporal validity:** distinguish “used to be,” “is now,” and “will become.”
- **Deletion:** remove a fact and check indexes, summaries, and caches for reappearance.
- **Authority:** introduce a contradictory quote or tool result that should not override a confirmed instruction.

Measure extraction precision, retrieval recall, state-update correctness, and final decision accuracy separately. Add latency and storage cost. A single end-to-end score is useful for acceptance, but the intermediate measures identify which component needs repair.

For long-context architectures, run these tasks at increasing length and at fixed latency or cost where possible. A model may accept more tokens while becoming too expensive to use interactively. An efficient sparse or recurrent design may succeed on many tasks yet miss exactly the detail a particular application needs.

In the original example, the quote must be rejected because the valid limit is 60,000. After an authorized change to 90,000, it should be accepted. This test measures whether the memory system applies updates to later decisions, rather than only retrieving the numbers.
