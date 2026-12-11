{
  "slug": "dflash",
  "lang": "en",
  "number": 12,
  "date": "2026-02-05",
  "title": "DFlash: Parallel Drafting and Serving Cost",
  "description": "DFlash’s Llama comparison includes a run with lower acceptance than EAGLE-3 and higher speed. Block drafting helps explain why.",
  "category": "Inference",
  "kicker": "The economics of a draft",
  "tags": [
    "DFlash",
    "DFlash 2",
    "Speculative decoding",
    "Block diffusion",
    "EAGLE",
    "NarrowSpec",
    "DFly2",
    "SGLang",
    "Inference cost"
  ],
  "thesis": "A useful draft maximizes committed target tokens per unit of round time under the required sampling behavior and serving constraints. DFlash attacks serial draft latency; DFlash 2 repairs dependencies cheaply. Acceptance length matters only together with the work needed to obtain and verify it.",
  "visual_alt": "A target supplies hidden features to parallel masked draft positions; verification commits a prefix and its correction, with time divided by accepted output.",
  "updated": "2026-12-04",
  "date_event": "DFlash paper",
  "date_source": "dflash-paper-2026"
}

---

DFlash’s Llama serving comparison reports **shorter average acceptance than EAGLE-3 alongside higher throughput**. The two methods spend different amounts of time proposing and verifying tokens, so acceptance length alone does not predict their relative speed.

The relevant objective is committed tokens per unit of round time. Longer acceptance improves throughput only if it compensates for the added drafting, verification, and runtime overhead.

DFlash removes serial neural passes from drafting; DFlash 2 restores some token dependence through cheaper operations. The following analysis follows that tradeoff through the papers and public code. Benchmark numbers are reported by the authors; the arithmetic examples are cost estimates, not reproductions.

## The serial dependency DFlash removes {#mechanism}

Conventional speculative decoding uses a cheap model to propose several tokens, then verifies them together with the target. If the drafter itself generates those tokens autoregressively, the proposal stage still contains several dependent neural-network passes. A cheap pass repeated many times can become the critical path.

DFlash uses a small block-diffusion drafter conditioned on target hidden features. Target prefill supplies the initial token and feature context; subsequent verification supplies the next round's context and anchor. Features from multiple target layers are concatenated and projected into the drafter, which injects this conditioning through the KV side of each draft layer. An anchor token followed by masked positions is processed in parallel to propose a block. [@dflash-paper-2026]

DFlash proposes a block with a **single neural forward pass over the masked block**, rather than an iterative denoising chain. The target remains an autoregressive model and retains the verification role. DFlash uses a parallel model as a proposal mechanism; it does not replace the target distribution with an independently decoded diffusion answer.

Training samples anchor positions, masks the remaining draft positions, and restricts access so that future target tokens or other training blocks cannot leak answers. The frozen target embedding and output head are shared with the draft model. Early positions receive more weight in the loss because failure at an early position discards the later draft suffix.

This weighting follows the prefix structure of verification. Position ten can be perfectly predicted and still contribute nothing this round if position two is rejected. Improving an early position can make several later positions usable at once.

## Round time and per-token latency {#round-cost}

Let `A` be the number of tokens committed by a verification round, including the bonus or correction token, and let `τ = E[A]`. For a draft of `γ` tokens, the usual range is `1 ≤ τ ≤ γ + 1`. Over many rounds, a useful approximation is:

$$
\mathrm{TPOT}_{\mathrm{spec}}\approx\frac{\mathbb{E}[T_{\mathrm{draft}}+T_{\mathrm{verify}}+T_{\mathrm{overhead}}]}{\mathbb{E}[A]}.
$$

This is the ratio of accumulated time to accumulated tokens, not the mean of per-round ratios. Prefill, scheduling and queueing need separate treatment for full request latency.

Suppose ordinary target decode costs one time unit per token. A draft committing five tokens in a 1.5-unit round yields 3.33× speedup in the toy model. Another commits eight but takes 2.8 units, yielding only 2.86×. The added acceptance length did not offset the longer round time.

{{widget:round-cost}}

The prefix identity also explains the training emphasis:

$$
\mathbb{E}[A]=1+\sum_{i=1}^{\gamma}P(\text{the first }i\text{ draft tokens are accepted}).
$$

No independent, constant acceptance probability is required for this identity. Language-model errors are highly position- and context-dependent. Improving early prefix survival can increase the value of every later slot, while improving a rarely reached suffix may barely change output throughput.

Increasing block size improves throughput only if the additional accepted prefix compensates for the longer round time. Parallel prediction removes serial draft passes, but attention, logits, KV access, and target verification still grow.

## Measured DFlash and EAGLE-3 performance {#measured}

The following comparison is from DFlash v1, Table 4: Llama-3.1-8B-Instruct on GSM8K, one B200, SGLang with FlashInfer, **Spec-v1 without overlap**. The draft training data are UltraChat and ShareGPT; the comparison uses the official EAGLE-3 checkpoint. The AR baseline reports 249 tokens/s at concurrency one and 5,349 tokens/s at concurrency 32. [@dflash-paper-2026]

| Method | Proposal shape | Reported mean τ | Speedup at concurrency 1 | Speedup at concurrency 32 |
| --- | --- | --- | --- | --- |
| EAGLE-3 | Tree size 60 | 4.55 | 1.9× | 0.6× |
| DFlash | Block size 10 | 4.32 | 2.4× | 1.6× |

The reported `τ` is an average for the row, not a separately measured value at every concurrency. Tree size and block size are different structures, so equalizing their numeric values would not equalize verification work.

The table shows that **a small acceptance disadvantage can be outweighed by lower proposal and verification cost in this setup**. The multiplier depends on the backend and execution path as well as the draft architecture.

The paper's Qwen serving table uses FA4 and overlapping Spec-v2 instead. Its Qwen3-8B Math500 example reports 5.1× at concurrency one and 2.8× at concurrency 32. Other reported speedups use Transformers on H200. Combining those tables into a single architecture-only speedup would discard the backend differences that make the result interpretable.

The draft-depth ablation makes the same point at a smaller scale: a five-layer draft can beat an eight-layer draft despite accepting less. The best drafter under a token-prediction metric need not be the best speculative system.

## Exact correction needs the proposal you actually sampled {#correctness}

For stochastic decoding, a draft token drawn from `q` can be accepted with probability `min(1, p/q)`, where `p` is the target distribution under the realized prefix. On rejection, sample from the normalized positive residual:

$$
r(x)=\frac{[p(x)-q(x)]_+}{\sum_z[p(z)-q(z)]_+}.
$$

The proof relies on using the actual proposal distribution and matching the intended target sampling transforms. Temperature, truncation and conditional path selection are part of that distribution, not implementation decorations. Mathematical distribution preservation also does not imply bitwise equality across kernels or precisions.

The inspected public implementation has distinct greedy-prefix and stochastic rejection paths. The stochastic path compares a uniform draw times `q` with `p`, constructs the positive residual, and supports sparse proposal candidate indices. After rejection it crops the draft state to the committed prefix. This is a code-path analysis; sampling correctness has not been experimentally tested for this article. [@dflash-code-2026]

This matters for DFlash 2. Once a path selector changes which tokens are proposed conditional on a predecessor, passing the old independent logits to the verifier would use the wrong `q`. The inspected selector records the conditional proposal row associated with the selected predecessor. Backend ports must preserve this logic, including the handling of proposal distributions.

Greedy agreement is a useful regression test, but it does not establish stochastic correctness. A serious sampling test should include deliberately small categorical distributions with analytically known answers, truncation edge cases, repeated rejection, and cache alignment across rounds.

## DFlash 2: Path Selector and local convolution {#dflash2}

Parallel draft positions are fast, but they can produce individually plausible tokens that form an implausible sequence. The DFlash 2 authors quantify this opportunity on Qwen3-4B/GSM8K: top-one acceptance is 4.27, while an oracle choosing among the top 16 candidates reaches 6.79. The oracle number is headroom, not achieved inference performance. [@dflash2-2026]

Their path selector scores adjacent candidate pairs with a unary score and a low-rank compatibility term:

$$
S_t(a,b)=U_t(b)+\left\langle A(a)\odot H(h_t),B(b)\right\rangle.
$$

The implementation described in the article uses 16 candidates per position and 256-dimensional embeddings. Pair scores are computed in parallel; a cheap sequential walk then selects or samples a path through those scores. There is still sequential work. What remains parallel is the expensive neural computation, rather than every operation whatsoever.

The second change is a two-tap dynamic depthwise convolution over block-local features. It adds short-range dependence to address suffix quality without carrying a new persistent state between blocks. This is a useful division of labor: the neural drafter builds candidates in parallel, local mixing improves their features, and a lightweight selector enforces some sequence consistency.

For Qwen3.5-4B, the author table reports mean `τ` rising from 4.92 to 5.97 with about 1.3% additional cycle overhead. A first-order ratio, `(5.97 / 4.92) / 1.013`, is about 1.20. That is an illustrative derivation from the reported aggregates, **not an independently measured service speedup**; ratios of averaged metrics also need care. The overhead measured for a small model cannot simply be transferred to a 27B model, Meta Muse, or another accelerator.

DFlash 2 separates dependencies that require a neural pass from those a small local operation can represent. This offers an intermediate point between independent parallel predictions and fully autoregressive drafting.

## The next bottlenecks: width, historical state, and hardware {#neighbors}

Reducing serial draft latency increases the relative importance of other costs. Width, history access, and feature selection put pressure on different parts of the same round.

**Draft width.** NarrowSpec questions whether the draft hidden width must match the target. It studies half- and quarter-width drafts and folding an output adapter into the output projection. Its tested targets include Qwen3-8B in NVFP4 and GPT-OSS-20B in MXFP4 on specified B200/GB10 configurations. The mechanism is attractive because it reduces draft work rather than only increasing acceptance, but the reported scope is two targets and particular precisions. [@narrowspec-2026]

**Draft KV.** A small dense drafter can become a state and bandwidth problem next to a target with compressed or sparse attention. DFly2 addresses this mismatch by reusing target KV and query-selected positions on its studied sparse targets. “The drafter is smaller” is not enough if its context state grows faster than the target's. These results do not imply identical gains for a dense target or an unchanged implementation. [@dfly2-2026]

**Feature selection.** DynaDFlash adds adaptive feature projection. Its overall acceptance improvement is not statistically significant; it reports roughly 5% higher acceptance on a 700-prompt math evaluation and 4.1% throughput gain on a subset. These results do not yet establish a consistent serving benefit from adaptive feature projection. [@dynadflash-2026]

Hardware then changes the preferred operating point. The current project README warns that quantized MLX matrix multiplication can become less efficient at larger verification widths and recommends small blocks, at most five in that setup. A single-pass draft does not eliminate a poor target kernel shape. Backend and checkpoint support also differ between DFlash and DFlash 2. [@dflash-readme-2026]

High concurrency alone is not a reason to rule speculation out. MagicDec shows why long-context KV traffic can keep decode memory-bound even with large batches. Conversely, an efficient short-context target under saturation can leave little room for draft overhead. Context length, target architecture, batch and kernel shape belong in the same experiment. [@magicdec-blog]

## Matching draft training to serving configurations {#training}

Target-feature conditioning creates a coupling to the target checkpoint and the selected feature layers. Hidden-state extraction, training caches, output projections and precision choices all have costs. A target update may require validating or retraining the draft; a good acceptance number for an older target does not guarantee compatibility with its successor.

The original paper's block-size ablation also warns against treating the training/inference boundary as arbitrary. A draft trained at block 16 can work reasonably at block eight, while training at eight and asking for 16 at inference fares worse. Later positions must have learned to use the available conditioning; adding masked slots does not supply that training.

Draft training and online serving need to be designed together, with distinct roles. Features, depth, width, block curriculum, and loss determine what the draft learns. Block size and the serving policy determine where it runs profitably. A scheduler cannot recover a suffix that the draft was never trained to predict.

## Deployment evaluation {#experiment}

A deployment evaluation should compare AR, EAGLE-style drafting, DFlash and DFlash 2 with a fixed target checkpoint, sampling policy, precision and tokenizer. Disclose any required target kernel changes. Sweep prompt length, output length, concurrency and block size on the actual deployment hardware.

Measure quality or sampling agreement separately from TTFT, TPOT, tail latency, completed-request throughput, peak memory and GPU-seconds per completed task. Profile draft, verification, sampling, cache handling and scheduling separately. Include a no-speculation choice in the sweep; an adaptive controller should be allowed to decide that speculation loses.

For sampling, verify actual conditional proposal probabilities and rejection behavior. For economics, amortize draft training and feature-cache costs over expected usage. For service claims, compare under the same latency objective: higher saturated throughput and lower interactive latency are related and need to be measured separately.

A 3× throughput gain at the same occupied device capacity can mean roughly one-third the GPU time per token in that measured regime. It does **not** by itself mean one-third the FLOPs, one-third the energy, or a provider lowering its API price. The proposal may add arithmetic while making better use of otherwise idle compute or memory bandwidth.

Draft selection depends on the target and serving regime. Narrower drafts, sparse history access, and local dependence repair address different terms in the round cost. Their combined effect should be measured as verified output per unit of total round time.
