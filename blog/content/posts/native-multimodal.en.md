{
  "slug": "native-multimodal",
  "lang": "en",
  "number": 4,
  "date": "2024-05-16",
  "title": "Native Multimodality: Representations, Objectives, and Routing",
  "description": "How input representations, shared parameters, training objectives, and output pathways affect multimodal learning and inference.",
  "category": "Multimodality",
  "kicker": "Sharing & specialization",
  "tags": [
    "Native multimodal",
    "Chameleon",
    "Transfusion",
    "GPT-4o",
    "Gemini",
    "Meta Muse",
    "Kimi",
    "DeepSeek",
    "ERNIE"
  ],
  "thesis": "A multimodal architecture needs evaluation of how parameter sharing affects cross-modal reasoning, which information separate pathways preserve, and how training objectives and scheduling coordinate these requirements.",
  "visual_alt": "Text, vision, and audio enter a shared model whose representation, training objective, and routing remain distinct design choices.",
  "updated": "2026-12-04",
  "date_event": "Chameleon paper",
  "date_source": "chameleon"
}

---

Native multimodality involves several distinct choices: how modalities are represented, where parameters are shared, which objectives train them, and how outputs are produced. These choices affect information retention, gradient interference, and inference cost.

An image encoder can be trained end to end; one Transformer can support different objectives; image understanding can coexist with text-only output. Each choice deserves its own explanation.

## Representations, training, objectives, and routing {#four-questions}

The architecture can be analyzed along four axes:

| Axis | What to inspect | What the answer does not automatically prove |
| --- | --- | --- |
| Representation | Discrete tokens, continuous features, latent patches, audio codes | That all modalities preserve equally useful information |
| Training | Which components train jointly, on which data, at which stage | That every modality participated from the first update |
| Objective | Next-token prediction, diffusion, contrastive or mixed losses | That one objective is optimal for every output modality |
| Interaction and routing | Shared attention, masks, modality-specific paths, experts | That all information can interact at every layer or time step |

GPT-4’s report establishes multimodal capability but explicitly limits architectural disclosure. GPT-4o’s system card makes a stronger training claim: text, vision, and audio are trained end to end in the same neural network. That still does not reveal every tokenizer, internal pathway, or loss. [@gpt4] [@gpt4o]

Gemini’s first report describes native multimodal training; Gemini 1.5 adds sparse MoE and long-context capability; Gemini 2.5 brings explicit reasoning and agentic post-training into that family. The Gemini 3 Pro model card continues to describe sparse MoE and multimodal inputs while specifying text output. These documents support a progression of training and capability, not a license to reconstruct undisclosed internals. [@gemini1] [@gemini15] [@gemini25] [@gemini3]

“The API accepts images” describes input support; “jointly trained from scratch” describes training. Image generation requires separate evidence in the model card.

## Representation decides what can be recovered {#representation}

A representation is a bottleneck. If a small visual detail never survives resizing or tokenization, more reasoning in the language backbone cannot reliably recover it. Likewise, converting audio immediately to text can discard timing, overlap, prosody, or non-speech events needed by the task.

Discrete image tokens offer an appealing abstraction: text and images can share one autoregressive sequence. Chameleon demonstrates mixed-modal early fusion on this path, while also describing stability work such as query/key normalization and z-loss. Shared sequences do not eliminate differences in token frequency, logit scale, or information density. [@chameleon]

Continuous visual features preserve a different set of properties. They can be produced by a specialist encoder and projected into a shared model. Whether that encoder is frozen, aligned later, or jointly learned is a separate choice. A box labeled “vision encoder” in an architecture diagram is not sufficient evidence for the training history.

{{widget:fusion}}

For visual understanding, invariance can be useful: the identity of an object should survive changes in lighting and texture. For generation, those same details may be part of the desired output. A representation that discards them for recognition can be a poor interface for reconstruction.

Janus-Pro responds by separating visual encoding for understanding and generation while sharing an autoregressive Transformer. This design combines **a shared reasoning space with distinct sensory interfaces**; it does not establish that separation is always preferable. [@januspro]

## One backbone can support different objectives {#objectives}

A shared Transformer does not require every modality to obey the same output distribution. Text is naturally represented as a sequence of categorical choices. Images can be modeled through continuous latents and denoising. Transfusion combines next-token language modeling with image diffusion in one backbone, with attention structure adapted to the modalities. [@transfusion]

A schematic multi-task objective is:

$$
\mathcal L=\lambda_t\mathcal L_{\mathrm{text}}
+\lambda_v\mathcal L_{\mathrm{vision}}
+\lambda_a\mathcal L_{\mathrm{audio}}.
$$

This notation is a design model, not a claim that every cited system implements exactly these three terms. The weights alone also do not describe the balance: dataset sampling, token counts, loss normalization, image resolution, and sequence packing affect the gradient reaching shared parameters.

If `gt` and `gv` are text and vision gradients on shared parameters, a useful local diagnostic is:

$$
\rho=\frac{g_t^\top g_v}{\lVert g_t\rVert\lVert g_v\rVert}.
$$

For nonzero gradients, negative alignment means the two losses locally prefer opposing directions. This does not prove global incompatibility; the relationship can vary by layer and training stage. But it suggests why simply mixing more image tokens into language pretraining may degrade some capabilities without thoughtful scheduling.

Gradient interactions help explain these architecture choices. Shared parameters help when tasks exhibit positive transfer; elsewhere, a separate encoder or output head can preserve information and reduce interference. Removing a specialized pathway therefore needs evidence that the gain from sharing offsets those losses.

## When joint training begins {#training-stages}

ERNIE 4.5 describes heterogeneous MoE and a staged path: text-only training, vision-only training, then joint training. Routing constraints and token-balance measures address interaction between modality workloads. A unified model can therefore train modalities separately before joint training. [@ernie45]

Kimi K3 uses a different training schedule. Its MoonViT-V2 visual encoder is trained from scratch alongside the model using the next-token objective, with a projector into the shared space. The report emphasizes avoiding a post-hoc alignment stage. The existence of the encoder does not invalidate the native-training claim. [@kimi3]

Meta’s path also needs to be read generation by generation. Llama 3 describes a dense text backbone and multimodal extensions. Llama 4’s model card specifies early-fusion MoE with image/text input and text/code output. Muse Spark’s release describes multimodal perception and reasoning; the Muse Spark Open guide identifies built-in perception encoders and a sparse MoE backbone with text, image, audio, and video inputs but text output. These are distinct designs and disclosures, not interchangeable meanings of “Meta’s multimodal model.” [@meta-llama3] [@meta-llama4] [@muse-spark] [@muse-open]

This comparison leads to a better checklist than “native versus adapter”: when did cross-modal gradients begin, which components were frozen, which objectives were active, and did the final deployment preserve the same pathways?

## Sparse experts do not solve balance by themselves {#routing}

MoE decouples some parameter capacity from per-token arithmetic by activating selected experts. It does not make all resource costs disappear. Total weights still need storage or movement, tokens still compete for expert capacity, and routing can interact with modality imbalance.

A high-resolution image may contribute far more tokens than a short instruction. If routing is dominated by token frequency, a load-balancing rule can be numerically satisfied while under-serving rare but important cross-modal interactions. The right unit of balance may depend on tasks, modalities, token cost, and where fusion happens—not just the number of tokens per expert.

ERNIE 5.5 Flash Base’s architecture overview combines attention changes, latent MoE, and a Multi-Router component. The accompanying Multi-View MoE paper studies both expert selection from multiple routers and router-conditioned expert inputs. The full paper’s method should not automatically be attributed to every model that names its Multi-Router submodule. [@ernie55] [@ernie-multi-router]

MiniMax Sparse Attention makes a related systems point from the attention side: block selection and efficient kernels must be designed together. Sparsity on an architecture diagram is not sufficient evidence of wall-time savings. For long multimodal streams, data layout and selector granularity become part of the model’s usable capacity. [@minimax-sparse]

## Aligning video, audio, and actions in time {#temporal-grounding}

A video model may recognize every object in sampled frames and still miss what happened between them. An audio model may transcribe every word and still attach an instruction to the wrong moment. For an embodied agent, the action must be conditioned on the right state, which requires more than recognizing the events correctly.

Consider a demonstration: a hand places a cup down, a voice says “move the other one,” and the camera turns. Solving the task requires preserving identity, temporal alignment, and the reference of “other.” Better static image recognition does not by itself solve those dependencies.

A multimodal pipeline therefore has several clocks: sensor sampling, encoder chunking, model context positions, tool latency, and action execution. Downsampling reduces cost but may remove a brief contact event. Large chunks improve throughput but delay reactions. A unified backbone can still inherit these interface errors from upstream processing.

A temporal-sensitivity test can perturb timestamps and alignment on a task that actually depends on them. If shuffling frame order leaves the score unchanged, benchmark shortcuts are one possible explanation. That outcome would tell us little about whether a private model represents time correctly.

## Detail loss when understanding and generation share representations {#recent-sharing}

The detail-preservation question becomes especially concrete when understanding and generation share a model. Recognition benefits from discarding some variation. Reconstruction may need exactly that variation back.

The November 2026 HiUni preprint shares a language-aligned vision encoder and a dense backbone between understanding and generation, while adding an output-side pixel diffusion head and a lightweight path for spatial detail. The extra path addresses a specific problem: a representation good at semantic abstraction can discard exactly what image synthesis needs. Extensive sharing therefore does not mean every intermediate representation should be identical or equally compressed. [@hiuni-2026]

A different November result, *Second-Look Prompting*, asks what causal token ordering prevents the model from seeing. Repeating an image–question pair lets the later visual positions attend to the earlier question. The study also tests blank-image and text-only repetition controls; added visual positions can help even without new task-relevant pixels. That is a warning against attributing every multimodal gain to better perception. Some gains can come from **extra computation at input positions**. [@second-look-2026]

Suppose a document model improves after doubling its image tokens. At least three explanations need to be separated: smaller text becomes legible, the model gets more computation, or the input order becomes more favorable. Higher-resolution evidence, repeated identical evidence, and a cost-matched control would help separate them. If all three give the same gain, the comparison does not isolate an improvement in visual perception.

Cross-task gains after controlling information retention, compute, and data provide evidence for useful parameter sharing. A separate pathway also needs a comparison between the information it preserves and the cost it adds. This comparison measures the effect of the sharing boundary directly.

## Timing and cancellation in streaming inference {#serving-contract}

Shared weights do not imply shared serving bottlenecks. vLLM's November encoder/prefill/decode report splits media encoding from language-model work so those stages can scale independently. Its metadata-only path carries layout and identity information with embedding references, avoiding duplicate media preprocessing. Correctness includes matching the right embedding to the right image grid or video frame; moving a tensor efficiently is insufficient. [@vllm-epd-2026]

For a simple hypothetical pipeline, encoding takes 300 ms, prefill 200 ms, and decode 500 ms. Halving decode saves 250 ms, not half the full one-second request. If video ingestion doubles encoding cost, the bottleneck moves again. This arithmetic ignores overlap and queueing, but shows why a single tokens-per-second figure cannot characterize a multimodal product.

Streaming also needs to handle interruptions. A person interrupts halfway through a spoken answer. What did the person actually hear? Which visual frame supported the answer? Can a cancelled generation still trigger a tool action? SGLang's October runtime discussion separates native full-duplex, turn-based, and cascaded systems, then assigns persistent sessions responsibility for lifecycle and cancellation. A native perception/generation model still has to participate in that contract. [@sglang-omni-2026]

An interactive-system comparison could replay the same audiovisual task with interruptions, timestamp shifts, and contradictory evidence arriving late. Holding the perceived media and latency budget constant would allow comparison of final actions, recovery, and the record of what the user actually heard. A cascade might handle these transitions better; a unified model might use the joint state better. Either result would locate a concrete advantage in the design.

## Ablation design {#evaluation}

Input ablations can remove or alter one source of evidence at a time: text-only, image-only, shuffled image/text pairs, mismatched audio, changed frame order, and lower resolution. The intervention needs to preserve a well-defined task. Otherwise, a lower score can be an artifact of making the question unanswerable in an unintended way.

Look for an interaction benefit: do the modalities together resolve ambiguity that neither can resolve alone? A score above text-only is not enough if captions already reveal the answer or if the image is merely a decorative correlate. Conversely, a visual input may be essential only on a small but important subset of tasks, so an overall mean can hide its value.

Understanding and generation should be evaluated separately, then jointly where needed. A model that describes a chart well may fail to generate a faithful chart. A model that produces appealing images may fail to preserve specified counts or spatial relations. Use grounded checks of the actual output rather than relying only on another model’s aesthetic preference.

Deployment comparisons should also report modality budgets: image resolution, frames sampled, audio duration, tokenization, latency, and tool access. Longer inputs or denser sampling add computation and need to be included in the comparison.

Early fusion, mixed objectives, specialist encoders, staged training, and sparse routing place the sharing boundary at different points. Their effects need to be measured through retained input information, cross-task transfer, interference, and inference cost. The label “native” does not specify an outcome on any of these measures.
