{
  "slug": "sparse-attention-cost",
  "lang": "zh",
  "number": 17,
  "date": "2025-02-16",
  "title": "稀疏注意力：训练与推理成本",
  "description": "Attention kernel 快 8 倍，整个模型可能只快 1.37 倍。筛选、反向、KV 常驻和通信，会决定最后还能省下多少。",
  "category": "模型架构",
  "kicker": "注意力、显存与吞吐",
  "tags": [
    "Sparse attention",
    "FlashAttention",
    "NSA",
    "DSA",
    "MLA",
    "GQA",
    "Kimi Linear",
    "KV cache",
    "Training cost",
    "推理成本",
    "稀疏注意力"
  ],
  "thesis": "只有减少的有效交互真正缩短了关键路径，注意力才会变便宜。Selector、历史状态驻留、backward、通信和任务质量，共同决定理论稀疏率能否兑现为训练或推理账单上的收益。",
  "visual_alt": "Dense attention 网格变成 block sparse，同时单独保留选择、状态存储与通信成本。",
  "updated": "2026-12-04",
  "date_event": "Native Sparse Attention 论文发布",
  "date_source": "nsa"
}

---

假设 attention kernel 加速八倍，整个模型可能只加速 **1.37×**。计算条件是：原先 attention 占总时间 40%，selector 与搬运又新增相当于原总耗时 8% 的开销。即使没有新增开销，整体也只有 1.51×。

评估稀疏注意力，需要同时检查这项端到端成本和任务质量。即使 kernel 正确实现了指定算法，访问模式仍可能漏掉任务需要的证据。

下面的成本模型包括算术、状态驻留、selection、backward 和通信。[架构综述](model-architecture.zh.html)先拆了大的资源类别，这篇把 sparsity 到实际成本的转换算得更具体。

## 各类设计分别减少哪些开销 {#taxonomy}

| 设计 | 主要节省 | 不会自动下降的部分 |
| --- | --- | --- |
| FlashAttention | 通过分块精确计算减少 HBM 读写和 attention matrix 临时存储 | 允许的 query–key 交互数量 |
| GQA / MQA | KV head 数及相关状态、带宽 | Query head 数，以及访问的历史位置 |
| MLA | 每个 token 的缓存表示；位置相关分量需另算 | 搜索的历史位置数 |
| Sparse token/block attention | 对所选位置执行昂贵 attention 的成本 | 完整 KV、selector 和通信 |
| Sliding-window / hybrid attention | 窗口层访问或保留的历史 | Global layers 和长距离信息需求 |
| Linear / recurrent attention | 用有限状态表示序列历史 | 状态矩阵维度、混合结构的 global cache、信息损失 |
| Quantization | Weight/state 的字节数，以及硬件支持的低精度计算 | Attention 连接模式 |
| MoE | 每 token 激活的专家计算 | 所有常驻专家权重与 all-to-all |

FlashAttention 在算法意义上计算精确的 dense attention，允许通常的浮点数值差异。它通过 tiling 和 online softmax，避免在 HBM 中显式存下完整 score matrix；dense attention 的算术复杂度仍随序列长度二次增长。其 block-sparse 扩展是另一种近似。FlashAttention-3 又利用异步调度和低精度来提高 Hopper 执行效率，比较时必须保留精度条件。[@flashattention] [@flashattention3]

GQA 让多个 query heads 共享 KV heads，并没有减少历史 token。MLA 压缩的是状态的另一个维度。模型可以把这些设计与稀疏访问组合，但机制和收益要分开计算。[@gqa] [@deepseek-v2]

这里还要避开硬件规格的误读：NVIDIA **2:4 structured sparsity** 对应的 Tensor Core 峰值，不是 sparse attention 可以自动使用的峰值。跳过 attention blocks，不代表模型中所有矩阵乘法都满足那种结构化格式。

## 一个把上下文算进去的 FLOP 模型 {#flops}

令 `N` 为常见参数乘法估算涉及的 dense 参数量，`L` 为层数，`d` 为 query heads 的总宽度，`S` 为序列长度。一次 multiply-add 计两个 FLOPs。用 `E` 表示允许计算的 query–key 位置对，forward 可近似为：

$$
F_{\mathrm{prefill}}\approx 2NS+4Ld|E|.
$$

第二项是 QK 与 attention–V 矩阵乘法，假设 key/value head 宽度相同。完整 causal attention 有 `|E| = S(S+1)/2` 个位置对，非 causal 的完整方阵有 `S²` 个。Projection 与 MLP 归入参数项；softmax、normalization、routing、logits 和实现细节还需另外处理。

Context 为 `S` 时，dense decode 每个新 token 的近似计算为：

$$
F_{\mathrm{decode/token}}\approx 2N+4LdS.
$$

稀疏设计把昂贵的 `S` 次交互替换成所选预算 `k`，但也引入 selector，以及可能的 compression/window 分支：

$$
F_{\mathrm{sparse/token}}\approx 2N+4Ldk
+F_{\mathrm{select}}+F_{\mathrm{other\ branches}}.
$$

如果 selector 仍给所有历史 index entries 打分，它自己的 scan 还是随 `S` 增长。因此，“固定 top-k”不能推出 decode 总成本恒定。

把 `D` 个训练 tokens 打包为长度 `S` 的序列，forward 加 backward 可以粗略写成：

$$
C_{\mathrm{train}}\approx 6ND+
12Ld\,\frac{D}{S}|E|.
$$

从 forward 到训练使用三倍系数，是针对矩阵操作的近似，不是完整 profiler。Activation recomputation、optimizer、padding、负载不均衡和通信还会增加实际工作或耗时。长上下文下，**只用 6ND** 可能明显乐观。MoE 或 looped network 则应该代入实际执行的计算，而不是直接把 checkpoint 总参数量塞进 dense 公式。

这个 context 项说明，稀疏方法的选择依赖目标模型的 workload profile。短上下文可能主要耗在 MLP 和 projection；长上下文，尤其 MoE 已经减少 active MLP 工作以后，同一项 attention 优化就可能重要得多。

## 计算量、KV 读取量与常驻显存 {#state}

对于传统、K/V 等宽的 head 设计，所有 active requests 的原始 KV 存储近似为：

$$
M_{\mathrm{KV}}=2bLh_{\mathrm{KV}}d_h\sum_i S_i.
$$

`b` 是每个缓存元素的字节数。这里是 sharding、replication、fragmentation 和 metadata 之前的总状态；MLA 不能直接套这个式子，recurrent/hybrid layer 也要另加自身状态。

假设 **80 层、8 个 KV heads、head dimension 128、BF16 KV、32,768 tokens**，单请求需要 **10 GiB 原始 KV**，32 个这样的请求就是 **320 GiB**。即使一次 attention 只选 2,048 个位置，下一个 query 仍可能需要其他任何位置。保留完整 cache、每次只读一部分，降低的是流量，不是这 320 GiB 的驻留需求。

Eviction 改变保留策略，compression 改变表示，offload 改变存放位置。它们都可能降低 serving GPU 显存占用，但对应不同的质量或搬运代价。PagedAttention 主要减少分配浪费并支持共享，不会消除 cache 所承载的信息本身。[@pagedattention]

同样，[Looped Transformer](looped-transformers.zh.html#cache) 共享权重也不能推出共享 KV：相同投影权重作用于不同状态，仍会产生不同 keys 和 values。

## 三类稀疏注意力及其训练成本 {#methods}

**Post-hoc prefill sparsity。** MInference 为 attention heads 选择模式家族，再在运行时构建稀疏索引；FlexPrefill 根据当前输入和 head 调整模式与预算。它们瞄准长 prompt 的 prefill 瓶颈，不要求重新预训练整个模型。但其收益不能自动延伸到 decode、backward，更不能反算成已经完成的预训练成本节省。[@minference] [@flexprefill]

**在已有模型上学习 selector。** SeerAttention 用 attention 派生的监督来训练 block gate，让 sparsity 更依赖数据。但 teacher 计算和 gate 训练也是投资。论文的 90% sparsity 与 5.67× 数字，属于指定长上下文配置的 attention kernel 对比，不是整个模型在所有场景下都快这么多。[@seerattention]

**Native sparse training。** NSA 组合压缩后的全局信息、选中的细粒度 blocks 和 local window，并一起设计算法与 backward kernel。Local path 保留附近信息，compression 提供全局覆盖，selection 把精细 attention 花在部分 blocks 上。所以实际访问预算不能只算 `top-k blocks × block size`。[@nsa]

NSA 报告中的几个数字对应不同测量口径：

| 论文数字 | 实际范围 |
| --- | --- |
| 64K 下 forward 最高 9.0×、backward 最高 6.0× | 所述 A100 环境中，Triton attention kernel 对 Triton FlashAttention-2 的比较 |
| Decode memory 表中的 64K、11.6× | **按等效 token 访问量推算的预期比值**：65,536 / 5,632 |
| 模型比较中更高的平均 benchmark 分数 | 特定 27B 总参数、3B 激活参数的 MoE recipe 与评测集 |

11.6× 是 token 访问量减少的估计，并非实测吞吐倍数。质量对照也需要同时报告参数量、数据和优化预算。

DeepSeek DSA 是另一种设计点：相对便宜的 indexer，为更贵的 attention 选择历史位置。MLA 的压缩表示与 DSA 的稀疏访问改的是不同成本。MiniMax Sparse Attention 也把选择粒度和硬件执行纳入核心设计。这些报告提供了可核对的机制；不能因为 closed model 的能力曲线相似，就推断它采用相同内部架构。[@deepseek32] [@minimax-sparse]

## 当 selector 自己变成大头 {#selector}

主 attention 只看少量 blocks 后，原先“便宜”的路径可能变得显眼：scan index keys、top-k、把索引映射为 pages、gather 零散数据，再同步执行。

*Position-Skipped Distillation of Sparse-Attention Indexers* 同时研究训练和访问成本。训练时，它在短序列的 position IDs 中插入 gap，frozen teacher 与 indexer 使用相同 IDs，让模型见到更长的位置距离，却不必真的处理完整长文档。Serving 时，它压缩 index keys，并使用整数 scan。[@position-indexer-2026]

Serving 集成后，**单流 decode 变慢**，收益出现在足够长的 context 和多流条件下。短序列位置训练对长上下文多值检索，也留下了依赖模型的质量差距。Serving 曲线与检索结果共同限定了有效运行范围。

IndexerStage 进一步明确了存储与带宽的交换关系：DeepSeek-V3.2 prototype 把 indexer state 外置，分层搬进共享 buffers。其实验使用 **16 张执行模型的 H800，加 16 张 backing H800**。静态 decode TPS 不包含 prefill，另有匹配 backing path 的实验，区分 indexer streaming 与更换 latent-KV 存放位置的收益。[@indexerstage-2026]

Backing GPU 需要计入同一份卡量与成本。模型卡上腾出显存，只有 page 来得及时才有用；admission control 因此要同时检查带宽和容量。否则系统可能装得下更多请求，却推不动它们。

## Linear Attention 的状态大小与信息保留 {#linear}

Kimi Linear 组合 Kimi Delta Attention 与 MLA，公开架构是三个 KDA layers 后接一个 MLA layer。Recurrent layers 维护有限矩阵状态，global layers 保留访问历史的显式通路。这个 hybrid 同时改变信息瓶颈与显存曲线。[@kimi-linear]

报告描述了最高 75% 的 KV 降幅和超长 context 下较大的 decode 收益。其 Section 5.6 的 batch-one 对照使用 48B 架构配置，匹配层数和 head 数；短上下文的差距小得多。这些曲线不应与更大 batch 的容量收益混为一谈，也不是生产环境 p99 SLO 保证。

有限状态可以非常擅长持续保留有用摘要，又在后来查询某个被覆盖的例外时失败。Hybrid full-attention layers 提供恢复通路，也保留了部分随 context 增长的成本。“Linear attention”还藏着不小的常数：状态维度、chunk size、精度、backward 形式与 kernel。

任务决定了有界状态是否适用。具有可压缩充分统计量的流，是一类候选；必须回看任意旧 tool result、再应用后续修正的 agent，对保留策略的要求就高得多。

## Context Parallel 下的稀疏通信 {#distributed}

如果每张卡只算少量位置对，context parallel 实现却仍把完整 KV 沿 ring 搬一圈，减少的是本地 FLOPs，网络流量几乎没动。反过来，只路由所需 blocks 又可能产生大量小传输、规划开销和负载不均衡。

DexAttention 一起设计 mask-aware assignment、粗粒度调度与 persistent executor。其 **1.39× 几何平均端到端训练加速**，是在 **四节点、16 张 RTX A5000** 上，对 11 个配置及各自最快适用 baseline 的结果；更大的 dynamic-video 数字属于另一类 workload。论文把 planning overhead 算了进去，也观察到零散选择下，query redistribution 可能比节省的 KV 流量更贵。[@dexattention-2026]

这组比较计入了 planning 和 redistribution 成本。报告的倍数属于所测 workload，在其他拓扑上部署时，需要重新做这项核算。

一个乐观的 roofline 式下界是：

$$
T\gtrsim\max\!\left(
\frac{F}{P_{\mathrm{achieved}}},
\frac{B_{\mathrm{HBM}}}{\mathrm{BW}_{\mathrm{HBM}}},
\frac{B_{\mathrm{network}}}{\mathrm{BW}_{\mathrm{network}}}
\right).
$$

依赖关系、launch、同步和不完全 overlap 都会让实际耗时更高。削减一个原本不在关键路径上的项，可能几乎不降低延迟。

## 用 Amdahl 定律估算端到端加速 {#amdahl}

令 `a` 为 attention 占 baseline 延迟的比例，`s` 为其测得的加速，`h` 为新增开销占原总耗时的比例。在其他工作不变、耗时可加的假设下：

$$
\mathrm{Speedup}=\frac{1}{(1-a)+a/s+h}.
$$

{{widget:attention-cost}}

取 `a = 0.4`、`s = 8`、`h = 0.08`，总时间变成 **0.73×**，即 **1.37×** 加速。把 attention 占比提高到 `0.8`，其他不变，就变成 **0.38×**，即 **2.63×**。若 attention 只占 10%，新开销却是 12%，整体反而更慢。

这个模型可以在固定 batch、其他工作和质量时给出初步估计。显存回收后若能加大 batch，运行点就变了；接近饱和时，排队还会非线性变化。此时需要在新的运行点重新测量服务容量。

组合优化同理：sparse attention、quantization、speculative decoding 和 loops 会改变彼此的瓶颈。把四篇论文各自的最高 speedup 相乘，不构成一个成本模型。

## 稀疏方案的选择与评测 {#practice}

1. **指定目标阶段。** 预训练 forward/backward、长上下文适配、prefill、decode 与 RL rollout，profile 各不相同。
2. **测清 baseline。** 区分 projection/MLP、attention、selection、HBM、network、scheduler，记录 context 和 batch 的分布，不只记均值。
3. **统计状态显存。** 包括所有 KV、indexer entries、recurrent state、metadata、gather buffer、replicas 和 backing devices。
4. **测信息保留。** 覆盖多跳检索、一个 key 对多个 values、反复更正、distractors 与分散证据；perplexity 和单针测试各自都不充分。
5. **匹配比较条件。** 训练分别报告 matched-data 和 matched-compute；推理固定设备与质量，再报告 TTFT、尾部 TPOT 和满足 SLO 的持续请求率。
6. **计入适配成本。** Gate distillation、长上下文适配、kernel 工程和持续 cache transfer，都会影响节省能否回本。

历史访问占主导、selection 能映射成规整硬件工作时，稀疏方案有更大的收益空间。Context 短或 index scan 成本高时，应保留充分优化的 dense baseline。质量评测还需要覆盖能暴露 selector 系统性遗漏的任务。

[总卡量分配模型](gpu-budget.zh.html)使用的是**实测完整服务收益**：先把新增 serving capacity 换成真正能释放的设备，再结合训练期限算下一次 run。
