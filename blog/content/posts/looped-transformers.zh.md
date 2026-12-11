{
  "slug": "looped-transformers",
  "lang": "zh",
  "number": 11,
  "date": "2026-09-01",
  "title": "Looped Transformer：效果与推理成本",
  "description": "共享权重确实省存储。一个正确答案最终能不能更便宜，还要看循环次数、KV 状态和输出长度。",
  "category": "架构",
  "kicker": "深度、状态与成本",
  "tags": [
    "Looped Transformer",
    "Recurrent depth",
    "Latent reasoning",
    "SMELT",
    "Inkling",
    "GLM",
    "Ouro",
    "MoR",
    "KV cache",
    "推理成本"
  ],
  "thesis": "权重共享让每一份常驻参数承载更多执行深度。能否换来更便宜的正确答案，还取决于效果、输出长度、每轮状态和 serving 工况。权重节省是真实的，推理节省则必须指定 baseline 后再算。",
  "visual_alt": "共享 core 执行多轮，分别计算唯一权重、层执行次数与推理状态。",
  "updated": "2026-12-04",
  "date_event": "SMELT 论文发布",
  "date_source": "smelt-2026"
}

---

Looped Transformer 在多个深度步骤中复用同一个 core。相对于执行深度相同的 untied stack，它减少了权重存储；推理成本仍取决于 core 执行多少轮，以及每轮维护多少状态。

比较成本时，需要同时计入层的重复执行、每轮状态、输出 token 数，以及容纳模型所需的设备数量。更短的输出可能抵消额外循环开销；更小的 checkpoint 也可能减少 offload 或跨卡通信。比较这些收益时，需要分别选定 baseline。

## 究竟什么在循环，什么没有共享 {#mechanism}

一个常见抽象是：prelude 处理输入，recurrent core 更新 hidden state，coda 产生 logits。Universal Transformer 很早就讨论过对整段序列反复细化表示，以及 adaptive computation。今天的 depth-recurrent LM，是把这条思路带到更大规模的语言模型训练与推理系统里。[@universal-transformer]

可以用下面的示意描述一次更新：

$$
h^{(r+1)}=g_{\theta}\!\left(h^{(r)},x,\mathcal{K}^{(r)}\right),\qquad y=f_{\mathrm{out}}\!\left(h^{(R)}\right).
$$

每轮可以复用同一组参数 `θ`，但 hidden state 在变，所需的历史状态也可能在变。input injection、gate、residual、normalization 和停止策略，决定多轮计算是在保留并细化信息，还是逐渐把信息冲淡。这个式子表达一类机制，并不是下面所有模型的精确结构图。

Huginn 用一个在 800B token 上训练的 3.5B 模型探索 latent test-time compute。执行计算可对应到大得多的模型，不意味着 checkpoint 因此存下了同等大模型的知识。Ouro 也区分了知识的操作能力与知识容量：它的 1.4B / 2.6B 循环模型使用了 7.7T 训练 token。跨模型比较效果时，还需要考虑数据量与训练 recipe 的差异。[@recurrent-depth-2025] [@ouro-2025]

这些结果支持进一步在重复应用同一变换的任务上测试 recurrence，例如细化估计、传播约束、组合算法步骤。仅增加轮数，尚不能证明知识容量也随之增加；缺少的观察仍可能需要检索或工具调用。

## 换一个 baseline，节省的含义就变了 {#ledger}

设一个玩具模型有 16 层只跑一次，另有 16 层 core 跑四次。它只存 32 层不同的权重，每个生成 token 却执行 80 次层计算。暂时假设各层宽度、精度和单次成本相同，忽略 embedding、prefill 和系统开销。

| 对比对象 | 唯一层权重 | 每个输出 token 的层计算 | 能得出的结论 |
| --- | --- | --- | --- |
| 不共享权重的 80 层模型 | 32 / 80 = 40% | 80 / 80 = 1× | 层权重存储少 60%，层计算大体相同 |
| 32 层只跑一遍的模型 | 32 / 32 = 100% | 80 / 32 = 2.5× | 层权重存储相同，每个 token 计算更多 |

第一种比较隔离了存储收益，第二种比较显示了额外计算。两者都还没有对齐答案质量，因此都不能直接给出正确答案的成本。

如果循环模型的输出长度变成一遍模型的一半，玩具 decode 工作量之比是 `2.5 × 0.5 = 1.25`：答案更短，层计算反而多了 25%。若只输出原来的 30%，比值才降到 0.75。在这些假设下，break-even 的输出长度比例是 0.4。

{{widget:loops}}

一般化地，设单次执行部分有 `L_s` 层，共享 core 有 `L_c` 层，执行 `R` 轮：

$$
W_{\mathrm{relative}}\approx\frac{N_{\mathrm{loop}}}{N_{\mathrm{base}}}\frac{L_s+RL_c}{L_s+L_c}.
$$

这是相对于一遍版本的层工作量近似，不是 latency 公式。attention 成本取决于上下文长度；MoE router 改变激活计算；共享权重可能每轮仍要从 HBM 读一遍；activation 驻留与 fused kernel 也会改变结果。loop 如果改变了推理策略，答案质量更不能默认相同。

模型能放进更少的设备时，还可能带来部署层面的收益。去掉 offload 或一道 tensor-parallel 边界，会改变层计算估算没有包含的传输成本。这类比较需要记录实际设备数与占用时间，因为 placement 也参与了收益。

## 对齐预算后比较模型效果 {#quality}

解释循环版的 benchmark 收益，需要先明确固定了什么。等参数通常让循环版多做计算；等 FLOPs 可能需要缩 core 或改 expert 分配；等训练 wall time 又把 kernel 和通信算了进来。每种对比都有用，但回答的不是同一个问题。

SMELT v3 专门研究 MoE 下的 budget matching：让中间一半层执行两轮，缩窄模型，增加 expert，并调整 KV 几何结构，近似对齐每 token FLOPs、非 embedding 总参数和 KV 大小。典型误差仍分别在 4%、1%、4% 以内。在这套对齐 recipe 下，两轮优于三轮和四轮，因为把预算继续给 loop，意味着其他部分必须更窄。[@smelt-2026]

论文中的 6.8–18.0% 节省，指的是**有数据支持的计算区间内，通过拟合得到的同等 loss 所需训练 FLOPs 减少**，并非实测推理加速。拟合来自有限 compute grid，超出区间的值是外推；不少 ablation 每组只有一次训练。引用这个节省比例时，需要同时说明拟合区间和实验次数。

另一篇 11 月的 matched-budget 工作，将 gated update、cross-stage residual 和参数向 routed expert 的再分配结合起来。它在训练 1T token 后，报告了 69B MLA 与 51B KDA 两个版本在四个 benchmark 上平均提升 1.16 和 2.29 分。这是具体的效果证据，不是通用的 serving 成本估计。[@loop-budget-2026]

这里还发生了参数预算的再分配。**成功的 looped model 可以保持相同总参数量**，把 core 省下的参数投给更多 expert。因此，复用 core 省下的参数也可以用于增加专家数量，不一定要缩小 checkpoint。

## Inkling 的执行次数、KV 容量与实测延迟 {#inkling}

Thinking Machines 报告 Inkling 2 Mini 有 26.4B 总参数、3.4B active parameters，以及把重复执行计入后的每 token 5.4B weight activations。这是三个不同的数字。发布文中的速度图，是按 614 GB/s、BF16、batch one、包含重复读取推算的理论带宽上限，不是硬件实测。约 20 GB 的部署体积还包含混合精度的贡献，不能全记在循环结构头上。[@inkling-mini-2026]

vLLM 的实现报告更有信息量，因为它同时公开了执行与状态：production 架构有 24 个物理层，六层 prelude、十二层 core 跑三次、六层 coda，对应 48 次逻辑层执行。在该实现中，也有 48 份 KV cache 和 48 份 convolution state cache。每轮从 prelude 输出重新开始，通过 gated message 交换信息；把它简单说成“上一轮输出再过同一个网络”并不准确。[@vllm-inkling-loop-2026]

同一报告测了一个**可变 loop 的研究 checkpoint**：单张 GB200，TP=1，4K context。下表只统计 forward pass 的 step time：

| 轮数 | Batch 1 | Batch 32 | 报告的 KV token 容量 |
| --- | --- | --- | --- |
| 1 | 1.51 ms | 3.81 ms | 352K |
| 2 | 2.67 ms | 5.92 ms | 233K |
| 3 | 3.85 ms | 8.11 ms | 175K |
| 3，共享 KV | 3.86 ms | 8.10 ms | 194K |

在这个实验中，三轮的 batch-one step time 约为一轮的 2.55 倍。共享 KV 恢复了一部分容量，却几乎没有改变这里的耗时，而且每轮 conv state 仍然保留。固定 loop 的生产版 Mini 不接受这些可变轮数选项，因此不能把这张表直接描述成生产模型可供用户调节的速度—效果曲线。

发布文的研究 checkpoint 还报告：从一轮到三轮，不输出 CoT 时的任务 horizon 从 16 秒提高到 37 秒，一些串行推理测试在更多轮时继续改善。但知识密集型任务未必同样获益。这说明额外 latent compute 可以有用，并不抵消 step cost，也不构成普遍的 scaling law。[@inkling-mini-2026]

## 权重一样，不代表 KV 可以直接互换 {#cache}

第 `r` 轮的 key 可以写成：

$$
K^{(r)}=W_Kh^{(r)}.
$$

`W_K` 共享，而 hidden state 不同，算出的 key 就不必相同。把每轮 cache 直接指向第一轮，实际上改变了计算。共享 KV 可以是经过训练的架构选择，也可以是需要测效果损失的近似；单纯共享参数不会自动实现 KV 共享。近期 KV Replay 工作讨论的，正是循环结构、状态增长与 cache compression 训练之间的耦合。[@loop-kv-replay-2026]

GLM-5.4 展示了另一种设计。发布文描述：在约 750B 规模的 GLM-5 上，把 28 层执行两轮，并加入随 token、iteration 变化的 gate。第二轮复用第一轮的 sparse global KV 与选择 index，同时保留自己的 local-window KV。因此，额外 loop 增加的是局部窗口状态，而非再加一份全上下文 cache。这是明确的结构设计，不能只凭“用了 loop”推断出来。[@glm54-loop-2026]

30B ablation 对齐了参数量，但总训练 compute 约多 10%。多数所列任务的输出长度减少 10–14%，还需要结合每 token 成本和任务质量，才能判断请求成本是否下降。原文提到的“marathon thinking”也提示，增加 latent depth 与学会何时停下来，是两项工作。

GLM 从预训练 base 出发，SMELT 研究另一套 matched-budget recipe。这两组实验不能合成一个关于“从头训练 loop”的统一结论。GLM 发布文还写到未来开放权重；仅凭这项计划，也不能认定 checkpoint 已经可用。

## 自适应深度的调度开销 {#adaptive}

Adaptive depth 让不同 token 执行不同轮数，runtime 因而需要 routing、重新 packing，并管理不同深度的状态。少数慢 token 可能决定请求延迟，routing 和 packing 也会消耗一部分省下的计算预算。

Mixture-of-Recursions 学习 token 级深度分配，比较了按 recursion 选择性保留 KV、以及共享第一轮 KV 的策略。v3 报告最高 2.06× 吞吐提升，但测试协议很关键：吞吐实验使用约 360M 规模模型、空 prefix、约 256 个生成 token，既有固定 batch，也有按可容纳最大 batch 比较。附录 E 计入 forward 计算，**没有计入 KV cache 写入和更新的时间**。[@mor-2025]

它支持的是该协议下 depth batching 的收益，不是线上服务端到端必然快 2.06 倍。部署时，跳过的计算必须超过 routing 和 packing 的开销，同时保持效果。更大可用 batch 也可能贡献收益，因此还应报告什么 latency 约束允许使用这个 batch。

另一条路是少跑几轮生成 draft，多跑几轮做 verification。Floodgates 用 shallow loop 做并行预测，配合 deep prefix cache、LoRA 与 full-depth verification，把循环结构和 speculative decoding 连起来。但论文报告的已经是这个组合系统的收益，不能再直接乘上别处的 DFlash 加速比；那会重复计算省掉的工作，也忽略瓶颈已经变化。[@floodgates-2026]

## 如何测量质量—成本曲线 {#experiment}

一个可行的实验是比较训练预算明确的 untied、fixed-loop、adaptive-loop 模型，再 sweep context length、concurrency、输出预算和轮数。任务保持相同，verifier 不能仅仅因为答案更短或更长就给额外分。

除了效果，还应报告 TTFT、TPOT 中位数与尾部、总延迟、完成请求吞吐、峰值显存，以及每个成功任务消耗的 device-seconds。prefill 与 decode 分开；如果目标部署依赖加载或 offload，就把它们算进去；共享 KV 和 early exit 有多少效果损失，也应呈现。训练 FLOPs、GPU 时间与 API 账单应放在不同列。

权重驻留是主要约束、有用计算可以重复执行、长上下文状态又不同比增长时，recurrence 是值得考虑的方案。Compute-bound 的 decode 留给额外轮数的空间更小。任务需要的是继续加工已有信息，还是补充模型缺失的知识，也会影响收益。

Recurrent kernel 和经过训练的 state sharing 都可能降低成本；如果效果提升足以让小模型替代大模型，也可能减少部署开销。仍然需要按同一口径比较：减少了哪些计算，保留了哪些状态，以及在目标硬件上完成一道正确任务占用多少设备时间。

关于连续序列反馈、梯度路径与 learned stopping，可继续读 [Latent Reasoning](latent-reasoning.zh.html)。其中分别估算 latent steps 和输出 token 的成本，并讨论 recurrent depth 的部署问题。
