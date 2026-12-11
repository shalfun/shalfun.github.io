{
  "slug": "latent-reasoning",
  "lang": "zh",
  "number": 16,
  "date": "2024-12-09",
  "title": "Latent Reasoning：监督、循环更新与推理成本",
  "description": "Coconut、CODI、Soft Thinking 和 recurrent depth 承载中间计算的方式不同。监督怎么给、梯度怎么走、何时停、推理花多少钱，要逐项拆开看。",
  "category": "推理机制",
  "kicker": "表示、监督与深度",
  "tags": [
    "Latent reasoning",
    "Continuous CoT",
    "Coconut",
    "CODI",
    "Soft Thinking",
    "Looped Transformer",
    "Huginn",
    "Ouro",
    "Know-how",
    "隐式推理"
  ],
  "thesis": "Latent reasoning 改变了中间计算的信息接口。一个有用的 latent 必须学得出来、反复执行时保持稳定，并且值得付出串行计算成本。可见 token 变少、隐藏状态能够被解读，都不能单独证明这三点。",
  "visual_alt": "离散 token、连续状态反馈与共享层循环三条推理路径，各自对应不同的计算和状态成本。",
  "updated": "2026-12-04",
  "date_event": "Coconut 论文发布",
  "date_source": "coconut"
}

---

Latent reasoning 涵盖了几类反馈机制：将 hidden vector 传到下一位置，反馈 token embedding 的混合，或反复执行共享层。界面隐藏的文本 scratchpad 仍然使用离散 token，需要另行区分。

下面结合 Coconut、CODI、Soft Thinking 和 recurrent-depth 模型，分析反馈路径的监督、重复更新的稳定性，以及串行计算的成本。[Looped Transformers 专文](looped-transformers.zh.html)把递归深度的成本账算得更细。

## 几类 Latent Reasoning 方法 {#map}

| 路线 | 推理步骤之间传什么 | 额外计算从哪里来 | 核心限制 |
| --- | --- | --- | --- |
| 隐藏的文本推理 | 离散 token ID；即使界面不展示，仍然是文本序列 | 自回归生成 token | 文本长度、采样与增长的 KV |
| 连续序列推理 | hidden vector 或词表 embedding 的混合 | 新增且存在因果依赖的序列位置 | 反馈接口能否训练；串行执行 |
| Recurrent depth | 被共享层反复更新的 hidden state | 同一位置执行更多层计算 | 稳定性、各轮状态与深度调度 |
| 内化 CoT／增加工作空间 | 学进普通 hidden state 的计算，或固定 pause/filler 位置 | 有时增加工作空间，有时推理时不增加步骤 | 学到的算法能否超出训练分布泛化 |

Quiet-STaR 学习的是帮助预测后续文本的**离散 rationale**，涉及并行 rationale sampling、mixing head 和 REINFORCE。它的“内部思考”并不是连续向量反馈。Pause-token 工作则在训练中加入可学习的工作空间 token；给一个从未这样训练的模型临时插入 pause，是另一项实验。[@quiet-star] [@pause-tokens]

这些机制可以组合：looped model 能输出显式 CoT，continuous thoughts 也可以经过 recurrent core。比较它们的 step，需要计入各自实际执行的操作和状态依赖。

## Coconut：Hidden State 反馈与 Curriculum {#coconut}

普通自回归推理把最后的 hidden state 投影成词表 logits，选出 token，再把它的 embedding 作为下一步输入。Coconut 在指定的 latent 区间去掉了这个离散接口：

$$
z_{t+1}=h_{\theta}(x,z_{1:t}),\qquad e_{t+1}=z_{t+1}.
$$

这只是机制示意。实际状态转移仍由 base model、position、attention mask 和 cache 定义。被反馈的最后一层状态已经经过 final normalization，并不是从“语义空间”随便取出的向量。

训练采用分阶段的 **curriculum**。先用显式 CoT 训练，随后逐阶段把开头的推理步骤替换为 continuous thoughts，对剩余文本和答案计算 cross-entropy，mask 掉问题与 latent 位置。这个目标要求 latent 对未来预测有用，并没有要求它逐句压缩被删掉的自然语言。原文还在阶段切换时重置 optimizer state；这是该 recipe 的组成部分，不能泛化成所有训练都应遵守的规则。[@coconut]

结果必须连同条件一起读。基于 GPT-2 的 Table 1 中，Coconut 在 GSM8K 上为 **34.1%**，显式 CoT 为 **42.9%**，no-CoT 为 **16.5%**；ProsQA 上分别是 **97.0% 和 77.5%**，但 iCoT 达到 **98.2%**。拿掉 curriculum 后，GSM8K 降到 **14.4%**。这些对照支持“latent 计算有用、训练引导重要”，没有证明它在所有任务上优于文本推理。

ProsQA 的图结构让 search 解释可以被检查。Coconut 的 probe 提示，模型可能在确定路径前保留多个候选。将这一解释推广到新任务，需要检验相同机制是否仍然存在；这些 probe 尚不能证明模型会对任意程序执行 BFS。

## CODI：在答案边界对齐 Hidden State {#codi}

CODI 为没有逐步目标 token 的 latent state 提供监督：同一个模型同时承担显式 teacher task 和 latent student task。Student 学答案，teacher 学 CoT，再在答案边界 token 上对齐两条路径的 hidden states。Teacher features 使用 stop-gradient；论文按层归一化对齐损失，并在反馈路径加入带 layer normalization 的 MLP。[@codi]

目标可概括为：

$$
\mathcal L=\alpha\mathcal L_{\mathrm{teacher}}
+\beta\mathcal L_{\mathrm{answer}}
+\gamma\sum_{\ell}\left\|
\operatorname{sg}(\bar h_{\mathrm{teacher}}^\ell)
-\bar h_{\mathrm{student}}^\ell
\right\|_1.
$$

实现时有两个细节需要注意。第一，要对齐功能相同的边界，不能机械对齐同一序列下标，因为两条路径的前缀长度不同。第二，论文去掉了直接给出最终答案的最后一个 CoT 步骤，减少 teacher 表示中的捷径。否则 student 可能只学会从 teacher 表示中复制答案，未必学到所需的推理过程。

CODI 在 GPT-2 规模的 GSM8K 上达到接近显式 CoT 的准确率，Llama-1B 上的相对结果则不同。论文报告的 **2.7×、5.9×** 推理加速，分别对应紧凑与冗长 CoT 数据，测量条件是 **单张 A100、batch size 1**。这比只报告 token 压缩率更有价值，但仍是特定实验。其 OOD 表中，Llama-1B CODI 在 SVAMP、GSM-Hard、MultiArith 上也都低于显式 CoT。

CODI 的训练思路，是先明确答案需要从 latent 前缀读取什么，再监督这个接口。直接删 rationale、只留 answer loss，相当于把更多表示设计工作都交给模型自己发现。

## Soft Thinking：Embedding 混合与 Top-1 Dominance {#soft}

Soft Thinking 使用另一条反馈路径：

$$
p_t=\operatorname{softmax}(W h_t/\tau),\qquad
e_{t+1}=\sum_{v\in V}p_t(v)E_v.
$$

它保留词表投影，用 embedding mixture 代替单个 token。反馈被限制在 token embeddings 的凸包中，与直接反馈 hidden state 不同。原始方法无需额外训练，并引入 Cold Stop 限制退化；原文也承认，混合 embedding 会带来推理分布偏移。[@soft-thinking]

“一个 mixture 保留多种含义”还缺后半句：后续非线性计算是否真的保留并使用了这些分支？一般来说：

$$
f\!\left(\sum_v p_vE_v\right)\ne \sum_v p_v f(E_v).
$$

Embedding 映射通常也不是完整词表概率分布的可逆编码。一个紧凑向量，不等于一组独立演化的显式分支。

后续的 *LLMs are Single-threaded Reasoners* 在其测试的 Soft Thinking 配置中发现 top-1 dominance：soft input 的后续预测更接近最高概率 token，而不是平行保留各条候选路径。作者对比 soft、top-1、top-2 输入并引入受控随机性，缓解 greedy feedback。这挑战了“混合输入天然并行搜索”的解释，没有否定所有经过训练的 latent reasoning。[@soft-single-thread]

2026 年 11 月的 DLaR preprint 在 GRPO 框架中，根据 latent 步骤和训练进程调整扰动强度，继续研究随机探索。它的实验主要是较小的 Llama/Qwen backbone 与数学任务。这里需要区分**表示能容纳多少信息，以及实际探索了多少条路径。**[@dlar-2026]

加入 RL，需要先明确实际的随机策略。状态更新如果是确定性的，就不能直接把 LM head 的 categorical probability 当作该向量的采样概率。噪声分布、重参数化、rollout probability、importance ratio，都要对应执行路径。这会实质改变 token-level GRPO 的实现，远不只是换个输入类型。

## 循环更新的稳定性与停止条件 {#loops}

Recurrent-depth 模型重复使用一个 core：

$$
h^{r+1}=g_\theta(h^r,x),\qquad y=f_{\mathrm{out}}(h^R).
$$

Huginn 和 Ouro 是具体实现。与 Coconut 式序列扩展不同，depth recurrence 可以增加计算而不为每个 thought 新增一个序列位置，但仍可能维护各 recurrence 专属的历史状态。唯一参数量、实际执行深度、cache 大小必须分别统计。[@recurrent-depth-2025] [@ouro-2025]

训练成本也不同。普通 teacher-forced CoT 的目标 token 已知，可以并行处理；Coconut 的下一个 latent 输入由前一步计算生成，训练也引入串行依赖。Looped core 则串行重复层计算，并需要决定如何跨轮反传。把中间结果隐藏起来，不会消除求导成本。

更多步骤可能让答案变差。*Rethinking Fixed-Horizon Latent Reasoning* 在 GPT-2/Llama-1B 的 Coconut、CODI、SIM-CoT 算术任务上研究这一点。它区分了事后知道正确答案的 oracle stopping，与可部署的 remaining-progress predictor。“无需重训 LLM”仍包括用带标注轨迹拟合辅助估计器和参考分布。Latent steps 减少，也不能直接当作端到端延迟降幅。[@fixed-horizon-2026]

*Rectifying Latent Dynamics inside Looped Transformers* 则研究 Ouro 与 LoopVL 的初始过大更新和后期 drift，在冻结 base model 的情况下加入深度调制、residual rectifier 与 update clipping。其特定小规模 backbone 和 adapter 实验提供了诊断方向，没有保证任意深度外推都能稳定。[@rectified-loop-2026]

停止条件的诊断，可以把不同深度的准确率与 state / update norm 画在一起，并区分训练范围内的表现和范围外的外推。小更新可能是有效收敛、表示失活，也可能是稳定的错误答案。仅凭 norm，分不清三者。

## 反馈、Masking 与梯度路径 {#implementation}

Coconut 官方代码的实现是：forward 按 latent 位置分段执行，反馈前一个位置的最后一层状态，并维护 cache offset；为保持 autograd，代码避免了相关的 in-place 修改。所读快照的 `generate` 只支持 batch size 1，随后答案生成还会重新计算累积的 embedding 前缀。因此它适合核对研究方法，不能代表优化后的 continuous batching 性能。[@coconut-code]

Dataset 代码与 model wrapper 共同定义了训练行为。步骤替换、latent marker、变长对齐、label mask，决定了监督落在哪里。只拷 wrapper、不保留这些约定，外表像 Coconut，训练的可能已经是另一个目标。[@coconut-data]

| 决策 | 实用起点 | 重点排查 |
| --- | --- | --- |
| 初始化 | 从可工作的显式 CoT baseline 出发，保留数据与答案格式 | Teacher 本身太弱，或 target 格式不一致 |
| 反馈接口 | 对齐 hidden width、normalization、dtype、position 与训练过的 projection | Norm 漂移、重复向量塌缩、embedding 分布不匹配 |
| 梯度路径 | 检查早期 latent 能否收到梯度，明确 full/truncated unroll | 意外 `detach` 改变了学习问题 |
| 监督 | Mask latent placeholder，对齐答案边界 | 对无意义的 latent ID 算 CE；答案泄漏 |
| Cache | 用一致 mask 比较增量路径与完整前缀路径 | Position 偏一、训练 cache 被 detach、错误共享 KV |
| Budget | 训练并验证若干 latent 长度，再校准停止策略 | 未训练深度外推；用事后 oracle 挑步数 |
| Batching | 按 latent 长度分桶，测 padding、compaction 与 straggler | Batch-one 收益在真实并发下消失 |

用伪代码看因果依赖更直接：

    state, cache = prefill(question_and_begin_marker)
    for step in range(trained_latent_budget):
        embedding = feedback_adapter(state)
        state, cache = forward_one_position(embedding, cache)
    answer = decode_after_end_marker(state, cache)

这段只画出了推理。训练还需要 answer loss，并明确 unroll 的梯度路径，包括截断和 cache 操作。Gradient checkpointing 用重计算换取显存节省。

如果 serving 接口只接受 token ID，就需要专门的 latent 执行路径、状态存储和调度支持。客户端 prompt 无法模拟 hidden-state feedback。保存 checkpoint 时还应记录模型版本与 latent 格式；权重变了，旧向量并不天然兼容。

## Prefill、Latent Steps 和答案生成的总成本 {#cost}

总延迟可以粗略分解为：

$$
T=T_{\mathrm{prefill}}+K\,t_{\mathrm{latent}}
+A\,t_{\mathrm{answer}}+T_{\mathrm{control}}.
$$

真实 step time 随 context、batch 和 recurrence 变化，这个式子只帮助完整记账。Baseline 同样要支付 prefill、显式推理 token、答案 token 和自身开销。Coconut 式 latent position 通常仍增加 KV；Soft Thinking 仍计算词表 head 与加权 embedding；一个 looped step 则可能执行多轮层计算。

{{widget:latent-cost}}

静态算例假设：prefill 200 ms，100 个显式推理步骤、每步 10 ms，答案 20 token。若换成 20 个 latent steps、每步 15 ms，再加 20 ms 控制开销，总耗时是 **1,400 ms 对 720 ms，即 1.94×**。把每个 latent step 提高到 60 ms，则变成 **1,620 ms**：中间位置更少，整体仍更慢。这些是假设下的算术，不是真实模型测量。

相关的比较是**给定延迟或 GPU-seconds 下的质量**，同时报告峰值显存与尾延迟。这个玩具例子只改变 latent-step 成本就会反转结果，因此可见答案长度不足以估计节省。

## 一组控制实验 {#experiment}

1. **保留强 baseline。** Direct answer、显式 CoT、pause tokens 与 latent candidate 使用相同 base model、数据划分、答案 verifier 和训练数据来源；同时记录训练 FLOPs 与实际 GPU-hours。
2. **先做有监督压缩。** 在加入 RL 前，先试 Coconut curriculum 或 CODI 式边界蒸馏；扫少量训练过的 latent budgets 与多个 seeds，控制消融实验的总优化预算。
3. **验证状态的因果作用。** 对 latent 做置零、打乱或替换，并控制 scale 与分布变化；对已知中间变量做干预，检查反事实答案。Probe 能读出信息，不等于策略实际使用了它。
4. **区分插值与泛化。** 分别留出题型、数值、图结构、推理深度和任务域；测试初始假设形成后才出现的纠错信息与 tool observations。
5. **按目标 serving 场景测量。** 包括 cache 增长、反馈 kernel、停止开销、batching 和答案 decode；在相同质量与设备预算下比较，互有胜负时展示 frontier。

Calibrated Latent Reader 是近期 task-conditioned state readout 的一个例子。它对指定候选目标进行预测，并在 exchangeability 假设下做 conformal calibration；这适合明确的监测任务，不能完整还原模型内部的推理算法。能流利解释 latent 的 verbalizer，也可能加入自己原有的知识。[@latent-reader-2026]

一种可行的设计是给 latent state 指定具体功能，同时为工具、证据和交接保留显式接口。训练消融用于检验状态是否承担了该功能，serving 测量则判断这些连续步骤是否改善质量与成本的取舍。

接下来的两篇会把这个问题连接到[稀疏注意力与状态成本](sparse-attention-cost.zh.html)，以及[推理和训练如何分配总卡量](gpu-budget.zh.html)。
