{
  "slug": "dflash",
  "lang": "zh",
  "number": 12,
  "date": "2026-02-05",
  "title": "DFlash：并行 Drafting 与 Serving 成本",
  "description": "DFlash 的 Llama 对比里，有一组接受长度短于 EAGLE-3，速度反而更快。从 block drafting 和每轮耗时看，这个结果并不矛盾。",
  "category": "推理",
  "kicker": "一轮 draft 的成本",
  "tags": [
    "DFlash",
    "DFlash 2",
    "投机解码",
    "Block diffusion",
    "EAGLE",
    "NarrowSpec",
    "DFly2",
    "SGLang",
    "推理成本"
  ],
  "thesis": "好的 draft 应在目标采样行为与 serving 约束下，最大化单位轮次时间里提交的 target token。DFlash 消除串行 draft 延迟，DFlash 2 用廉价操作补回依赖。接受长度必须和生成、验证它的成本放在一起看。",
  "visual_alt": "Target hidden features 条件化一组并行 masked draft 位置，验证后提交前缀及修正 token，再按提交数量摊薄耗时。",
  "updated": "2026-12-04",
  "date_event": "DFlash 论文发布",
  "date_source": "dflash-paper-2026"
}

---

DFlash 的 Llama serving 对照报告了一个结果：**平均接受长度比 EAGLE-3 短，吞吐却更高**。两种方法在 proposal 和 verification 上的耗时不同，因此只比较接受长度，无法判断相对速度。

这里的优化目标是单位 round time 内提交的 token 数。接受长度增加可以提高吞吐，但前提是它带来的收益足以抵消新增的 draft、verification 和 runtime 开销。

DFlash 去掉 drafting 中的串行 neural pass，DFlash 2 再通过较便宜的操作补回部分 token 依赖。下面结合论文和公开代码分析这项取舍。Benchmark 数字来自原作者；文中的算例是成本估算，没有复现这些性能结果。

## DFlash 去掉的是哪一段串行依赖 {#mechanism}

常规 speculative decoding 让便宜模型提出若干 token，再交给 target 一次验证。如果 drafter 本身也自回归生成，这一阶段仍然有多次相互依赖的神经网络 forward。一次很便宜的计算，串起来跑很多次后，仍然可能卡住关键路径。

DFlash 用 target hidden features 条件化一个小型 block-diffusion drafter。target prefill 给出起始 token 和 feature context，后续 verification 再提供下一轮的 context 与 anchor。来自 target 多层的 feature 拼接、投影后，经由每个 draft layer 的 KV 侧注入。已知 anchor 后放一组 mask，一次并行 forward 提出整个 block。[@dflash-paper-2026]

DFlash 通过**对 masked block 做一次神经网络前向**提出草稿，没有迭代执行 denoising chain。target 仍是自回归模型，负责验证。DFlash 用并行模型做 proposal，并没有用 diffusion 独立生成的答案替换 target 分布。

训练时随机选 anchor 位置，把后续 draft 位置 mask 掉，并限制访问范围，避免未来 target token 或其他训练 block 泄露答案。drafter 共享冻结的 target embedding 与 output head。loss 对前面的位置给更高权重，因为较早的位置一旦被拒绝，后续 draft suffix 就用不上了。

这种加权来自 verification 的前缀结构。第二个位置被拒绝，第十个猜得再准，本轮也用不上。反过来，前面一个位置改善，可能让后面好几个位置一起变得有用。

## 每轮耗时与每 token 延迟 {#round-cost}

设一轮 verification 提交 `A` 个 token，包括 bonus 或 correction token，`τ = E[A]`。draft 长度为 `γ` 时，通常有 `1 ≤ τ ≤ γ + 1`。跨许多轮累计，一个有用的近似是：

$$
\mathrm{TPOT}_{\mathrm{spec}}\approx\frac{\mathbb{E}[T_{\mathrm{draft}}+T_{\mathrm{verify}}+T_{\mathrm{overhead}}]}{\mathbb{E}[A]}.
$$

这是累计时间除以累计 token，不能随意换成每轮比值的平均。要讨论完整请求延迟，还需另算 prefill、scheduling 与 queueing。

假设普通 target decode 每 token 耗时一单位。方案 A 一轮花 1.5 单位，提交五个 token，玩具模型里的加速是 3.33×。方案 B 提交八个，却花 2.8 单位，只快 2.86×。新增的接受长度不足以抵消耗时增长。

{{widget:round-cost}}

前缀的期望恒等式也解释了 loss 为什么偏重前面：

$$
\mathbb{E}[A]=1+\sum_{i=1}^{\gamma}P(\text{the first }i\text{ draft tokens are accepted}).
$$

这个式子不要求每个位置有独立且恒定的接受率。语言模型的错误高度依赖位置和上下文。提高前几个位置的接受率，可能让后面的 token 也有机会被提交；改善几乎到不了的 suffix，则可能对吞吐没什么帮助。

加大 block 只有在额外接受的前缀足以抵消 round time 增量时，才会提高吞吐。并行预测省掉了串行 draft pass，但 attention、logits、KV 访问和 target verification 仍会增长。

## DFlash 与 EAGLE-3 的实测对比 {#measured}

下面来自 DFlash v1 的 Table 4：Llama-3.1-8B-Instruct，GSM8K，单张 B200，SGLang + FlashInfer，**不 overlap 的 Spec-v1**。draft 使用 UltraChat 与 ShareGPT 数据，对照使用 EAGLE-3 官方 checkpoint。AR baseline 在 concurrency 1 和 32 时，分别报告 249 和 5,349 tokens/s。[@dflash-paper-2026]

| 方法 | 提案形状 | 报告的平均 τ | Concurrency 1 加速 | Concurrency 32 加速 |
| --- | --- | --- | --- | --- |
| EAGLE-3 | Tree size 60 | 4.55 | 1.9× | 0.6× |
| DFlash | Block size 10 | 4.32 | 2.4× | 1.6× |

表中 `τ` 是该行报告的平均值，不是每个 concurrency 分别测得的值。tree size 与 block size 描述不同结构，把两个数字设得一样，也不意味着 verification 工作量相同。

这张表说明：**在这套配置里，较低的 proposal 与 verification 成本抵消了小幅 acceptance 劣势。** 加速倍数同时依赖 backend、执行路径和 draft 架构。

论文的 Qwen serving 表用的是 FA4 和有 overlap 的 Spec-v2，其中 Qwen3-8B / Math500 在 concurrency 1 报告 5.1×，32 时为 2.8×。另一些加速结果来自 Transformers / H200。把这些表混成一个“架构自身加速多少”的数字，会丢掉结果最关键的 backend 条件。

draft depth ablation 也重复了这个现象：五层 drafter 可以接受得更少，却比八层版本更快。token prediction 指标最好的 draft，不一定组成最好的 speculative system。

## 精确修正必须使用实际采样的 proposal {#correctness}

随机采样时，来自 `q` 的 draft token 可以按 `min(1, p/q)` 的概率接受，其中 `p` 是 target 在实际前缀下的分布。拒绝后，从归一化的正残差采样：

$$
r(x)=\frac{[p(x)-q(x)]_+}{\sum_z[p(z)-q(z)]_+}.
$$

证明依赖真实的 proposal distribution，也依赖 target sampling transform 一致。temperature、truncation、按前驱选择路径，都属于分布本身，不是可忽略的实现细节。数学上的分布保持，也不意味着不同 kernel 或精度下逐 bit 相等。

公开实现分别处理 greedy prefix 与 stochastic rejection。随机路径把均匀随机数乘 `q` 后与 `p` 比较，构造正残差，并支持 sparse candidate index。拒绝后还会把 draft state 裁回已提交的前缀。这里是代码路径分析，本文尚未对采样正确性做实验验证。[@dflash-code-2026]

这对 DFlash 2 尤其关键。path selector 一旦根据前驱改变提案，把原先独立 logits 当成 `q` 交给 verifier 就错了。所读实现会保存与选中前驱对应的条件 proposal row。backend 移植时，需要一起保留这部分逻辑，包括与采样分布有关的处理。

greedy agreement 很适合做回归检查，但不能据此证明 stochastic correctness。认真测采样，应该包括有解析答案的小 categorical distribution、truncation 边界、连续拒绝，以及跨轮 cache alignment。

## DFlash 2 的 Path Selector 与局部卷积 {#dflash2}

并行位置预测很快，但每个 token 分别合理，拼起来仍可能不通。DFlash 2 作者在 Qwen3-4B / GSM8K 上量化了这个空间：top-one acceptance 是 4.27，若 oracle 能在每个位置的 top 16 里挑选，可达到 6.79。oracle 是潜在上限，不是已经实现的推理效果。[@dflash2-2026]

path selector 用 unary score 加一个低秩 compatibility term，给相邻位置的候选对打分：

$$
S_t(a,b)=U_t(b)+\left\langle A(a)\odot H(h_t),B(b)\right\rangle.
$$

文章描述的实现每个位置保留 16 个候选，使用 256 维 embedding。pair score 并行计算完，再用一次廉价的串行 walk 选择或采样路径。因此它仍有串行工作；保持并行的是昂贵的神经网络部分，不是所有操作。

第二项改动是 block 内的 two-tap dynamic depthwise convolution。它给 feature 补入短程依赖，缓解 suffix 质量下降，但不引入跨 block 持续保存的新状态。这个分工很清楚：神经网络并行构造候选，局部混合改善 feature，再用很小的 selector 恢复一部分序列一致性。

作者在 Qwen3.5-4B 上报告平均 `τ` 从 4.92 提高到 5.97，cycle overhead 约增加 1.3%。按 `(5.97 / 4.92) / 1.013` 做一阶估算，约为 1.20。这是根据汇总值做的示意推导，**不是独立测得的线上加速**；均值之比本身也需要谨慎解释。小模型上测到的 overhead 不能直接搬到 27B、Meta Muse 或另一种 accelerator 上。

DFlash 2 区分了需要 neural pass 的依赖，与局部小算子可以表达的依赖，在独立并行预测和完整自回归 drafting 之间提供了一个折中。

## 后续瓶颈：width、历史状态与硬件 {#neighbors}

串行 drafting 缩短后，其他成本的相对占比随之上升。Width、历史访问、feature selection，分别压在同一轮的不同位置。

**Draft width。** NarrowSpec 质疑 drafter 的 hidden width 是否一定要和 target 相同，研究半宽、四分之一宽，以及把 output adapter 折叠进输出投影。测试包括 NVFP4 的 Qwen3-8B、MXFP4 的 GPT-OSS-20B，以及指定的 B200 / GB10 配置。这条路直接减少 draft 工作，而不只是提高 acceptance，但证据范围就是两个 target 和这些精度设置。[@narrowspec-2026]

**Draft KV。** target 用 compressed / sparse attention 时，一个小型 dense drafter 反而可能成为状态和带宽大户。DFly2 在所测 sparse target 上，复用 target KV 与 query 选出的位置，处理这种不对称。“drafter 参数更小”还不够，因为它的 context state 可能长得比 target 更快。这也不代表 dense target 或不改实现就能拿到同样收益。[@dfly2-2026]

**Feature selection。** DynaDFlash 引入自适应 feature projection，但整体 acceptance 提升并不显著；在 700 个 prompt 的数学测试中报告约 5% acceptance 改善，在一个子集上报告 4.1% 吞吐改善。这些结果尚不足以说明自适应 feature 模块能稳定提升 serving 性能。[@dynadflash-2026]

硬件还会改变最优点。当前项目 README 提醒：量化 MLX 的 matmul 在更大的 verification width 下可能效率下降，因此在那套配置里建议小 block，最多五个。一次 forward 的 drafter，也消除不了 target kernel shape 不合适的问题。DFlash 与 DFlash 2 的 checkpoint、backend 支持范围同样不能混写。[@dflash-readme-2026]

高 concurrency 本身并不能否定 speculation。MagicDec 指出，长上下文 KV 流量可能让大 batch 的 decode 仍然 memory-bound。反过来，短上下文且已经跑满的高效 target，可能没有多少空间容纳额外 draft 工作。context length、target architecture、batch 与 kernel shape，需要放进同一组实验。[@magicdec-blog]

## Draft 训练与 Serving 配置的配合 {#training}

target-feature conditioning 把 drafter 和 target checkpoint、所选 feature layer 耦合起来。hidden-state 提取、训练 cache、output projection 和精度都有成本。target 更新后可能需要重新验证甚至训练 drafter；旧 target 上的高接受率，不能保证对新版本仍然适用。

原论文的 block-size ablation 也提醒我们，训练和推理之间不能随意外推：按 block 16 训练，推理时改成八还能有不错效果；按八训练，推理要求 16，则更差。后面的位置需要学会利用条件信息，多摆几个 mask 不会补上这段训练。

Draft 训练和在线 serving 需要一起设计，同时明确各自作用。Feature、depth、width、block curriculum 和 loss 决定 draft 学会什么；block size 和 serving policy 决定它在哪里跑得划算。Draft 没练过的 suffix，scheduler 也没法替它补回来。

## 部署前的评测 {#experiment}

部署评测应固定 target checkpoint、sampling policy、precision 和 tokenizer，对照 AR、EAGLE 式 drafting、DFlash 与 DFlash 2；如果需要改变 target kernel，要单独公开。然后在实际部署硬件上扫描 prompt length、output length、concurrency 与 block size。

效果或采样一致性，与 TTFT、TPOT、tail latency、完成请求吞吐、峰值显存、每任务 GPU-seconds 分开测。profile 也拆开 draft、verification、sampling、cache handling 和 scheduling。扫描里要有关闭 speculation 的选项；自适应控制器应该有权判断投机在当前工况亏了。

采样方面，验证真实 conditional proposal 与 rejection 行为。经济账方面，把 draft 训练、feature cache 等成本按预期使用量摊销。服务方面，在相同 latency objective 下比较：饱和吞吐变高与交互延迟变低有关，需要分别测量。

相同占用设备容量下，某工况吞吐提升 3×，可以意味着每 token 的 GPU 时间大约降到三分之一。但这本身**不等于** FLOPs、能耗或 API 价格都降到三分之一。proposal 可能增加了算术运算，同时更好地利用原先闲置的 compute 或 memory bandwidth。

Draft 的选择依赖 target 和 serving 工况。缩窄 draft、稀疏访问历史、修复局部依赖，分别作用于 round cost 的不同项，组合后的效果需要用整轮单位时间内提交的验证输出衡量。
