{
  "slug": "slime-verl",
  "lang": "zh",
  "number": 19,
  "date": "2025-07-09",
  "title": "slime 与 verl：调度、Policy Lag 和恢复",
  "description": "在固定 GPU 预算下，从 rollout 布局、轨迹归约、策略校正、权重发布和恢复路径比较 slime 与 verl。",
  "category": "RL 系统",
  "kicker": "调度、策略与恢复",
  "tags": [
    "slime",
    "verl",
    "Agentic RL",
    "Async RL",
    "Megatron",
    "SGLang",
    "vLLM",
    "GRPO",
    "PPO",
    "Policy lag",
    "GPU 分配",
    "强化学习"
  ],
  "thesis": "RL 调度器会改变哪些经验进入 learner、经验有多旧，以及更新以哪个策略为锚点。比较 slime 和 verl，需要检查采样、更新与持久化的实现，再在相同总卡量下比较学习质量和 GPU-hours。",
  "visual_alt": "Rollout、带版本的轨迹组队列与 learner，通过权重发布回路连接，并标出持久 checkpoint 边界。",
  "updated": "2026-12-04",
  "date_event": "slime 公开介绍",
  "date_source": "slime-readme"
}

---

RL 框架通过工具执行、reward 计算、group 组装、策略统计量和权重发布，将采样动作连接到 optimizer update。这些阶段的调度同时影响吞吐和最终到达 learner 的经验。

**slime 的 Megatron–SGLang 路径比较直接，rollout 和数据契约贴近底层栈；verl 在这些选择之上放了一层覆盖更多后端的 engine 抽象，也提供同卡、分卡的调度器。** 两边都有较完整的 async 机制。抽象边界不同，留给使用者的集成工作也不同，具体取决于模型、训练目标和恢复要求。

这篇将 [Agentic RL](agentic-rl.zh.html) 和 [GPU 卡量规划](gpu-budget.zh.html) 中的问题落实到具体实现，重点分析调度器、serving engine 和队列的选择如何影响单位计算量下的学习质量。

## 比较框架，先固定版本 {#snapshots}

比较使用以下快照，检查时间为 **2026 年 11 月 30 日**。Async 路径持续变化，因此需要固定版本：

| 仓库 | 固定 commit | Commit 时间，UTC |
| --- | --- | --- |
| THUDM/slime | [e3b669fd1919](https://github.com/THUDM/slime/tree/e3b669fd1919b12e9c30749cbb11becfd6a271ce) | 2026 年 11 月 27 日 08:04 |
| verl-project/verl | [90b3f11fd7bf](https://github.com/verl-project/verl/tree/90b3f11fd7bf85ba4ab2ce7dbf8d7922bb145fd0) | 2026 年 11 月 30 日 04:53 |

下面的代码链接都指向这些 commit，时间用于标识所检查的版本，不代表文档最初的发布日期。这里结合了源码分析、项目方公布的结果和一个简单算术模型，没有新增两套框架的硬件对照实验。

对 verl，HybridFlow 论文解释了最初的混合编程与资源管理思路；当前入口已经选择 V1 trainer 和 `AgentLoopManagerTQ`，不能用早期论文直接推断今天每条 async 路径的行为。[@hybridflow] [@verl-trainer-dispatch]

## 后端、数据交换与 Agent 接口 {#architecture}

| 边界 | slime（上述版本） | verl（上述版本） |
| --- | --- | --- |
| Learner | Megatron，直接使用其模型与并行配置 | Engine Workers 封装统一 engine 接口，连接多个训练后端 |
| 生成 | SGLang engine 与路由 | 通过 rollout/server 接口使用 vLLM 或 SGLang |
| 数据交换 | Ray object store，或 straw 队列与持久 payload 引用 | V1 controller、TransferQueue、replay-buffer 策略和 AgentLoop |
| Agent 定制 | 单次执行的 generation/reward hook；改调度时使用整个 rollout hook | AgentLoop 实现及输出契约；model engine 和 scheduler 配置 |
| 第一个集成问题 | 这个具体模型能否走通 Megatron、SGLang 和权重转换？ | 这个 engine × model × rollout × scheduler 组合是否真正可用？ |

slime 的 README 和系统指南围绕训练、rollout、Data Buffer 组织核心。直接接入 Megatron 参数、转发 `--sglang-*` 参数，使底层栈保持可见。把 payload 改走 straw，会改变传输与持久化方式，训练与 serving 之间的接口仍然存在。[@slime-readme] [@slime-system-guide]

verl 当前的 Engine Workers 指南把 `TrainingWorker` 放在 `BaseEngine`/`EngineRegistry` 之上，接入 FSDP/FSDP2、Megatron、Automodel、TorchTitan、VeOmni；hybrid worker 再组合 actor、rollout 和可选 reference 角色。这层接口方便切换后端，但架构、精度、权重传输和异步模式的所有组合，并不一定都经过了验证。[@verl-readme] [@verl-engine-workers]

slime 有一个与[attention 成本](sparse-attention-cost.zh.html)直接相关的例子：Qwen3-Next GDN adapter 是在 **Megatron 内部**替换 layer specification。指南明确说明，自定义 GDN 参数与 gather 后的计算在 TP/CP ranks 上复制。启动配置支持 TP，不代表这些层获得了原生 TP 的显存与计算节省。“支持 Megatron 之外的架构”讲的是模型适配，不是替换训练后端。同样，slime 上游 README 提到独立的 vLLM 项目 **vime**，也不能据此认为上游 slime 已经接入 vLLM。[@slime-layer-adapters]

## “异步”包含几个独立决定 {#scheduling}

通常被归为“异步”的资源调度，实际上涉及四项独立选择：

1. **资源放置：**learner 与 rollout 共用 GPU，还是分成两个资源池？
2. **任务准入与消费：**生成请求能否并发？生成继续进行时，learner 能否消费已完成 group？
3. **续跑：**没完成的轨迹能否保留 prefix，跨训练边界或权重更新继续生成？
4. **状态归属：**未完成工作留在进程、object store，还是可恢复队列？

同步 trainer 也可以并发发送异步 HTTP 请求；独立 rollout 池也可以在 batch barrier 等待；partial rollout 则可以帮助同步循环保留慢请求的 prefix。任何单独一项，都不等于训练与生成已经 overlap。

slime 的 `train.py` 看起来是串行的：取 batch、训练、按需 checkpoint、更新权重。但 fully async rollout hook 启动了跨调用持续运行的后台 producer。默认 object-store 路径使用 manager 进程内的 worker；straw 路径选择分布式 producer。这些 CPU generation actors 向 GPU engine 发请求，并不是额外模型副本。Collector 只取所需的完整 group，保留多余结果，并施加 backpressure；aborted/pending 成员可以重试，已完成的同组成员可保留。权重发布仍然需要协调准入。这个版本的 fully async hook 显式拒绝 `evaluation=True`，因此评测需要另外接入受支持的路径。[@slime-driver] [@slime-scheduling] [@slime-async-implementation]

verl V1 把模式分为三种。`sync` 是基线；`colocate_async` 在共享池上进行 warmup 和 partial generation，不代表两份完整工作负载能同时占有全部 GPU 显存；`separate_async` 则使用独立 rollout GPU。当前实现中，trainer GPU **默认不创建 rollout engine**，只有 `hybrid_rollout.enable_switch=True` 才加入在合适空档借卡生成的能力。`hybrid_engine=False` 会关闭这一切换，上述切换路径也拒绝与 rollout 的 prefill/decode 分离同时使用。[@verl-v1-async] [@verl-separate-trainer]

这些机制需要分别调参。Producer 可以用并发掩盖工具等待，但受 serving 容量限制；预取可以缓解长尾，但会增加 policy age；持久化便于恢复，也增加序列化和 I/O。加长队列时，需要同时检查吞吐和训练数据的过期程度。

## 轨迹字段、Loss Mask 与样本归约 {#trajectory-contract}

Agent RL 至少应保留：实际采样 token IDs、模型动作 mask、行为策略 log-probabilities、reward 来源、group 身份、execution 身份及策略版本信息。还要保留预期续跑契约所需的多模态预处理、工具和环境状态。

slime 的 `Sample` 区分 `group_index`、`index`、`rollout_id`。一次执行经过 compaction 或 subagent 拆分后，可能对应多个训练片段；给这些片段相同的 `rollout_id`，reducer 才能在一次 execution 内平均，而不是把每段当成额外独立 rollout。Schema 同时带有 mask、rollout log-probabilities 和 weight versions。[@slime-sample-contract]

Segment reducer 决定样本权重。假设一次执行拆成四段，另一次保持一段，等权平均这五个 loss，前一次执行就占了四倍份额。这种加权需要属于预期的 loss 定义，否则序列化方式就改变了训练目标。

slime 的 agent 指南建议先从单次执行的 generation hook 开始，只有需要改变调度本身时才改整个 rollout hook。工具结果、observation、模板文本需要恰当的 loss mask；把最终对话 decode 成文本后再 tokenize，可能破坏与真实采样动作的对齐。[@slime-agent-contract]

当前 verl 的 `AgentLoopOutput` 同样包含 `prompt_ids`、`response_ids`、`response_mask` 和可选 `response_logprobs`，其 `as_dict` 把后者映射为 `rollout_log_probs`。这里基类的 `run` 契约返回一个 `AgentLoopOutput`；continuous-token merge helpers 在追加轮次时对齐 mask 和 log-probabilities。这里的 “Continuous Token” 是 token 边界构造机制，与连续向量 latent reasoning 无关。自定义 fan-out 或 compaction 流程，需要明确检查它如何变成 learner 的 grouped data；旧版概述中“未来讨论多输出”的表述，不能直接作为当前兼容性的判断。[@verl-agent-contract]

Mask 掉工具 observation，只移除了它直接的 policy-gradient 贡献；它依然影响后续模型动作。同理，mask 掉 partial rollout 的旧 prefix，也不会让剩余轨迹恢复为完全 on-policy：后续动作仍然以旧 prefix 为条件。

## 先分清三个策略，再讨论修正比例 {#policy-mismatch}

在一个已采样 history 上，区分：

- **q：**真正产生动作的行为分布，包含相关 serving 与 sampling 语义；
- **p₀：**作为 proximal anchor 的冻结 learner 策略；
- **pθ：**当前正在优化的策略。

暂时忽略 clipping，并确保比较的是同一 history 下同一 token 的概率：

$$
r_t=\frac{p_\theta(y_t\mid h_t)}{p_0(y_t\mid h_t)},\qquad
\rho_t=\frac{p_0(y_t\mid h_t)}{q_t(y_t\mid h_t)},\qquad
r_t\rho_t=\frac{p_\theta(y_t\mid h_t)}{q_t(y_t\mid h_t)}.
$$

第一个 ratio 控制 learner 相对锚点的更新，第二个处理 behavior mismatch。**同版本 train/serve 数值不一致，与旧版本采样，是两类不同的 mismatch 来源。** MoE routing replay 可以复现选中的 expert IDs，却不等于复现每个浮点操作。如果还有用于 KL 的 reference model，它是另一个角色，不能与 proximal anchor 混为一谈。[@slime-policy-mismatch] [@verl-rollout-correction]

这组代数有前提。服务端可能返回 temperature 或 top-p 处理之前的 log-probabilities，它们不自动等于真实采样概率；top-p 还可能删掉 support。必须核对 engine 的契约及所选目标函数的假设。在观测 prefix 上计算 tokenwise ratio，本身不足以修正整个 prefix 的分布。Clipping 和 rejection 又进一步引入 bias/variance 权衡。

具体实现也会改变结果。在这个版本的 slime loss helpers 中，vanilla TIS 会 clamp 修正权重；IcePop 则把区间外的权重置零，区间内保留原 ratio。这两个 helper 都返回原 mask，因此贡献变为零，不必然等于从 loss 分母中移除该 token。自定义 rejection hook 可以改 mask，外层 reducer 也有专门的归一化处理。看起来相似的 clipping 阈值，可能对应不同 estimator。[@slime-policy-loss] [@slime-importance-weights]

保存一个 batch 后，可以直接核对 token IDs、action mask、log-probability 差异、ratio 尾部、clipping/rejection 比例和 loss 分母。这些检查能暴露聚合 reward 曲线上不容易看出的 estimator 变化。

## Old Policy 的快照与恢复成本 {#old-policy-cost}

verl 的 decoupled 路径重新计算 learner 侧 old log-probabilities；bypass 路径直接把记录的 rollout log-probabilities 用作 `old_log_probs`。Bypass 确实省掉额外 forward，但也把 anchor 改成 behavior policy，不能当成同一目标下删除一个冗余操作。[@verl-trainer-base]

Separate-async 实现把存储成本暴露得很具体。对于 **N = `parameter_sync_step` > 1**，第一个 mini-batch 将 p₀ 保存到 CPU；之后每个 mini-batch 都先保存当前 learner 权重，恢复 p₀，计算 old log-probabilities，再恢复当前权重。当 N = 4 时，每个发布周期会调用 **四次模型镜像保存、六次恢复**。这是 API 层调用次数，不是已测搬运时间；真实流量取决于 tensor layout 和后端实现。N = 1 会显式跳过无用快照；bypass 也绕过这条快照路径。[@verl-separate-trainer]

该模式强制满足：

$$
\texttt{train\_batch\_size}
=\texttt{parameter\_sync\_step}\times\texttt{ppo\_mini\_batch\_size}.
$$

增大 sync interval N 可以摊薄发布成本，但也会改变 lag、batch 大小关系和 old-policy 恢复次数。瓶颈一旦落到 CPU 链路或主存，更多 GPU 算力就帮不上多少忙。选择 N，需要分别测量 old-logprob forward、snapshot/restore、actor update 和 publication 的耗时。

## 控制 policy lag，也是在选择训练数据 {#staleness}

Partial continuation 可能把多个版本产生的动作拼在一起。假设在第 k 个 token 后发生版本切换：

$$
q(y\mid x)=\prod_{t\le k}q_{v_0}(y_t\mid h_t)
\prod_{t>k}q_{v_1}(y_t\mid h_t).
$$

每个动作最初的概率仍然重要。把整条 response 统一标成最终版本，会丢失来源信息。为保存的 prefix 重建 KV 也有成本；保住 prefix token，不代表改权重后仍有有效 KV 可直接使用。[@slime-scheduling] [@verl-v1-async]

verl 有一个容易忽略的实现细节：异步 replay buffer 记录的是 prompt tag 的 `global_steps`。`drop` 对 terminal group 检查 **当前 step − prompt step + 1 > threshold**；`wait` 在某个 in-flight prompt 达到阈值时阻止消费。这种 prompt-step age，不能与一条轨迹中最新/最旧 token 权重版本的统计互换，更不能直接当成秒数。把阈值设为 `null` 会关闭这道版本控制。[@verl-replay-buffer]

Stale、动态过滤、失败的 group 会合并处理，async refill 按删掉的 group 数补充。它保证的是数量，而不必然是原始任务分布。由条件概率可得：

$$
P(x\mid\mathrm{retained})\propto P(x)\,P(\mathrm{retained}\mid x).
$$

一种可能的选择偏差是：困难 coding 任务更常调用慢工具、更容易过期，使 learner 接收的数据偏向简单任务。Prompt 大类比例平衡也不能排除这个问题：类内的 reward、长度过滤照样会改变 trajectory distribution。按 group 收集保住了比较单位，保留策略仍然在选择训练数据。

应按任务类型、长度、工具延迟、reward 统计准入、完成、过滤与消费，比较 retained population 和 offered workload。`wait` 用 learner 停顿换取更少的年龄丢弃；`drop` 会浪费已生成工作，也可能改变覆盖。没有一种策略天然适合所有 agent 环境。

## 先固定总卡量，再谈 overlap 节省 {#fixed-fleet}

在两段资源分配固定时，理想流水线可把串行的 R + T 变成稳态的 max(R, T)。但 colocated 基线可能让**两个阶段轮流使用整个卡池**，拆分后每阶段只分到一部分卡，此时 R 和 T 必须重测。

下面用一个小模型，在固定 GPU 总量下比较 overlap 收益。G 张卡完成一个 retained batch 的 rollout 和学习分别需要 R₀、T₀ 秒。给 rollout 分配 g 张，learner 分配 G − g 张，两阶段 scaling exponent 都设为 β，分卡模式额外丢弃的 group 比例为 d：

$$
R(g)=\frac{R_0(G/g)^\beta}{1-d},\qquad
T(G-g)=T_0\left(\frac{G}{G-g}\right)^\beta.
$$

再用刻意简化的可加开销表示：

$$
C_{\mathrm{colocate}}=R_0+T_0+H_c,\qquad
C_{\mathrm{split}}=\max(R(g),T(G-g))+H_s.
$$

本模型中，分卡后的首个 batch 需要 R + T + Hs，max 描述后续流水线节拍。它假设 buffer 足够、lag 可接受，没有建模拓扑变化、最小副本规模、reward 瓶颈、显存可行性，以及丢弃概率与生成成本的相关性。实际评估必须用实测 scaling curve 替换这些假设。

{{widget:rl-fleet}}

64 张卡、R₀ = 120 s、T₀ = 60 s、β = 1，且无开销、无丢弃时，允许连续分配的最优解是 **42⅔ 张 rollout、21⅓ 张 learner**。两阶段都需要 180 s，与全卡串行完全相同。在这个线性 scaling 假设下，overlap 不会增加固定卡池的总计算能力。如果按八卡组分配，40/24 的瓶颈已经是 192 s，还没算额外开销。

真实 async 仍然可能大幅提速：较小资源池可能有更好的 scaling efficiency；常驻 producer 可以掩盖波动的工具时延、减少 batch 长尾浪费；partial generation 可以保留工作；同卡轮换则可能付出昂贵的 offload/reload。反过来，分卡会重复驻留模型状态，也可能挤压 batch 容量。Async 的收益应来自它消除了哪些实际低效，并扣除自己的成本。

## 按有效 group 分 rollout 卡，再检查学习质量 {#allocation}

初步估计资源比例时，测 rollout 的**完整 retained groups/s**，以及 learner 的 consumed groups/s，并在可接受 lag 下匹配两边速率。Responses 变长就可能抬高原始 tokens/s，即使真正有用的训练进展已经变慢。

若一个 retained batch 需要 B 个 group，rollout 有效能力为 uR groups/s，learner 耗时为 T，最简单的瓶颈检查就是比较 B/uR 与 T。Retained rate 必须包含工具失败、reward 执行、动态过滤、过期丢弃。Group size 与慢成员同样重要：八个独立 sample slot 很快，不保证一个包含八个 sample 的 group 很快完成。

先验证放置能容纳 actor/optimizer/activation、rollout weights/KV，以及可能存在的 critic、reference、learned reward model。这个版本的 verl separate-async 路径要求 learned reward model 使用独立 resource pool，且拒绝 `naive`、`vllm_ipc` 等不适合该模式的权重传输后端。“GPU 数相加能装下”不是拓扑或显存证明。[@verl-separate-trainer]

随后在**总分配卡量不变**的前提下，扫描合法并行组；空闲卡也应计入 GPU-hours。除两边速率外，还要看 queue depth 和 policy age。一直满的队列，可能代表生产过量与经验变旧，而不是流水线健康。

如果不平衡随时间变化，动态借卡会有吸引力。verl 的 switcher 尝试在预期等待时间足以支付切换成本时，把空闲 learner GPU 借给 rollout。应把 weight load、request abort、cache reset、switch-back 开销，与实际多完成的有效 rollout 工作比较。先把基本资源配平，再引入更复杂切换，通常更容易定位收益。[@verl-v1-async]

## 发布权重是一套一致性协议 {#weight-publication}

Learner 完成 optimizer step，与 serving engine 对外可见新版本，是两个事件。中间还包括 tensor conversion、sharding redistribution、传输、加载，以及与 in-flight generation 的协调。

slime 的 distributed updater 递增 weight version，暂停 engine，按配置 flush cache，发送权重，执行适用的量化处理，再结合 barrier 恢复生成。Flush 与保留状态时使用不同 pause mode。Cache retention 是一个可配置取舍，不能默认每次续跑都已经用新权重重算 KV。Behavior 来源可能同时依赖 cache 历史和版本标签。[@slime-weight-publication]

可选 delta-weight 路径也比“少传字节”具体得多。指南描述的是基于磁盘的路径，依赖共享存储、host-local checkpoint 和修改过的 `/pull_weights` endpoint。先用完整 checkpoint 建立基底，恢复后也重新建立；按序 delta 重建并校验目标，再 reload。XOR patch 必须基于正确版本恰好执行一次；overwrite patch 在 patch 操作层面是幂等的，但外层版本协议依然不可省。[@slime-delta-weights]

应比较：

$$
T_{\mathrm{full\ transfer}}\quad\text{versus}\quad
T_{\mathrm{snapshot+diff+encode}}+T_{\mathrm{delta\ transfer}}
+T_{\mathrm{decode+reconstruct+verify}}.
$$

再纳入两条路径各自需要的 reload 与同步成本。链路慢时，只传差异字节可能缩短耗时；如果 CPU 处理或 reload 占主导，减少传输量就未必能缩短关键路径。传输量下降不能直接证明权重发布暂停更短。

## 恢复要对齐持久训练边界 {#recovery}

在内存里完成 optimizer step，不等于 model、optimizer、data cursor、replay state 已经共同提交。

slime 的恢复指南区分了“替换训练 worker、保留 serving actor”和“Ray cluster 整体丢失”。Retained-serving recovery 要求 Ray cluster 存活，也不会自动重新提交失败的 trainer job。持久 rollout 数据或 debug dumps 可以支持 replay，改变拓扑则可能改变 RNG 行为。[@slime-recovery-guide]

Straw checkpoint 路径等待模型写入和 rollout 状态完成后，再发布不可变的 joint commit marker。Recovery manager 保留 raw/converted batches，直到持久 checkpoint 允许释放。最后一次提交边界之后已经训练过的 batch，恢复时可能仍需重训。运行时释放 queue capacity，并不能证明 replay data 已经可以安全删除。[@slime-joint-checkpoint] [@slime-training-recovery]

在已安装 TransferQueue 支持 checkpoint 的前提下，verl V1 将 queue state 与 model、dataloader state 一起保存。恢复时保留 finished groups，而 pending/running prompts 会从保存的输入重新发出，并清除这些 prompts 的旧 trajectories。这与“每个中断的外部环境都从原指令精确续跑”是不同保证。[@verl-trainer-base]

到恢复这一步，agent 环境就很难被抽象掉了。保存 token 文本，撤销不了工具的副作用，也重建不了任意 sandbox。恢复机制需要明确 retry identity、环境的 reset 或 snapshot 规则，以及哪些工具请求可以安全重放。能续跑一条活着的 partial rollout，并没有回答进程死亡后的这些问题。

## verl 公布的耗时与比较条件 {#reported-results}

V1 async 指南公布了两组**项目方实验结果**。第一组在相同四节点预算下运行 150 steps，使用 Qwen3.5-35B-A3B、Megatron TP2/PP2/CP2/EP4、vLLM TP4、DAPO-Math-17k，prompt 上限 2,048、response 上限 32,768，batch 64、mini-batch 16、sync interval 4，并**启用 decoupled PPO**。[@verl-v1-async]

| 模式 | 该实验中的资源 | 150 steps 时间 | Aggregate tokens/s | 平均 response 长度 |
| --- | --- | --- | --- | --- |
| sync | 4 个 hybrid 节点 | 22.79 h | 12,053 | 12,720 |
| colocate_async | 4 个 hybrid 节点 | 14.72 h | 18,852 | 12,854 |
| separate_async | 2 hybrid + 2 standalone 节点 | 14.10 h | 18,829 | 12,288 |

这个表支持这些运行获得了显著加速。Response 长度不同，step 数相同不代表生成 token 数或 held-out quality 相同。第一组实验附带文字没有注明具体 GPU 型号和数量，不能从下一组实验借来 H100 配置填进去。

第二组明确使用 **3 × 8 H100**，其中两个 trainer/hybrid 节点、一个 standalone rollout 节点，EP8，**关闭 decoupled PPO**，比较前 100 steps。开启 switching 后，报告时间从 **13.15 h 降为 11.79 h**，mean reward 分别为 **0.7755、0.7762**。这是另一组实验，不能把它当成第一组之上的额外乘法加速。

两个表都没有比较 slime 与 verl，也不能替代重复运行、达到 held-out 目标所需时间及故障恢复测试。该 scheduler 的 validation 与尚未完成的训练轨迹共享 rollout capacity，因此评测耗时包含资源争用，并非隔离环境下的 evaluation generation 吞吐。

## 根据现有技术栈和集成成本选型 {#selection}

| 情况 | 合理起点 | 什么证据可能改变选择 |
| --- | --- | --- |
| 已有 Megatron + SGLang，且需要较多自定义 rollout 逻辑 | 先在 slime 打通完整路径 | 模型转换、adapter 复制成本或所需续跑/恢复路径过于昂贵 |
| 需要比较训练后端，或已有 vLLM serving 投入 | 先在 verl 验证准确组合 | 所需 engine/model/async 组合缺少已验证的 export、显存或恢复路径 |
| 显存紧张、rollout 短且较稳定 | 在任一系统建立同卡同步基线 | Offload/switch 或长尾成为主成本，需要 partial 或分卡调度 |
| 工具密集、时延变化大 | 评估常驻 producer、grouping、partial continuation，再评估 overlap | Stale filtering 改变覆盖；工具重试和环境 reset 比省下的 GPU 时间更贵 |
| 运行很长、失败概率不可忽略 | 先核对 queue/model 的持久边界，再调峰值吞吐 | 恢复重放太多工作，或无法满足环境契约 |

选型时可以先跑通一个 batch，再列出剩余的集成工作。需要切换后端，统一接口会方便一些；团队熟悉 Megatron–SGLang，直接接入也容易维护。还要单独评估 model export、轨迹归约和恢复机制需要改多少代码，这些往往决定了实际接入成本。

## 对照实验怎么设计 {#experiment}

1. **固定可执行栈。**记录仓库 commit、engine 与 Megatron 版本、model/tokenizer revision、精度、拓扑、目标函数、group size、采样参数、工具和 reward 实现。为每个可用组合保存可复现启动配置。
2. **验证一个已保存 batch。**检查原始 action IDs、mask、版本来源、log-probability 语义、segment/group reduction、reference-policy 角色。先固定权重比较 train/serve 分布，再判断差异中多少来自 policy lag。
3. **建立学习基线。**使用同一初始 checkpoint、prompt distribution、尽可能一致的数据顺序/seeds，以及独立 held-out verifier。先跑同步训练，把有意的算法变化与有意的调度变化分开。
4. **扫描同一总卡量。**测全卡 phase time，再测合法 rollout/learner 分配、partial rollout、可选借卡。改变 sync interval 时明确 batch 语义；纳入 host transfer、reward worker、publication、checkpoint、warmup、validation。
5. **审计真正被接受的数据。**记录 offered/completed/retained groups、模型动作 token、retry、丢弃计算、任务覆盖、queue age、token version spans、ratio 尾部、修正权重的 effective sample size。最后一项诊断权重退化，不等于独立成功任务数量。
6. **测学习与失败成本。**多 seed 绘制 held-out quality 随 wall time、allocated GPU-hours 的变化。在受控环境中分别中断 producer、learner、queue owner，检查恢复后的 cursor、retained groups、已提交 optimizer state 及重复工具副作用。

端到端比较应报告 held-out quality 对总 GPU-hours 的曲线，并计入恢复成本。Export 显存、轨迹归约、困难任务的保留和 checkpoint 重放成本，都可能改变这条曲线。沿着这些阶段追踪一个 batch，有助于把结果差异归因到具体组件。
