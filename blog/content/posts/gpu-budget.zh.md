{
  "slug": "gpu-budget",
  "lang": "zh",
  "number": 18,
  "date": "2024-01-18",
  "title": "GPU 卡池分配：Serving 容量与可训练模型规模",
  "description": "拿 256 张 H100 算一遍：先给满足 SLO 的推理服务留卡，再用训练期限、token 预算和单卡显存，反推能训多大的模型。",
  "category": "系统工程",
  "kicker": "推理需求与训练预算",
  "tags": [
    "GPU allocation",
    "Capacity planning",
    "Goodput",
    "MFU",
    "Chinchilla",
    "ZeRO",
    "TP",
    "PP",
    "DP",
    "RL rollout",
    "H100",
    "总卡量",
    "训练规模"
  ],
  "thesis": "先按推理负载和 SLO 预留完整副本，再检查训练期限、单卡显存、并行方式和数据预算，才能估算可训练的模型规模。",
  "visual_alt": "GPU 集群分成推理、平台保留和训练三部分，再分别用计算预算与显存约束筛选模型规模。",
  "updated": "2026-12-04",
  "date_event": "DistServe 论文发布",
  "date_source": "distserve"
}

---

在 serving 和训练之间分配卡池，需要先确定 serving 负载。到达轨迹与延迟要求决定必须保留多少完整副本，剩余设备与训练时间窗口再共同确定下一模型的计算预算。

固定推理／训练比例，无法反映这两类需求。副本数取决于延迟要求和输入输出分布；训练上限取决于数据 tokens、实际效率和每个 rank 的显存。任何一项改变，都可能让分配结果反过来。

下面用一池**假设的 256 张 H100**展开计算。负载和效率都是假设值，没有实测集群。计算器和 Python 脚本把这些输入暴露出来，可以替换成真实 profile 后重算。

## 在数卡之前，先定义 workload {#inputs}

计算需要两份配置：正在服务流量的模型，以及计划训练的模型。两者的架构、大小和精度未必相同。

| 输入 | 为什么影响结论 |
| --- | --- |
| GPU 型号、HBM、互联与节点布局 | 决定 kernel、状态容量与可行的并行组 |
| 峰值到达轨迹与模型组合 | 平均 QPS 会掩盖过载窗口 |
| Prompt/output 分布、prefix cache、图片与工具 | 改变 prefill、decode、encoder 与 KV 需求 |
| TTFT、token latency、请求级 SLO 达标率 | 决定有用的服务容量，而非不限延迟的吞吐 |
| 故障、升级与平台保留量 | 避免日常流量吃掉最后一组可部署副本 |
| 训练期限与可用时段 | 把剩余硬件转换成计算预算 |
| 数据 tokens、目标质量、optimizer 与并行方式 | 决定候选模型是否有意义、每个 rank 能否放下 |

本文先把“训练”限定为 full-parameter dense pretraining。SFT、LoRA、continued pretraining、MoE、loops 与 RL 的修改方式在后文说明。

## 用满足 SLO 的实测容量定推理卡量 {#serving}

定义 `q_SLO`：对指定 workload，在目标请求达标比例下，**每个完整 serving replica** 能持续承受的最大到达率。一个 replica 可以跨多张卡。压测应使用 open-loop arrivals 或真实流量回放，避免服务变慢后，客户端也跟着少发请求，掩盖实际过载。

TTFT 要包含排队；decode 除平均 TPOT 外，还应报告停顿或 token deadline。两个单独好看的延迟分位数，也不一定意味着同一批请求同时满足两项约束。

DistServe 在 TTFT 与 TPOT 约束下优化服务率，必要时分别放置 prefill 和 decode；Sarathi-Serve 则通过 chunked prefill 与 batch 组织缓解吞吐和延迟冲突。这些是与 workload 有关的选择，不能概括成所有部署都必须 PD 分离。[@distserve] [@sarathi-serve]

更新的 ConfluxServe 在一个 batch 内让 prefill 与 decode 使用不同并行方式共同执行。其评测按每个输出 token 的 deadline 定义请求是否达标，并在超过 95% attainment 的条件下测容量；实验是四或八张 H100 上的**单实例**，没有覆盖全局集群路由。这有助于理解该测什么，并不是本文算例的实测吞吐来源。[@confluxserve-2026]

对于同构 replicas，可以先用：

$$
R_{\mathrm{serve}}=
\left\lceil\frac{\lambda_{\mathrm{peak}}}{\alpha q_{\mathrm{SLO}}}\right\rceil
+r_{\mathrm{failure}},\qquad
G_{\mathrm{serve}}=g_{\mathrm{replica}}R_{\mathrm{serve}}.
$$

`α ≤ 1` 是可选运行余量，`r_failure` 按完整 replica 预留。若压测容量已经包含所需余量，就设 `α = 1`，避免重复打折。故障 reserve 必须对应真实故障域：一张卡、一台八卡主机、一个 zone 故障不是一回事。零流量时，计算器不分配服务副本；若仍需热备，可计入平台保留量。

多模型服务应分别计算副本池，再相加；只有实测支持混部共享时才能假设资源池化。PD 分离则要一起 profile prefill pool、decode pool 与 KV transfer。不能拿“总 tokens/s 除以单卡宣传吞吐”代替这一步。

KV 显存也是 admission constraint。PagedAttention 改善分配效率，输入输出增长仍要存状态。Little's law，即 `并发请求数 ≈ 到达率 × 请求驻留时间`，可以核对稳态流量，但不能保证突发场景的尾部容量。[@pagedattention]

## 一次具体的卡量分配 {#allocation}

使用以下**假设输入**：

| 项目 | 数值 |
| --- | --- |
| 总卡量 | 256 张 H100 SXM |
| Serving replica | 每组 8 张卡 |
| 峰值到达率 | 24 requests/s |
| 满足所选 SLO 的单 replica 容量 | 4 requests/s |
| 运行余量 | 使用该容量的 80% |
| 故障 reserve | 一个完整 replica |
| 其他平台保留量 | 8 张，用于评测、部署工作或其他承诺用途 |
| 训练分配粒度 | 8 张 |

计算为 `ceil(24 / (0.8 × 4)) + 1 = 9` 个 replicas，也就是 **72 张推理卡**。再扣掉独立的 8 张平台 reserve，**176 张留给训练**。

训练组大小为 `g_t` 时：

$$
G_{\mathrm{train}}=
g_t\left\lfloor
\frac{G_{\mathrm{total}}-G_{\mathrm{serve}}-G_{\mathrm{platform}}}{g_t}
\right\rfloor.
$$

只有分子非负时才能这样分配；否则连 serving 方案都不可行。取整也可能留下不足一个训练组的闲置卡。算例中的 176 张可以组成 22 个八卡节点，但仍假设这些节点具备所需互联和 placement 条件。

保持其他假设不变：

| 峰值 requests/s | 推理卡数 | 训练卡数 | 按后文计算假设，30 天训练 1T tokens 的 dense 参数上限 |
| --- | --- | --- | --- |
| 12 | 40 | 208 | 32.0B |
| 24 | 72 | 176 | 27.1B |
| 48 | 128 | 120 | 18.5B |
| 96 | 248 | 0 | 没有训练配额 |
| 120 | 需要 312 | 不可行 | 推理加保留量超过总卡数 |

流量变化时，需要重新计算分卡。在这组假设下，24 requests/s 看着很宽裕的比例，到 96 requests/s 时就凑不出训练 gang 了。

## 把可用时间转换成有效模型计算 {#compute}

对于同构设备和稳定配额：

$$
C_{\mathrm{available}}=
G_{\mathrm{train}}F_{\mathrm{peak}}\,
\mathrm{MFU}_{\mathrm{active}}\,u_{\mathrm{time}}\,T.
$$

`F_peak` 要用目标精度的 **dense** 峰值。`MFU_active` 表示活跃训练阶段的有效模型 FLOPs 相对峰值的比例；`u_time` 负责这些实测 active steps 之外的不可用窗口、checkpoint/restart 间隙等停机时间。

相乘这些系数之前，需要核对 MFU 的测量区间。它若已经包含同一段停机，再打利用率折扣就是扣两遍。分子也必须和后面的训练工作量一致：重计算可能已经压低 MFU，再通过 work multiplier 算一次，就重复计算了这部分开销。

NVIDIA 的 H100 SXM BF16 Tensor Core 规格带有 sparsity 脚注。本文使用约 **989 TFLOP/s 的 dense BF16**，不是约 1,979 TFLOP/s 的 sparse 数字。实际持续性能要由目标模型与并行配置测出。[@h100-spec]

假设 active MFU 为 40%，可用时间比例为 90%，训练期限 30 天：

$$
C=176\times989\cdot10^{12}\times0.40\times0.90
\times(30\times86400)
=1.6242\cdot10^{23}\ \mathrm{FLOPs}.
$$

如果卡量随时间变化，应对各窗口的有效吞吐积分。相同的总 GPU-hours，在资源碎片化、反复抢占，或不足以组成 model-parallel gang 时，未必完成相同进度。异构卡池也要用校准过的组级吞吐，直接相加厂商峰值，会忽略 straggler 和通信开销。

## 先指定数据预算，再反推参数量 {#parameters}

Dense Transformer 常用的参数乘法近似是：

$$
C_{\mathrm{required}}\approx 6ND.
$$

它大约对应一次 forward 加两份 backward 矩阵乘法。长上下文 attention 另有成本，见[注意力成本模型](sparse-attention-cost.zh.html#flops)。计算器为此保留显式修正项 `κ ≥ 1`：

$$
N_{\mathrm{compute}}=\frac{C_{\mathrm{available}}}{6\kappa D}.
$$

修正项和 MFU 的分子口径必须一致。若 MFU 本来就是拿 6ND proxy 除以实测耗时得到的，它已经吸收了遗漏工作的时间代价，就不能再通过 `κ` 扣一次。进入候选模型筛选后，优先采用直接测得的 tokens/s。

当 **D = 1T tokens、κ = 1** 时，得到 **27.07B dense parameters**。这是这些假设下的计算筛选上限，不是已经验证可跑的配置。70B 模型训练同样的 1T tokens，则需要 **77.58 天**，尚未加入输入没有涵盖的其他成本。

如果数据量也可以决策，另设 `D = ρN`：

$$
N_{\rho}=\sqrt{\frac{C_{\mathrm{available}}}{6\kappa\rho}},
\qquad D_\rho=\rho N_\rho.
$$

Chinchilla 研究说明，模型与数据应一起分配计算预算。示意性地取 **ρ = 20 tokens/parameter**，得到 **36.79B 参数、735.80B tokens**。20 不是普适的数据下限、固定最优值或质量保证。这里是**两个不同方案**：固定 1T 数据的 27.07B，与改变数据预算后的 36.79B；不能把两个数字当成同一训练任务的独立约束，再机械取较小值。[@chinchilla]

参数上限只有结合数据或能力要求才有意义。Token 的质量、重复度和领域覆盖不同，只做一次 optimizer step 在形式上也算训练，却无法说明模型是否有用。

## 检查每个 rank 的显存，不只加总 HBM {#memory}

先指定一种 mixed-precision Adam 布局：BF16 weights 2 bytes、BF16 gradients 2 bytes、FP32 master weights 4 bytes、两份 FP32 moments 8 bytes，合计 **16 bytes/parameter**，尚不含 activation 和 buffers。FP32 gradients、其他 optimizer 或 offload 都会改变它。

在均衡的 tensor/pipeline partitioning 下，记 `p = TP × PP`、`d = DP`。每卡的理想化 model-state 显存为：

| Sharding | 本地模型分区每参数占用字节 |
| --- | --- |
| 无 ZeRO | 16 |
| ZeRO-1 | `4 + 12/d` |
| ZeRO-2 | `2 + 14/d` |
| ZeRO-3 | `16/d` |

把系数乘以 `N/p`。ZeRO 各阶段依次切分 optimizer state、gradients、parameters，也会改变通信和临时 materialization；上面的静态状态公式不预测这些代价。[@zero]

176 张训练卡选择 **TP = 8、PP = 1、DP = 22**，使用 ZeRO-1。假设 profile 后，扣除 activation、workspace 和安全余量，每个 rank 还可以拿 **40 GiB 存 model state**：

$$
N_{\mathrm{state}}=
\frac{40\cdot2^{30}\cdot8}{4+12/22}
=75.59\cdot10^9.
$$

状态容量上限大于 27.07B 的计算上限，因此**在该假设布局下**，先卡住的是时限内计算预算。相同显存预算不使用 ZeRO 时，状态上限只有 **21.47B**。

实际可行性还要看最大显存 rank、最大 gathered layer、optimizer/update 峰值、activation shape、pipeline 不均衡与并行维度整除。Megatron 的分析说明，TP、PP、DP 必须结合拓扑与调度选择。整个集群的“空闲 HBM 总和”并不足够。[@megatron-scaling]

`min(计算上限, 模型状态上限)` 可以用于初筛。随后按目标 sequence length、microbatch 和 checkpointing 跑一段预热后的代表性训练，用 step time 与 peak memory 替换粗略边界。

## 调整假设，也检查不可行的情况 {#calculator}

{{widget:fleet-budget}}

统一单位为十进制 **B = 10⁹ 参数**、**T = 10¹² tokens**，以及二进制 **GiB = 2³⁰ bytes**；TFLOP/s 使用 10¹² FLOP/s。Attention/work multiplier 默认设为 1，让算例明确展示简单 6ND 估算。

可下载[独立 Python 计算器](resources/gpu_budget.py)，只依赖标准库，采用相同假设，输出分卡结果和两种参数量估计。它只做算术，不会提交训练任务或压测硬件。

    python gpu_budget.py --total-gpus 256 --peak-rps 24 \
      --replica-rps 4 --replica-gpus 8 --days 30 --tokens-t 1

`--help` 可以查看全部参数。把 workload profile、实测 training step 和输出一起保存，可以复查规划决定。以后流量、软件或目标模型变化，就能回头检查这些输入。

## MoE、Loops 和微调的估算方式 {#variants}

MoE 的 **total parameters** 主要决定权重与 optimizer 驻留，**activated computation** 更接近算术成本；shared experts、attention、routing 和 expert imbalance 还要另算。200B 总参数、20B 激活的 MoE，计算开销和模型状态显存需要分别估算，不能混用两个参数量。Expert parallel 也会改变每份状态所属的 DP group。

Looped model 的权重绑定减少唯一参数存储，重复 core visits 仍执行计算，并可能保留各自状态。“计算等效 dense size”既不是 checkpoint 大小，也不是知识容量保证。

SFT 与 continued pretraining 的增量数据量可能小得多，但 base model 仍占显存。LoRA 节省可训练参数的 optimizer state；forward、经过 frozen backbone 的大量 backward、activation 与 base weights 仍在。把 adapter 参数量直接代入 `6ND` 是错误的。

这与[latent reasoning 实现指南](latent-reasoning.zh.html)和[Looped Transformer 成本分析](looped-transformers.zh.html)直接相连。

## 如果“推理”指 RL rollout，要改用流水线模型 {#rl}

如果“推理”指 RL rollout，需要使用另一种分配模型。线上流量有服务承诺，rollout 则向学习流水线供数据。流水线还要付 learner update、reward/verifier、可能的 reference/critic、环境和权重同步的成本。前面的 dense pretraining 预算没有算过它们。

HybridFlow/verl 专门研究 generation 与 training 之间的 placement 和 actor resharding。Colocation 可以跨阶段复用显存，独立池可以重叠工作，也可能复制状态或引入传输；最佳分配依赖具体 dataflow。[@hybridflow]

同步 iteration 应把有依赖的阶段时间逐项列出来。异步流水线可以先用下面的速率平衡条件：

$$
G_r q_r\approx\frac{G_\ell q_\ell}{e}.
$$

`q_r` 是每卡每秒生成的 rollout tokens，`q_ℓ` 是 learner 每卡每秒处理的 tokens，`e` 是每个新 token 被 learner 重用的遍数。使用前先把 prompt 工作量与 masking 换算成一致的 token-work 单位。

作为**假设速率算例**，取 `q_r = 20`、`q_ℓ = 400`、`e = 4`，得到 `G_r/G_ℓ ≈ 5`。176 张按八卡分组，可以用 144 张 rollout、32 张 learner，对应 **2,880 与 3,200 fresh-token equivalents/s**，尚未加入辅助阶段。这不是实测单卡 benchmark，也不是普适推荐比例。

随后还要检查 reward 吞吐、环境延迟、rollout 长度尾部、权重同步流量、policy staleness 上限和实际显存 placement。如果 pipeline 同步执行，只平衡重叠速率还不够，应比较包含 resharding 的整轮耗时。也不能一边把 serving reserve 借给训练，一边继续把它记作随时可用的 failover 容量。

## 借用空闲推理卡的条件 {#elastic}

弹性策略可以保留稳定训练核心，再把非高峰资源借给可 checkpoint 的任务、数据生成、评测或专门辅助计算。回收延迟与 checkpoint/restart 要计入预算，也要测共享资源时的 serving SLO。算术单元空闲，不代表 HBM 带宽和网络也空闲。

近期 ZO-Curv 很有启发：forward-only 设备估计 curvature，另一侧继续 first-order training。论文研究 125M–1.5B 模型，主要时间指标计算 training critical path，排除了并发 curvature evaluation；另报告了八卡 H100 节点上 **4 张 learner 加 4 张 forward-only pool** 的拆分实验。[@zo-curv-2026]

这项结果说明的是达到目标 loss 的耗时。卡池层面还需要比较另一项指标：相对于全部设备做普通训练，总 GPU 时间如何变化。线上 serving 还需要干扰测试。原本会闲着的容量，也可以有回收成本和期限。

## 按真正会上线的模型，重算一次分卡 {#decision}

如果新模型以后也服务这份 workload，它的 serving 需求还会反过来影响分卡。每个候选规模、架构和数据预算，都要有自己的 `q_SLO(N)` 与 serving footprint。重算剩余训练配额，再查期限。小模型的请求容量，不能替大模型未来的分卡方案作保证。

Beyond Chinchilla-Optimal 把 inference demand 加入目标，发现一些情况下更适合训练更小、数据更多的模型。其长数据比实验也提醒：不能把 scaling fit 任意外推到拟合区间之外。训练计算最优，与整个生命周期成本最优，是不同目标。[@beyond-chinchilla]

最终可以保留几组候选配置：每组包含模型、数据、服务副本数、并行布局、预计完成时间、峰值显存、实测质量和不确定范围。扫流量、active MFU、可用时段和输出长度；attention、quantization、speculation 或 loop count 变化后重新 profile，因为 serving capacity 会反过来改变卡量分配。

对本文明确列出的假设，算术答案是：**72 张推理卡、8 张平台保留、176 张训练卡；30 天训练 1T tokens，大约对应 27.1B dense 参数的计算上限。** 实际分卡方案仍需用选定模型的流量回放和训练 profile 确认。
