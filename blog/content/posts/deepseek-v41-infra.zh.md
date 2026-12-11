{
  "slug": "deepseek-v41-infra",
  "lang": "zh",
  "number": 20,
  "date": "2026-11-06",
  "title": "DeepSeek V4.1 Flash：CSA2、MoE 与 Infra 成本",
  "description": "CED、CSA2 和 MoE 的成本，以及 VLM 训练中的 mixed-grid 合批、CUDA Graph 实测、长文档 CP 方案和 DCP 恢复验证。",
  "category": "模型基础设施",
  "kicker": "架构、算子与关键路径",
  "tags": [
    "DeepSeek",
    "V4.1 Flash",
    "CSA2",
    "CSA",
    "MFU",
    "HFU",
    "MoE",
    "All-to-All",
    "PP",
    "CED",
    "FP4",
    "MegaMoE",
    "DeepEP",
    "FlashMLA",
    "推理优化",
    "稀疏注意力",
    "VLM 训练",
    "Mixed-grid",
    "CUDA Graph",
    "DCP",
    "训练恢复"
  ],
  "thesis": "V4.1 Flash 通过 CED、CSA2、低比特缓存和融合 kernel 减少重复计算、状态存储与执行开销。评估这些优化，需要比较相同质量下的耗时和满足 SLO 的有效吞吐，MFU 只能反映其中一部分。",
  "visual_alt": "Causal encoder 向共享 global KV 和 decoder 传递状态。三个 encoder store 和一个 decoder store 支持跨层复用；局部 SWA 仍由各层独立维护。",
  "updated": "2026-12-04",
  "date_event": "vLLM 关于 DeepSeek-V4.1 的 Async RL 文章",
  "date_source": "vllm-async-2026"
}

---

长时间运行的 Agent 需要不断处理新工具结果，同时保留早先的上下文。DeepSeek V4.1 Flash 通过 prompt 计算、KV 存储、稀疏索引和 kernel 执行上的改动，减少这类负载中不同部分的推理成本。

**V4.1 Flash 使用纯 Compressed Sparse Attention 2，也就是 CSA2；CSA＋HCA 混合属于 V4。** 这一区别会影响加速归因：更快的 CSA kernel 缩短已有工作的执行时间，共享索引和存储则直接减少部分工作。[@deepseek-v4] [@deepseek-v41-report]

下面先拆开必需 FLOPs、驻留字节数与关键路径耗时，再结合一组 [VLM 训练实验](#training-experiments)，分析视觉合批、CSA 发射开销、CP 和训练恢复。

## 模型配置与成本指标 {#version}

| 项目 | V4.1 Flash 披露内容 | 对 infra 的意义 |
| --- | --- | --- |
| Backbone | 552B 参数；40 层分成 20 层 causal encoder 和 20 层 decoder | 权重容量和激活算量需要分别计算 |
| 条件记忆 | 另有 196B Engram 参数 | embedding 放置、lookup 流量与优化器状态需要单独计入 |
| 激活参数 | prefill 每输入 token 约 8B；decode 每输出 token 约 16B | 输入、输出容量需要分别估算 |
| Global attention | CSA2；backbone 最初两层仅使用 SWA | 跨层共享与 index 复用替代 V4 的 CSA/HCA 组合 |
| MoE | 每层 1 个 shared expert、384 个 routed expert；每 token 选 6 个 routed expert | 激活算量小，仍需要路由与分布式专家容量 |
| 上下文 | 最多 1,048,576 tokens；SWA window 为 128 | 持续增长的 global cache 与有界局部状态具有不同生命周期 |

这些数值来自报告 §2、§4.2 及发布配置。配置中的三个额外 draft layer 不属于 40 层 backbone。“552B”不包含另加的 196B Engram 表；“8B prefill”也不是训练参数量。[@deepseek-v41-report] [@deepseek-v41-config]

相关的成本指标有四类：**训练每个有效 token 及达到目标质量的耗时；每个 uncached token 的 prefill 耗时；每个最终接受输出 token 的 decode 耗时；每个活跃或缓存会话保留、搬运的字节数。** 容量规划只看一个总 tokens/s，会丢掉太多负载构成的信息。

## MFU 下降，系统仍然可能明显变快 {#mfu}

对于同型号 GPU 组成的卡池，常用的训练定义是：

$$
\mathrm{MFU}=
\frac{F_{\mathrm{model,\ step}}}
{t_{\mathrm{step}}\,G\,P_{\mathrm{peak}}}.
$$

分子是声明口径下模型必需的前后向算量；分母是耗时乘以对应设备峰值。PaLM 的定义把 activation rematerialization 排除在模型工作量之外，并讨论了包含实现额外算量的 HFU。优化器工作是否计入、统计范围及精度口径也需要明确。[@palm-mfu]

放到 CSA2，需要注意三件事：

1. **没有执行的稠密交互不能计入稀疏模型算量。** 把它们加进分子会高估 MFU。可以另报 dense-equivalent throughput，但不能把它当作这里的 MFU。
2. **可学习的 indexer 和 compressor 也是模型的一部分。** 必需的浮点计算应纳入声明的模型算量口径。top-k 比较、地址计算、gather/scatter 和网络传输主要需要其他指标；笼统把所有 indexer 工作都当作“不计 MFU 的杂活”，会漏掉重要架构成本。
3. **HFU 不是带宽或同步开销表。** HFU 与 MFU 差距大，可能源于重计算或额外浮点工作，并不能据此认定问题来自 gather、空转或 All-to-All。

假设一个系统的聚合峰值是 1,000 TFLOP/s。稠密 step 需要 100 TFLOP、耗时 250 ms，MFU 是 40%；稀疏 step 需要 25 TFLOP、耗时 100 ms，MFU 是 25%，但 step 已经**快了 2.5 倍**。这里假定 batch 同样有用、质量达标；这是算术示例，不是 DeepSeek 实测。

{{widget:infra-mfu}}

这个例子中，MFU 降低的同时，batch 完成时间缩短。固定模型、精度和 batch 后，MFU 可以用来追踪暴露开销；跨架构比较时，还需要结合必需工作量的变化解释。

BF16/FP8/FP4 混合执行时，应分别报告各精度算量，或给出明确的等效 FLOP 口径及匹配的峰值。Attention 稀疏不意味着可以使用 GPU 的 **2:4 structured-sparsity 峰值**。V4.1 报告的 BF16-equivalent decode 曲线对 BF16、FP8、FP4 分别使用 1、0.5、0.25 权重；这是计算口径，不是实测延迟比例。[@deepseek-v41-report]

所引来源没有建立普适的“原生 CSA 训练 MFU 3–10%”“优化后 20%”“稠密 attention 35–55%”范围。要让某个百分比对选型有用，还得知道模型、序列长度、batch、所选 k、硬件、精度、拓扑、kernel、前后向范围和峰值口径。

## CED 从 prompt 处理中移走大部分 decoder 工作 {#ced}

传统 decoder-only 模型的 prompt 要通过所有层，因为每层都需要生成自己的 KV。CED 改变了这条依赖：decoder 的 **global KV 直接从 causal encoder 最后一层 hidden states 投影得到**，不再要求所有 prompt 位置逐层通过 decoder。

局部 SWA 仍然由各层独立生成，所以 decoder 还要准备局部状态。采用 bounded replay 后，只需处理 prompt 尾部的一小段。忽略各层成本差异、投影和调度开销，报告对长 prompt 的算量解释是：

$$
NL\quad\longrightarrow\quad
N\frac{L}{2}+\min(N,W)\frac{L}{2},
\qquad L=40,\ W=128.
$$

N 远大于 W 时，layer-token 工作量接近减半；输入短时，边界工作占比更大。这是 prefill 机制，不能泛化成 decoding、training 或所有请求一律快两倍。局部状态重建中的近似将在后文单独讨论。[@deepseek-v41-report]

CED 边界增加了一些层计算估算没有包含的 runtime 成本。DeepInfer 在这里压紧保留的 hidden states、residual state 和稀疏路由行，再清理派生的候选调度 metadata。在 CP 下，压紧后的贡献可能还需要 all-gather 和第二次选择。如果 GEMM 仍然处理被 mask 的行，那部分计算就没有省掉。[@deepinfer-yoco]

这也改变容量规划：应按实际输入/输出比例及 cache-hit 分布，为 prefill、decode 分别分卡。不能把“8B active”直接代入通用训练公式；backbone 训练仍涉及 encoder、decoder 计算及相应梯度。

## CSA2 降低了存储和搜索历史的重复次数 {#csa2}

CSA2 把 **KV 共享**与**选择结果共享**分开设计：

| 模式 | Global main KV 与 indexer K | Top-k 选择 | 每层仍独立维护 |
| --- | --- | --- | --- |
| Full | 生成新的共享 store | 重新算 score 和 indices | Main Q、SWA KV |
| Reindex | 复用前面的 store | 用自己的 indexer Q 重新选择 | Main Q、SWA KV |
| Reuse | 复用 store | 复用针对该 store 的最新 indices | Main Q、SWA KV |

最初两层仅使用 SWA。其余 18 个 encoder layer 分成三组，每组一层 Full、五层 Reuse，压缩比为 2。20 个 decoder layer 的压缩比为 1，共一层 Full、四层 Reindex、15 层 Reuse。因此 backbone 一共有 **4 个 global-KV producer、8 个 index producer、30 层 CSA2 Reuse**。按从零开始的层号，KV source 是 2、8、14、20；index source 是 2、8、14、20、24、28、32、36。[@deepseek-v41-config]

CSA2 也简化了旧 compressor：去掉 CSA 中相邻压缩项重叠的 2m-token 范围，以及压缩阶段的绝对位置 embedding；indexer K 从 main KV 投影得到，不再单独从 hidden states 走一条压缩路径。

在 decoder 内，首个 Full layer 一边选择自己的 top-512，一边建立更大的候选池：最多 **2,048 blocks × 8 positions = 16,384 个位置**。每个 block 用其内部最大的 position score 评分。后续 Reindex layer 在这个池中选择各自的 top-512；Reuse layer 不重新打分。这个限制配套进行了 post-training 适配。[@deepseek-v41-report]

剩余选择工作可以通过 indexer 打分位置数估计：设 decode context 为 N，统计生成一个新 token 时需要打分的位置。忽略 block 尾部、mask 等细节，按披露布局约为：

$$
3\frac{N}{2}+N+4\min(N,16384).
$$

索引成本并不恒定：三个 encoder Full layer，以及 decoder 首个 Full layer，仍需扫描可见历史；只有后面的 decoder indexer 的搜索范围被限制。因此，“attention 只选 top-512”也不表示整层只会读取 512 条历史。

实现中，可复用的调度 metadata 与当前 query 对应的新 score 是两回事，候选池局部位置还要转换成 cache 地址。**布局 metadata 可以提前准备，一般不能提前知道任意未来 query 的 top-k。** CSA2 能复用选择，是因为模型本身允许这么做。[@deepinfer-indexer]

## 890 bytes/token 是怎么算出来的 {#cache}

890 字节这个数值得拆开算，scale 字节和跨层共享在里面都很关键。把配置与 cache format 对上，可以得到：

| 存储项 | Payload 与 scale | 每个存储 entry 的字节数 |
| --- | --- | --- |
| Main KV | 512 个 E2M1 值，每 16 个值一个 E4M3 scale | 256 + 32 = **288** |
| Indexer K | 128 个 E2M1 值，每 32 个值一个 UE8M0 scale | 64 + 4 = **68** |
| 局部 SWA KV | 512 个 FP8 值，每 32 个值一个 scale | 512 + 16 = **528** |

三个 encoder store 各自每两个原始 token 存一条 entry；decoder store 每 token 存一条。因此：

$$
b_{\mathrm{global}}
=\left(\frac{3}{2}+1\right)(288+68)
=890\ \mathrm{bytes/token}.
$$

在 1,048,576 tokens 下，一个逻辑序列在整个 backbone 的原始 global-cache payload 是 **890 MiB，约 0.87 GiB**。这不包含 SWA、page padding、metadata、临时 buffer、权重、draft state，以及并行方案引入的复制。Scale 字节不能漏算。[@deepinfer-cache-formats] [@flashmla-v41]

两种 FP4 格式的用途也不同。Indexer 用 MXFP4 做低精度计算；main KV 使用更细粒度 E4M3 scale 的 E2M1，按报告采用类似 NVFP4、但去掉第二级 global scale 的布局，attention 前再反量化。**四比特缓存不代表 attention GEMM 在 FP4 下执行。** SWA 因量化更敏感而保留 FP8；main KV 的 QAT 在 post-training 引入。[@deepseek-v41-report]

“这次 query 读多少历史”和“为后续 query 留多少历史”是两个独立的量。稀疏选择主要改变前者，压缩、跨层共享和量化改变后者。从 attention 提速推到 HBM 容量时，这个区别不能丢。

## 剩余稀疏路径怎样跑得高效 {#kernels}

稀疏 attention 带来选择、不规则访存和反量化，同时删掉了大量容易计数的 matmul，使固定开销更显眼。这些因素都不意味着稀疏路径中的每次 tensor-core 操作必然是小矩阵。

Kernel 优化可以按所减少的中间 buffer 或依赖分类：

| 路径 | 具体优化 | 减少什么 |
| --- | --- | --- |
| Top-k | DeepSelect 连续扫描 block，按不断提高的阈值过滤，在 shared memory 压紧候选 | 重读全局显存及选择工作 |
| 稀疏 attention | FlashMLA 融合周围的 RoPE、attention、输出 conjugate RoPE 和 FP8 cast | 中间结果读写及小 kernel launch |
| 残差混合 | Single-Pass mHC 改变 mixing coefficient 的使用时机；Mega-mHC 融合 residual update、mixing、prediction、pre-norm 和转换 | 数据依赖导致的额外 residual 扫描 |
| 路由、转换与专家 | TileKernels、DeepGEMM 的专门路径，grouped/masked GEMM 与融合 MoE | Packing/casting 开销、host 依赖及中间 buffer |

DeepSelect 按连续 block 读取一遍 score 输入，在更小的候选 buffer 上工作。它的 compaction 期望工作量分析假设 block 访问顺序随机，最初的输入扫描仍然是线性的。实现还使用 bit mask，以及适用于部分小 batch 场景的 CTA cluster。这是在规整**选择过程的执行**，无需强行把模型最终的 token-level selection 改成 block attention。[@deepselect-algorithm]

索引排序本身也有代价。DeepSelect 建议：下游允许时，关闭 sorted indices 以及不需要的 value 输出；而本次检查的 DeepInfer 路径确实要求 sorted indices。要去掉它，需要检查下游布局、数值顺序及可复现性。TopK 宣传的加速范围对应特定 torch.topk 对照，不是整模型收益。[@deepselect-current] [@deepinfer-indexer]

FlashMLA 当前融合 API 还具备可选 Q-normalization，V4 使用它，**对应的 V4.1 路径不使用它**。CUDA 集成也需要预先准备权重布局。必须固定版本：本次 README 明确说明，2026 年 9 月的更新已从当前分支移除旧模型与 Hopper 支持。[@flashmla-v41]

一个历史例子能说明硬件瓶颈。V3.2/Hopper 的 sparse decode 技术笔记发现 CUDA core 反量化拖慢执行，于是用 distributed shared memory，在两个处理不同 query head 的 CTA 之间共享反量化 KV。在 H800、batch 128、128 query heads、两个 query 位置、top-k 2048 的条件下，报告的 kernel 性能从 **250 提到 410 TFLOP/s**。这是明确配置下的稀疏 kernel 结果，不是 V4.1 训练 MFU；它也说明，不能预设所有稀疏 kernel 都有一个很低的利用率上限。[@flashmla-hopper-sparse]

对于 mHC 的四条 residual stream，报告中的 activation traffic 从 (4n + 4)d 降到 (2n + 2)d；n = 4 时，即 **20d 降到 10d**。减半的是所述 residual 路径流量，不是整层流量。实现依赖把 mixing coefficient 的数据依赖平移一个 block，属于架构修改，不能理解成编译器任意融合。报告在 pre-training 仍使用多 kernel 实现，部署时才用 Mega-mHC。[@deepseek-v41-report]

完成这些改动后，报告称一层 **CSA2 Reuse-mode layer** 在 prefill 只需 15 个 kernel，decode 只需 11 个；Full、Reindex layer 还有额外工作。TileKernels 和 DeepGEMM 的公开接口展示了周边 primitive，但库中存在这些能力，并不证明每个框架都集成了相同执行图。[@tilekernels-current] [@deepgemm-current]

## MegaMoE 的 expert wave 调度与通信瓶颈 {#moe}

一个 routed MoE forward 逻辑上包含：

**router → dispatch → expert 的 gate/up/down 计算 → combine。**

Dispatch、combine 是每层 **forward** 的两次逻辑 token 交换。Backward 还有相应的反向/转置通信，以及其他训练 collective。说整个训练层只有“两次 All-to-All”，会漏掉重要工作。

All-to-All API 也不天然等于 full-device barrier。NCCL 通常在指定 stream 上异步 enqueue；数据依赖、落后的 rank、输出就绪条件，以及某些 grouped multi-stream 调用仍会造成同步。独立 stream 提供调度空间，但不会让缺失数据提前到达，也不会凭空增加带宽。[@nccl-stream-semantics]

V4 报告 §3.1 给出 MegaMoE 更具体的做法：把专家分成 **waves**。一组专家的通信就绪，即可开始计算，不必等待所有专家；当前 wave 计算、下个 wave dispatch、已完成 wave combine 重叠进行。融合 kernel 跨越通信和 expert compute 阶段。这对 RL rollout 尾部的小而不均匀 batch 尤其相关。[@deepseek-v4]

V4 报告相对自己的非融合 MoE baseline 给出 1.50–1.73×，延迟敏感场景最高 1.96×。这是作者对该 EP/MoE 方案的报告，**不能作为 V4.1 整模型倍速**。V4.1 明确把 Mega-MoE 列入 inference kernel flow；当前 DeepGEMM 接口支持 FP8 输入配 FP8/FP4 expert 权重。[@deepseek-v41-report] [@deepgemm-current]

能否完全隐藏通信，可以先估算计算量与通信量的比值。SwiGLU expert 的 hidden size 为 h、intermediate size 为 d 时，每个 token-expert pair 的 forward 约需 6hd FLOPs。如果 dispatch 每元素一字节、combine 两字节：

$$
\frac{V_{\mathrm{comp}}}{V_{\mathrm{comm}}}
\approx\frac{6hd}{h(1+2)}=2d.
$$

在理想 overlap 下，要隐藏通信，可用计算与网络之比 C/B 不能高于这个工作量/字节比。代入 V4.1 Flash 的 d = 2304，得到 **4,608 FLOPs/byte**。这只是粗略的资源平衡检查，并非实际集群的测量阈值；这里还没计入 scale、metadata、expert imbalance、节点聚合、本地专家、协议、延迟及共享资源竞争。

低精度 GEMM 更快、expert 更小，会让**可用于掩盖通信的计算时间更短**。Kernel 变好了，网络约束反而可能更明显。做融合时，把拓扑、负载均衡和计算一起看就更必要了。

本次 DeepEP V2.x 使用 NCCL Gin 后端，并明确说明 EP dispatch/combine 需要 SM；旧 V1/NVSHMEM 接口已经移除。不能把旧的“zero-SM”或 API 描述套到当前路径。独立通信 kernel、融合 MegaMoE、通用 NCCL collective 是相关但不能互换的实现标签。[@deepep-current]

## PP 除了 activation，还要传共享 attention 状态 {#pipeline}

首先分清三种粒度：

| 粒度 | 调度单位 | 可以隐藏的依赖 |
| --- | --- | --- |
| 外层 pipeline parallelism | 按层划分的 stage，以及 batch microbatch | Stage 边界传输与其他 microbatch 的有效工作 |
| Virtual/interleaved PP | 一张物理卡上的多个 model chunk | 部分 stage 空闲，但增加调度与状态成本 |
| 内层 MoE pipeline | 同一层中的 token chunk 或 expert wave | 就绪 expert 计算下的 dispatch/combine |

MoE 模型通常在同一个 Transformer block 中包含 attention 与 MoE，并不天然交替排列成“稠密 attention stage”和“MoE stage”。Stage 平衡应根据**实测前后向关键路径、状态生命周期与暴露通信**，还要考虑 Full、Reindex、Reuse、Engram 分别落在哪个 stage。

V4.1 有一个特别的 PP 难点：共享 KV/index 的 producer 与 consumer 可能位于不同 stage。报告给出三项设计：

- **Shadow indexer：**在参与 stage 上放轻量可执行副本；优化器及 checkpoint 仍由单一逻辑参数 owner 负责，同时进行必要的参数同步和梯度聚合。
- **扩展 P2P payload：**把下游需要的中间表示与稀疏路由信息送过去，并与 CP 的分片方式保持一致。
- **按 microbatch 管理共享状态：**跨 forward、activation recompute、backward 保留状态，直到最后一个 consumer 完成再释放。

跨层复用还会改变 indexer 输出的生命周期。共享减少了算量和重复 KV，一些 buffer 却需要保留更久，或者跨过 stage 边界，这会改变训练峰值显存和 PP 平衡。把 stage 间 activation 称作“小开销”之前，也得先把 mHC 的四条 residual stream 算进去。[@deepseek-v41-report]

拓扑沿革也要准确归属。**V3 的 node-limited routing 允许每个 token 最多去四个节点**，并不是所有 expert 都限制在一个 NVLink 岛里；dispatch 利用跨节点 IB，再在目标节点内通过 NVLink 转发。其报告的带宽比例属于那个硬件配置。DualPipe 协调前后向计算和通信，存在超出普通 1F1B 开关的内存与放置取舍。这些都不能用来推断未披露的 V4.1 生产 PP degree 或路由节点上限。[@deepseek-v3] [@dualpipe-current]

若在 Megatron 栈接入，固定版本的 Bridge 指南确实给出 `overlap_moe_expert_parallel_comm`，但同时要求：PP > 1 时满足 virtual pipeline 前提；DeepEP/HybridEP 使用 `flex` dispatcher；并与 shared-expert overlap、部分 recompute 模式存在互斥。小 EP 可能持平甚至变慢。这个开关是固定软件栈后开始 profile 的入口，不是 overlap 已经生效的证据。[@bridge-ep-overlap]

## 训练 infra 不止 attention 与 A2A {#training}

Attention 和 A2A 只解释了一部分训练成本。报告里还有三组机制会影响训练容量和调度。

**把视觉执行从 LLM pipeline 中拆开。** 报告将 vision encoder 放在 LLM parameter tree 之外，将端到端训练组织成 vision forward、LLM forward/backward、vision backward 三个阶段。在视觉对比预训练中，text/vision all-gather 可以安排在独立的前后向工作下。对于图片密集的长序列，跨 CP rank 均衡分片，避免重复加载图片或让单台 host 的 I/O、CPU、内存过载。

**让 lookup 工作能够提前安排。** Engram 地址只依赖输入 token，可在 stage 开始处理 microbatch 之前预取；这才是一条真正可预计算的依赖，与未来 query-dependent CSA2 score 不同。表按行切分，优化器状态再跨 table partition 的副本切分；embedding gradient 暂存，到 backbone backward 结束后再送回 owner。FP8 数值及 scale 直接传给后续 GEMM。

**按参数家族估计优化器状态。** 报告对合适的矩阵使用 Muon，对 Query/Key 使用 head-wise update，对 Engram、embedding、prediction head 使用 momentum＋Sinkhorn update。后者省去 Adam 的第二矩 buffer，并维护行/列 scaling vector，减少反复写整张表。Norm 等非矩阵参数仍使用 AdamW。一个统一的“每参数多少字节”假设，会漏掉这类异构状态布局。[@deepseek-v41-report]

Engram 放置还随负载变化：部署描述中，通过 RDMA 从 host memory 确定性预取；RL rollout 描述中，则把表放在 GPU memory，以降低 host 内存压力和碎片化。不能因为 lookup 稀疏，就把 196B 表当成没有存储成本，也不能假定所有场景都采用一种放置方案。

## VLM 训练实验：Mixed-grid 合批与 CUDA Graph {#training-experiments}

下面是一组我们自己的 DeepSeek-V4.1-Flash VLM 训练测试记录，不是上文引用的官方性能数据。几项测试的范围不同：16 卡做了缩减 experts 的吞吐测试；mixed-grid eager 路径通过了 64 卡验证；CSA 的 Graph 对照是单卡、MBS1 的单层前后向；DCP 恢复在 64 卡小模型上验证。它们不能拼成一次完整模型的大规模训练结果。

视觉路径先处理不同 grid 的合批。同一 microbatch 的图像 patches 展平后，共用一次 ViT，但仍保留**逐图的 2D RoPE 坐标和 FA4 varlen 序列边界**。ViT 输出再按原 grid 进入 aligner，最后通过预计算索引写回 embedding。合批的是执行，图像之间的 attention 边界不能因此消失，patch 的展平位置也不能替代原来的二维坐标。

Packed SwiGLU 的 patch 行数改成运行时参数，避免 token 数变化反复触发 Triton 编译。这与 CUDA Graph 分桶处理的是两件事：前者减少 kernel specialization，后者固定一次 replay 的容量与缓冲地址。运行时行数并不意味着所有形状、dtype、stride 或 autotune 配置都能共用同一个编译产物；Triton 的 [JIT 接口](https://triton-lang.org/main/python-api/generated/triton.jit.html) 也区分运行时参数、specialization 和显式 constexpr。

ViT Graph 用 `PATCHES:SEQUENCES` 表示桶容量，同时固定总 patch 数和 FA4 序列槽数，选择能容纳当前输入的最小可用桶。尾部 padding 作为独立 dummy 序列，replay 后裁掉；aligner 和 embedding 回填留在图外。只有 patch 数够大还不够，图像多时也可能先用完序列槽。Dummy 的边界、位置和梯度需要与真实图像隔离，不能只在最后裁输出。这里讲的容量分桶，也不保证不同 grid 自动具有完全相同的捕获条件，实际使用的 shape 与 varlen 参数仍要核对。

RoboPoint packed 布局下的视觉记录如下。表中的“优化前/后”先保留原记录口径，尚未拆分 mixed-grid、SwiGLU 改动和 Graph 各自的贡献：

| 布局 | 前向 ms | 反向 ms | 视觉 wall ms | 峰值 allocated GiB |
| --- | --- | --- | --- | --- |
| 8K / GBS256 | 1,136.4 → 504.6 | 2,283.2 → 1,670.7 | **3,377.0 → 2,175.1** | **23.49 → 10.76** |

按视觉 wall time 计算，耗时降低 **35.6%**，对应约 **1.55×** 加速；峰值 allocated 降低约 **54.2%**。这不是整个 training step 快了 35.6%，也不能单凭这张表把全部收益归给 Graph。前向、反向和 wall 的记录不能直接相加：例如优化前 F+B 为 3,419.6 ms，与 3,377.0 ms 的 wall 不同；是否来自统计方式或计时窗口，需要对照原始记录，不能据此反推 overlap。

选桶还要看实际 patch/grid 分布。桶太大，padding 的计算会抵消一部分发射收益；桶太多，捕获次数和常驻 Graph pool 又会上升。完整比较应计入输入 copy、图外 aligner/回填、未命中桶时的处理，以及捕获成本在后续 replay 中的摊销。[PyTorch CUDA Graph 文档](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-graphs) 说明了固定地址、捕获前 warmup 和内存池的要求；这里的桶和图外切分是这组训练实现的选择。

## Packed CSA：文档数量与发射空档 {#packed-csa-training}

CSA 的单层测试固定 packed 文档布局，保持输入和上游梯度缓冲地址不变，每次 replay 前复制新输入。普通 RoPE 和压缩 RoPE 的频率预先按训练使用的 **FP32 口径**放在 GPU，去掉 Full/Reindex 捕获期间的 CPU→GPU 拷贝。固定的是执行布局与地址，每次输入对应的 score 和 Top-K 仍需按模型规则计算；Graph 不意味着提前知道未来 query 的选择结果。

以下为多短文档布局。每个数是 **11 次稳态样本的 F+B CUDA event 中位数**，单位 ms；输入 copy 和捕获都在计时窗口外。

| 层型 | 8K：eager → Graph | 耗时降低 | 16K：eager → Graph | 耗时降低 |
| --- | --- | --- | --- | --- |
| L2 Full：生成 global KV 和索引 | **55.31 → 17.64** | **68.1%** | **97.05 → 37.39** | **61.5%** |
| L24 Reindex：复用 global KV，重算索引 | **46.39 → 16.55** | **64.3%** | **84.18 → 34.55** | **59.0%** |

这四项对应约 **2.44–3.14×** 的单层加速。三文档布局下，各层耗时只降低约 **1%–7%**。这说明仅写“8K”或“16K”不足以描述 Graph 的收益，还需要文档数量和长度分布。多短文档可能产生更多逐文档调度与小 kernel 发射；Graph 可以压缩其中暴露在关键路径上的开销，却不会省掉训练目标仍然要求的 attention、teacher 或 indexer 计算。

整网 trace 提供了另一组证据。在 **PP8、8K、第 16 步**，取 **32 个 `attn_f` 样本**的中位数：

| 层型 | 主 GPU 流包络 ms | 发射前空档 ms |
| --- | --- | --- |
| L0 Nothing | 17.90 | 5.63 |
| L38 Reuse | 19.49 | 5.78 |
| L2 Full | 66.93 | 37.74 |
| L24 Reindex | 56.99 | 31.22 |

Nothing 是 global CSA 分支的层型名称，该层仍有 SWA 等工作。Full/Reindex 在这份 trace 中有明显更大的发射前空档。这里应继续定位逐文档的 Python/C++ 调度、metadata 准备和依赖等待；主流里的空档本身不等于所有 SM 都空闲。上一张表是单层 **F+B**，这里是整网运行中的 **attention forward**，采样也不同，不能把两张表的时间相减来计算 Graph 消除了多少 CPU 开销。

同一 16K microbatch 的 L2/L3 拆解更具体：两层 sparse core 都约 **1.9 ms**，L2 额外的 teacher、indexer score、Top-K/sort 分别为 **8.44、4.93、2.53 ms**。至少在这组配置里，继续优化 sparse core 之前，应该先检查这些训练附加项及其发射方式。是否能复用、融合或降低 teacher 成本，取决于监督目标和实现，不能因为它比 attention 贵就直接跳过。

这也解释了为什么 CUDA Graph 不等同于算子融合。Graph 主要减少重复调度和提交开销；融合还可能减少中间 tensor 的读写与 kernel 数量。两者可以结合，但应分别做 ablation，不能把同一段收益重复计入。

单层 Graph 还增加了约 **0.52–2.45 GiB reserved**。它和视觉表里的 allocated 是不同指标、不同测试范围，不能直接相减。接入整网后，需要测各层、各桶和在途 microbatch 共同存在时的显存峰值；Graph pool 能否共享，还取决于实际 replay 顺序和生命周期。

## 长文档 CP：Halo、压缩池和梯度归属 {#training-cp}

这条路径仍在实现中，目前记录的设计是：主 KV 只交换左邻 halo，压缩池和 indexer K 做 all-gather；反向时，压缩池梯度以 FP32 reduce-scatter 回到 owner。这里还没有可报告的正确性验证或加速结果。

局部窗口和全局压缩状态的通信需求不同。只交换左邻 halo，需要一个相邻分片就能覆盖所需窗口；如果分片更短，或者文档边界恰好切在窗口里，就要重新检查所需邻居、位置和 mask。全局压缩池即使比原始 KV 小，all-gather 后仍有复制与通信成本，不能称作只有局部通信。

Backward 的 owner 关系也要逐项对应：all-gather 的各 rank 梯度贡献需要按正确的归约规则送回 owner，不能额外多除或少除 CP size；halo 输入收到的梯度也要返回来源。Full 层产生的共享 pool 可能被多个 Reindex/Reuse 层消费，要等相关贡献收齐再释放状态，不能只核对单层通信。

FP32 归约可以减小低精度累加误差，但会影响通信量和 buffer 大小，也不保证与单卡采用完全相同的求和顺序。下一步应固定输入和上游梯度，与无 CP 对照比较输出、输入梯度和参数梯度，再扫跨分片的文档边界、局部窗口和压缩分组。性能测试则需要同时记录 all-gather/reduce-scatter 的暴露耗时和峰值显存。

## DCP 恢复：同拓扑下的下一步一致性 {#training-recovery}

DCP 同拓扑恢复已经通过 **64 卡小模型验证**。配置为 **PP8/EP8/ENP8**，覆盖三组优化器路径：

- AdamW；
- hybrid Muon + `column_a2a`；
- hybrid Muon + `peer_read`。

每组都是 64 个 rank 保存，在新进程中加载，再检查下一步更新，记录结果为逐位一致。这里的一致性指每个配置自己的恢复对照，不是说 AdamW 和 Muon、或两种 Muon 通信路径之间数值相同。

这个测试比“checkpoint 能读回来”更有意义，因为状态恢复是否足以支持下一次更新也进入了检查。但结论仍限于这次同拓扑、单步测试。DCP 本身提供分布式 state dict 与 resharding 机制，见 [PyTorch DCP 文档](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)；自定义 Muon 状态、并行组和参数映射在变拓扑时是否正确，仍需另外验证。下一步更新一致，也不能代替连续多步、RNG、数据游标和中断保存的恢复测试。

恢复后 Graph 的输入、输出和梯度缓冲也要重新建立或绑定，不能沿用旧进程的 CUDA 地址。要验证“从 checkpoint 接着完整训练”，还需要把这些运行时状态与下一批真实 packed 数据一起测，而不是只测权重加载。

16 卡缩 experts 的测试另有一条 **406 TFLOP/s** 读数。当前记录没有补齐 GPU 型号、精度，以及单卡还是整组的口径，所以这里暂不换算 MFU。Expert 数变化也会改变路由负载、GEMM 形状和通信占比，不能把这个吞吐直接外推到原规模模型。

单层收益最终还要回到整网关键路径。假设被优化部分原来占 step 的比例为 f、局部加速比为 s，新增暴露开销占原 step 的比例为 δ，且其他工作不变，则一个简化估计是：

$$
S_{\mathrm{step}}\approx\frac{1}{(1-f)+f/s+\delta}.
$$

这里的 δ 应包含未计入单层表的 copy、padding、图外处理和摊销后的捕获成本。PP 下还要检查最慢 stage 是否变了：优化非瓶颈 stage，稳态 step 可能几乎不变。因此，验证顺序应是同一输入下的数值对照、单层分解，再到相同模型配置、batch、packing 和拓扑下的整网 step time 与有效 tokens/s。视觉 wall 的 1.55× 和某个 CSA 层的 3.14× 不能相乘成整网加速。

## Bounded replay 用近似换取持久缓存收益 {#replay}

报告中的两个比例含义不同：

- **Global KV 约为 V4-Flash 的 1/4：**来自跨层存储共享与精度、布局变化。
- **对照工作负载下，持久缓存约为 1/8：**在 global-cache 节省之外，不再长期持久存储 SWA；旧方案中 SWA 约占近一半容量。

V4.1 将长期 global KV 与短期 encoder SWA 分开管理。披露系统从每台 host 的 DRAM 中拿出 10% 组成后者的分布式池，保存分钟级状态；global KV 使用更长的保留策略。Decoder SWA 为 decode 准备，不用于 prefix caching。从持久 SSD cache 移除 SWA，并不代表运行时不需要这部分内存。[@deepseek-v41-report]

Global-prefix 命中、encoder SWA 缺失时，取已缓存 prefix 最后的 W 个 token，与 uncached suffix 一起执行：replay token 只重建局部 SWA，复用缓存 global KV 而不覆盖它；decoder 则只对 prompt 最后的 W 个 token 执行各层。这避免了精确重建局部状态所需的更长感受野 replay。

**Bounded replay 是近似**，误差可能依赖 cache 边界。SWA 的依赖逐层累积，只 replay W = 128 会截掉其中一部分。报告明确写到：重建状态与完整 forward 不数学等价，也可能随 cache-hit 的结束位置变化。作者报告观察到的质量损失可忽略，做了 post-training 适配，同时留下了一些未经测试的边界情况。因此，还需要针对这些边界情况验证所报告的质量与成本取舍。[@deepseek-v41-report]

当前 DeepInfer 示例在 compact decoder 路径保留 **140** 个 token，用于覆盖 SWA window 与 backtracking 余量。它与报告中 128-token 数学窗口的差异是实现约束，不代表模型 SWA window 改了。开源版本也明确将完整 cache service 和分离式 serving 编排留给集成工作。[@deepinfer-runtime]

## EPD 分池部署与 DSpark 投机解码 {#serving}

报告中的 **Encoder–Prefill–Decode disaggregation** 将*视觉编码*、语言模型 prefill、decode 分别部署。这里的 Encoder 指视觉服务，不要与语言 backbone 内 CED 的 20 层 causal encoder 混淆。

独立 pool 允许输入密集与输出密集流量分别扩容；更小的 global cache 减少存储压力和迁移 payload，CED 则减少 uncached prompt 计算。能否提高满足 SLO 的有效吞吐，还取决于 cache miss、网络放置、权重、并发和排队，不能只看 attention FLOPs。

DSpark 针对另一类重复成本：target decode iteration。三层 drafter 每次给五个位置生成草稿，用轻量 Markov head 建模依赖；confidence head 估计接受概率，scheduler 将 prefix-survival 估计与实测 engine throughput 曲线结合，根据当前负载选择验证长度。它在 backbone pre-training 后训练，并在 post-training 中持续对齐。[@deepseek-v41-report]

这与 [DFlash 分析](dflash.zh.html)相连：有用的单位是**每个最终提交 token 的耗时**。更长草稿可能提高每轮接受量，同时损害并发吞吐。对 V4.1 来说，confidence scheduling 需要与 sparse attention、bounded replay、batch shape 变化和 target 的 MoE 流量放在同一个 profile 中看。

## Async RL 提高卡池利用率，也改变一致性问题 {#rl}

V4.1 报告描述的是 **rollout 与 training 同卡、分时执行**。Sample generation 是异步的，不代表有两组独立 GPU 同时执行 rollout 和 learner。系统用 sample-level dispatch 维持在途并发，收集到足够数据后，在 token 边界抢占生成、切入训练。

它还在 checkpoint 切换时保存 token-level rollout state，恢复时复用 KV，训练时拼接各真实 rollout segment 的 routing。Dataset 级并发控制、早返回短样本处理、off-policy 上限和 stale-token loss mask，分别处理相关分布变化。[@deepseek-v41-report]

保留的 KV 需要记录其生成权重版本。新权重重新 forward 时，状态可能不同；routing replay 只处理了这类 mismatch 的一部分。评估这套续跑方案，需要将 behavior probability、状态来源、接受样本统计和学习质量，与 prefill 节省一起测量。

另一篇 vLLM 报告描述了 V4.1 Flash 的 kernel 顺序与精度对齐，包含 sparse attention、SWA 和 cache 行为，并在给定完整栈实验中报告 log-probability 逐 bit 零差异。这是特定条件下的一致性结果，不能证明任意 checkpoint 切换、replay 边界或 async lag 都保留同一策略分布。[@vllm-async-2026]

[slime/verl 对比](slime-verl.zh.html)及 [GPU 卡池规划](gpu-budget.zh.html)讨论了相应的资源分配：评估**固定 GPU-hours 下的模型质量和已持久化的训练进展**时，应计入 rollout、权重发布、状态保留和恢复的成本。

## 测量方案 {#measurement}

复现需要固定 checkpoint/revision、框架与 kernel commit、GPU/driver/compiler 版本、精度格式、缓存布局、CP/TP/EP/PP group、物理拓扑、路由策略、投机解码设置和 replay 模式，再按各项改动对应的资源分别测量：

| 实验 | 固定什么 | 测什么 | 能暴露的问题 |
| --- | --- | --- | --- |
| Training step | 有效 token、packing、质量目标与模型 | 模型算量口径、step time、optimizer/recompute 成本、各 stage idle time | MFU 虚高、stage 放置失衡、共享状态 buffer 保留时间过长 |
| Uncached prefill | Prompt/图片长度及 batch 分布 | TTFT 分布、encoder/decoder 工作、边界 compaction 与 CP 传输 | 理论跳过的工作仍在执行；gather 或 host 成为瓶颈 |
| Sparse path | 有效选中 entry 与量化输入 | Indexer/TopK/gather/dequant/attention 时间、bytes/s、tensor-core issue rate | Attention GEMM 很快，但选择或转换占主导 |
| MoE | Routing trace 与 expert-token 分布 | Dispatch/GEMM/combine 时间线、暴露通信、skew、SM/网络/HBM 竞争 | 新 overlap 抢资源或放大长尾 |
| Decode | SLO、输出分布与并发 | p50/p95/p99 TPOT、提交 tokens/GPU/s、拒绝与验证成本 | 峰值吞吐提高，用户延迟反而变差 |
| Prefix reuse | 同一批任务，改变命中/淘汰边界 | Cache 字节与流量、replay 工作、log-probability 差异与任务质量 | 近似重建导致依赖边界的失败 |
| Async RL | 同卡池及 held-out evaluation | 接受的 group、lag/状态来源、GPU-hours、学习质量及恢复 | 生成更快，得到的有效训练数据却更少 |
| VLM mixed-grid / Graph | 原始 grid、patch/图像数量、batch 和 loss | 数值对照、bucket 命中、图内/图外耗时、allocated/reserved 峰值 | 跨图混算、padding 成本、回填错位、桶数量过多 |
| Packed CSA 训练 | 文档布局、层型、输入与上游梯度 | Eager/Graph F+B、发射空档、teacher/indexer、copy 与捕获摊销 | 文档数量掩盖真实成本；单层加速未缩短整网 step |
| CP / DCP | 并行布局、参数映射、输入及优化器配置 | CP 输出和梯度；恢复后连续更新、数据游标、Graph 重建 | 梯度归约或 owner 错误；恢复只加载了部分训练状态 |

对于同模型优化，逐项启用并测量**暴露在关键路径上的时间**，不能把相互重叠的 trace 耗时直接相加。CED、CSA2 sharing、量化、bounded replay 则还要检查质量：它们改变架构或数值/状态语义，需要相匹配的训练与 checkpoint。

CSA2 共享 store 与选择结果，CED 跳过 decoder 的大部分 prompt 工作，bounded replay 减少保留状态，MegaMoE 将已就绪的专家计算与后续传输重叠。它们分别作用于不同约束，也具有不同的正确性条件。组合后的收益，需要通过固定卡池在目标质量下的服务容量或学习进展衡量。

*来源说明。* 技术报告通过公开 Hugging Face 镜像取得，直连访问失败；分析同时对照了发布配置和选定的官方源码，来源快照核对于 2026 年 12 月 1 日（UTC+8）。公开报告的性能结果归属各自引用的作者。新增训练小节使用团队提供的实验记录与 trace 截图，整理于 2026 年 12 月 4 日；本文核对了算术与实现机制，未重新运行这些 GPU 实验。
