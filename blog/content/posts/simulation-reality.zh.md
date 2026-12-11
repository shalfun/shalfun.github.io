{
  "slug": "simulation-reality",
  "lang": "zh",
  "number": 14,
  "date": "2026-07-05",
  "title": "仿真审计：参数、控制与评分",
  "description": "以 Bo Peng、Wenhao Chai、Zhifei Li 的 RoboDojo 审计为例，分析仿真中的参数送达、控制语义与评分。",
  "category": "机器人",
  "kicker": "仿真与证据",
  "tags": [
    "仿真",
    "Sim-to-real",
    "RoboDojo",
    "Isaac Sim",
    "MuJoCo",
    "Newton",
    "World models",
    "Contact",
    "System identification",
    "Evaluation"
  ],
  "thesis": "评估仿真，需要逐项核对物理假设、配置、执行、观测和评分，确认影响策略决策的差异被正确保留。渲染质量、randomization 范围和 rollout 速度都不能代替这些检查。",
  "visual_alt": "仿真审计沿着物理假设、运行时参数、controller 执行、观测与任务分数逐层追踪。",
  "updated": "2026-12-04",
  "date_event": "RoboDojo Benchmark 论文发布",
  "date_source": "robodojo-benchmark-2026"
}

---

Bo Peng、Wenhao Chai、Zhifei Li 的 *What does RoboDojo really simulate?* 审计了从仿真配置到 runtime 行为的执行路径，指出了一些发生在 sim-to-real 比较之前的错误。下文涉及的实验发现来自这份审计，本文没有独立复现。 [@robodojo-audit-2026]

这些错误包括配置没有送入引擎、controller 改变了 command 的效果，以及 score 接受了另一个任务。它们对应不同的修复方法，统称为 physics gap 会掩盖具体原因。

Domain randomization 的前提是参数确实被引擎使用。字段如果在 runtime 被替换成常数，扩大随机范围也没有效果。评分器如果给错误行为满分，继续优化 policy 也解决不了评分问题。

检查可以沿着**物理假设、配置、执行、观测、评分**逐项进行。刚体引擎、GPU 训练栈和 action-conditioned video model 都可以这样检查，具体测试则取决于各自的用途。

## 从配置到评分，逐项核对 {#chain}

原文分别检查物理参数取值、参数是否传入引擎、数值计算和评分。只看渲染视频，很难发现这些环节里的错误。检查执行过程时，还需要单列 controller 和观测路径。

| 主张 | 对应证据 | 什么还不够 |
| --- | --- | --- |
| 参数描述的是预期物体与机器人 | 测量、规格、单位与合理性检查 | 看起来真实的 mesh |
| Runtime 使用了这些参数 | 初始化与 reset 后的 engine readback | 配置文件里写过 |
| Action 具有预期语义 | 通过部署 controller、限幅与时序的完整 trace | 调试脚本直接施力 |
| Dynamics 与 observation 保留关键行为 | 受控物理探针、数值检查、传感器验证 | 一次成功 rollout |
| Score 衡量任务完成 | 成功案例与接近成功、但未满足任务要求的反例 | 高 leaderboard 分数 |

仿真需要支持的决策，决定了相关的检查项。无碰撞到达和稳定传递摩擦力矩，需要的 fidelity 不同。多复现一项细节，只有在它影响我们要下的结论时才值得。

## 播客里的仿真讨论，其实在回答不同问题 {#perspectives}

这些讨论涉及仿真的不同用途。下表使用 Ming-Yu Liu 的 Practical AI 转录、Demis Hassabis 访谈的相关段落，以及 TWIML 为另外三期写的简介。后三期的归纳限于简介明确支持的主题；最后一列是本文提出的检查，不归为受访者观点。

| 对话 | 重点是什么 | 怎样证明它对控制有用？ |
| --- | --- | --- |
| Demis Hassabis，Lex Fridman #475，2025 年 7 月 | 连贯生成视频反映学到的直觉物理，以及未来可交互世界 | 对受控动作作出正确响应，包括图像相似、物理状态却不同的情形 [@hassabis-worlds-podcast] |
| Ming-Yu Liu，Practical AI，2026 年 10 月 | 用 world simulation 比较 policy checkpoint，缩小需要真机测试的候选集合 | 保住影响决策的策略排序，并在真机测试前发现失败 [@practicalai-physical-2026] |
| Nikita Rudin，TWIML #760，2026 年 1 月 | Real-to-sim 校准、视觉迁移困难和分层控制 | 核实参数送达、感知条件，以及部署控制器的鲁棒性 [@rudin-podcast-2026] |
| Marius Memmel，TWIML #695，2024 年 7 月 | ASID 的主动系统辨识，以及 URDFormer 的可动场景构建 | 用能区分候选动力学的干预采集信息，再做留出的交互测试 [@memmel-podcast-2024] |
| Justin Johnson，TWIML #775，2026 年 9 月 | 显式 3D 与生成式世界表征、导航、规划，以及开放的评测问题 | 几何和视角一致性；如果用途涉及动力学，还要验证动作后果 [@johnson-podcast-2026] |

Hassabis 提到的连贯运动预测，可能包含对控制有用的规律。但对于准备执行的动作，还需要判断相关物理量能否从观测中辨识。静摩擦系数为 0.2 和 0.8 的静止方块，外观可以完全相同；仅凭这些观察，无法决定施加多大水平推力才会滑动。在简化的水平 Coulomb 摩擦模型中，滑动阈值辨识的是乘积 `μₛmg`，要分开摩擦与质量，还需要额外信息。这是一个说明歧义的算例，并不声称被动数据永远不含所需证据。

这几类信息可以配合使用：从观察数据中学习先验，用几何模型和控制器执行动作，再通过交互数据校准接触参数。视觉预测做得好，具体接触任务仍可能需要校准；接触模型足够准确，也不一定需要生成逼真的视频。实验应明确下游任务需要的是哪种能力。

## Domain randomization 可能根本没连到 dynamics {#delivery}

RoboDojo 作者报告，配置中的 object friction 没有进入活动的物理状态：material 在初始化之后附加，引擎继续使用默认的 0.5。某个很显眼的配置值是 10,000，但 runtime 从未用到它。这些数值属于作者所审的实现，本文没有独立测量。[@robodojo-audit-2026]

问题不止一个常数设错了。假设训练采样 `θ_config`，实际 transition 却使用固定的 `θ_used = c`，那么：

$$
\frac{\partial\theta_{\mathrm{used}}}{\partial\theta_{\mathrm{config}}}=0.
$$

YAML 里的 randomization range 再宽，也不会在这部分 dynamics 上产生多样性。训练图可以显示成千上万个“随机化环境”，实际摩擦却完全相同。缺的检查是 readback 和行为干预，不是更大的随机范围。

一个最小 probe 可以是：改一个参数，回读加载值，再通过正常任务路径查一个预期后果。控制好的滑动实验，就足以先问摩擦有没有改变行为。Action、初态、controller 固定，结果才容易归因。

原文还报告 mass / inertia 不一致：初始化后改质量，没有产生预期的转动响应。geometry、mass、center of mass 与 inertia 彼此有物理关系。engine 可以合法地允许独立赋值，但这个组合是否描述了预期物体，仍由场景作者负责。

## Controller 本身就是被仿真对象的一部分 {#controller}

原文的 gripper 例子中，直接施力可以抓稳瓶子，通过 benchmark 正常控制路径却会滑落。作者报告，该路径把 grip 限在约 25 N，且 25 Hz 新 command 会重置力的建立过程；demonstration 记录的也是受限后的行为。只测 direct-force path，就会认证一个 policy 实际用不到的能力。[@robodojo-audit-2026]

这类错配很普遍。position target、incremental target、velocity 与 torque 不是可互换的 action。gain、saturation、filter、action delay、motor inertia 或 command reset，对闭环 dynamics 的影响可能不亚于 contact coefficient。

尤其要小心 reflected motor inertia：它通过 transmission 影响关节等效动力学，不能随口解释成给手指 mesh 增加同样的物理质量。原文“让手指更重”的叙述，真正提示的是 actuator model、effective inertia 与 controller 应一起检查。

observation path 同样重要。仿真可能提供部署时不存在的精确 state、无噪声 contact，或时间对齐不正确的相机帧；反过来，training wrapper 也可能丢掉真机本来有用的 tactile 信息。策略训练面对的是封装后的过程，不是一个抽象的 engine 名字。

诊断这条路径，需要记录 requested / filtered action、实际施力、关节状态、传感器时间戳和终止原因。Demonstration 如果编码了另一条控制路径，policy 可能学得很准，却仍然离预期行为很远。

## 数值检查需要先有物理预期 {#numerics}

审计报告了一些异常：缩小 timestep 后滑动行为反而发生难解释的变化，以及碰撞后瓶子向上离开的速度超过入射运动所能直观解释的范围。解释这些异常，需要检查完整的能量变化和控制过程。电机、约束和运动边界都可能向系统输入能量；被动掉落实验也必须先排查这些来源。

对受控的被动实验，可以追踪近似平衡：

$$
\Delta E=W_{\mathrm{external}}+W_{\mathrm{actuation}}-D+E_{\mathrm{numerical}}.
$$

这个式子用于检查能量残差，并不是每种接触离散化都严格满足的守恒关系。需要判断的是，无法解释的残差是否已经小到不影响目标任务。Penetration correction、stabilization 和 solver tolerance 都可能产生系统性数值误差，仅看渲染未必能发现。

MuJoCo 文档明确说明，自己的 soft-contact formulation 与 hard-contact complementarity model，都是对物理现实的不同近似。Friction cone、regularization 和 compliance 的选择会改变模型假设，不只是影响运行速度。[@mujoco-computation]

因此，timestep refinement 应看 convergence envelope 与任务相关量，而不能要求每次 nonsmooth collision 都逐点单调改善。在支持的范围内改变 timestep、solver setting、precision、batching 与 processor，看结论是否稳定，再调查系统性敏感项。

更准确的仿真，也可能让旧 policy 看起来更差。这可能说明策略依赖 artifact，而非 simulator 修坏了。应保留一个独立规定、物理可行的 reference controller 做 positive control，避免“更难”悄悄变成“根本不可完成”。

## 评分条件与任务要求是否一致 {#scoring}

RoboDojo 审计报告：mallet 从琴键上方经过、没有 contact，也能在 xylophone 任务拿满分；不按要求拿起瓶子，直接推入桶，也能得部分分。这些反例说明，空间位置满足条件，不代表完成了指令要求的敲击或抓取。[@robodojo-audit-2026]

一个 proximity checker 可以实现得完全正确，却测错对象。更强的 evaluator 可能需要 contact event、grasp state、temporal order 或任务后果。但条件更多也不自动更好：过度约束的 checker 会拒绝合法替代解。测试里应同时有真正成功和精心设计的 near miss。

优化会放大这个问题。被动数据里偶然遇到的 bug，一旦被 RL 或 search 奖励，就可能变成主流策略。训练更好，score 与任务本意之间的距离反而更大。[Reward hacking 文章](evaluation-and-reward.zh.html)讨论了 LLM 中相同的机制。

原文范围必须保留：深查三个任务，浅查另外 51 个，修正后的手写 solution 在 20 个 layout 上比较。它没有证明所有 trained policy 的排名都会反转，也没有测量实际机器人全部物理参数。

这里还有版本问题：论文 v1 快照和 [v3 摘要](https://arxiv.org/html/2607.04434v3) 都报告 42 个仿真任务、18 个真机任务；所给审计描述的是 54 个仿真任务。本文尚未通过运行固定 commit 对齐这些版本，不能把这些数字默认当成一个不可变 benchmark。论文里的真机任务也主要是互补设计，并非逐项配对的 sim / real suite。统一接口本身，不建立 sim-real 排名相关性。[@robodojo-benchmark-2026]

## 仿真吞吐与场景覆盖 {#throughput}

GPU simulation 让大规模 policy sweep 和环境多样性变得可行，但 steps/s 如果不附 environment count、physics substep、control rate、sensor、rendering、reset 与 policy inference，就没有完整含义。一次包含四个 physics substep 的 control step，与一个 physics step 不是同一单位。

软件层次也要对齐。Newton 当前 README 描述的是基于 Warp 的 GPU physics framework，并集成 MuJoCo Warp 作为主要 backend。没有说明选用什么 solver，就比较“Newton vs MuJoCo Warp”，可能是在比较框架和它自身的组件。task framework、rendering application 与 contact solver，同样不能当成同一种 benchmark 单位。[@newton-readme]

更有用的吞吐指标是：在需要的 sensing 与 dynamics 下，生成一条有效训练或评测 transition 的成本。如果加速配置删掉了决定任务成败的 contact behavior，那是改变了实验。克隆一千个环境可以改善某条件内的估计，但未必增加对新物体、新机制的覆盖。

额外吞吐可以用于扩展接触转换、接近失败时的恢复、不确定参数、不同初态和 held-out 场景的覆盖。但配置需要先验证，否则更快的训练也可能加速对仿真错误的利用。

## 视觉仿真中的 Action 编码与响应 {#visual}

NVIDIA 当前 Cosmos 工程文把两条路线分开：一种基于外部维护的物理 state 渲染视觉变化，另一种直接根据 scene 与 action 预测 next observation。比如机器人 Sim-Transfer 主要改变 appearance，physics simulator 维护 state；Sim-Bimanual 则从 robot action 预测后续 observation。它们的物理一致性来源不同。[@cosmos-simulation-2026]

renderer 可以改善视觉多样性，而不负责 dynamics；action-conditioned predictor 还必须保住“换一个动作，会导致什么后果”。沿一条录制好的 action sequence 生成可信视频，不能验证 counterfactual control。

测模型之前，还要先验证 action encoding。近期 Navigation World Models 审计发现，training 与 rollout code 在 reference frame、normalization offset、yaw wrapping 上有错配。只修输入、不重训 checkpoint，在 150 个 RECON clip 上报告平均 DreamSim error 降低 42%；只检查一个 chunk 会漏掉问题，而只修一项错配甚至更差。该研究尚未证明下游控制也改善。[@action-interface-2026]

这里与 friction-delivery bug 类似：模型实际收到的输入与预期不同。接口检查可以在修改模型之前，先隔离这项差异。否则换个架构，也许只是在多用容量补偿预处理。

物理外观还会掩盖 hidden variable。*Can Visual World Models See Force?* 在两套同步 video / force 数据上 probe 13 个模型，把 contact detection、力随时间变化、force magnitude 分开。结果中，检测接触比恢复力大小容易得多。有限 probe 解码不出来，并不能证明 representation 完全不含相关信息，但足以质疑“运动看起来可信，就已经掌握可用的力信息”。[@visual-force-2026]

WorldPhy 加入机器人视频的细粒度 physical-plausibility rating，报告 contact causality 和 support dynamics 仍是弱项。这是有用的评估层，但 learned reward model 仍是一个有误差分布的 judge。与人类评价一致的 plausibility score，不能替代实测 force、一致的 action intervention 或下游 policy transfer。[@worldphy-2026]

## 筛选 checkpoint 时，应测量错误排序的代价 {#selection}

Ming-Yu Liu 在 Practical AI 转录约 29:36–31:26 处描述了一条具体流程：先通过仿真交互缩小策略候选，再对有希望的少数候选做真机测试。这样，仿真要支持的决策就明确了：不必对所有像素一视同仁地追求精确，但要避免把值得测试的策略提前丢掉。[@practicalai-physical-2026]

固定候选集合 `P`，记 `Sₖ` 为仿真评分最高的 `k` 个策略，`Qᵣ` 为越高越好的真机任务得分。可以用 selection regret 衡量筛选损失：

$$
\mathcal{R}_k=\max_{\pi\in P}Q_r(\pi)-\max_{\pi\in S_k}Q_r(\pi).
$$

举一个四策略算例：仿真排序为 A、B、C、D，而真实成功概率分别是 0.60、0.55、0.90、0.40。只留下 A 和 B，就错过了最佳策略，regret 为 0.30，即 30 个百分点。更低的平均视觉误差，并不能挽回这个选择。

测量它需要候选名单之外的真机证据，例如对一个留出的候选集合做完整评测，或明确设计审计抽样。只测试入选策略，无法知道错过了什么。有限试验的不确定性也很重要：对带噪成功率取最大值，可能夸大表观 regret。应报告不确定性与任务覆盖，不能把重复运行当成独立的新任务。

这个目标又不同于通过 learned model 的梯度训练策略。评估器可以正确排列固定集合，却在 optimizer 主动搜索后暴露可利用的误差。应留出策略家族，并测试优化程度不断增加的候选。究竟是筛选、基于梯度的改进，还是失败检测，应决定采用哪种 fidelity 标准。

## 按决策需求校准参数 {#calibration}

校准可以按不确定量对决策的影响排序。相比整体 digital-twin fidelity，这为下一次测量提供了更具体的选择标准。

摩擦抓取里，视觉 geometry 可能已经很准，真正主导失败的是指垫摩擦、effort limit 与 latency。一次成功抓取未必能识别它们：多种组合都能解释同一个结果。system identification 需要能区分候选模型的 intervention，再用留出的 interaction 测这些区别是否影响任务。

randomization 应覆盖有依据的不确定性，在必要时保留相关关系，并通过 active engine state 验证。过宽、独立采样的范围可能构造出不合理机器人，或者教策略回避有用行为；过窄又会掩盖脆弱性。目标是合理部署条件下的表现，不是 randomization file 里参数越多越好。

learned dynamics 又增加一层：surrogate 可以不够格做通用 simulator，却足够支持快速 policy improvement，前提是更新最终回到重要的环境验证。[运控分析](whole-body-control.zh.html)解释了为什么 forward prediction error 与 policy-gradient reliability 要分开检查。

## 可复现的 benchmark 发布 {#experiment}

可复现的 benchmark release 应同时提供固定的 asset / config / controller version、reset 后 engine readback、代表性物理 probe、action / observation 时序、success-check 反例，以及已知不支持的工况。改变 dynamics 或评分的修复，应形成新 benchmark version，并重新测可比 baseline。

要检验这些检查是否影响研究结论，可以固定几种 policy，分别比较参数传入、物理参数、controller 和评分修复前后的结果。对照中保留可行的 reference controller，以及专门构造的近似失败案例；有配对真机任务时，再比较实际表现。计算置信区间时，应考虑任务和布局的分组，不能把同一条件下的相关重复当成新增覆盖。

一个待检验的假设是，修复执行和评分之后，部分看似来自算法的差异会缩小。对保留下来的差距，再检验它与缺失物理或感知信息的关系。要让这项比较能够归因，需要完整记录 runtime 参数、command、observation 和成功条件。
