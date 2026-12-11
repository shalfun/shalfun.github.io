{
  "slug": "whole-body-control",
  "lang": "zh",
  "number": 13,
  "date": "2025-11-11",
  "title": "全身控制：Motion Prior 与接触反馈",
  "description": "结合 SONIC、SuperMimic 和接触操作，分析运动覆盖、训练成本、梯度可靠性，以及物体交互所需的观测。",
  "category": "机器人",
  "kicker": "从动作到交互",
  "tags": [
    "Whole-body control",
    "人形机器人",
    "SuperMimic",
    "SONIC",
    "BeyondMimic",
    "Manipulation",
    "World model",
    "触觉",
    "CHAMP",
    "TMA"
  ],
  "thesis": "Motion prior 的覆盖范围、训练成本和物体交互能力需要分别评估。将这些方法组合时，要检查轨迹跟踪、梯度可靠性与实际任务成功率之间的关系。",
  "visual_alt": "Motion data 与共享动力学支撑底层 controller，任务目标与接触反馈共同闭合物体交互回路。",
  "updated": "2026-12-04",
  "date_event": "SONIC 论文发布",
  "date_source": "sonic-control"
}

---

运动跟踪与物体操作，对人形 controller 的信息要求不同。例如转动圆门把手，需要估计接触条件、调节力，同时保持平衡。运动学上准确的 motion prior，本身并不能解决这些要求。

SONIC、SuperMimic 和近期 manipulation 工作涉及三个相连的问题：学习可复用行为、降低训练成本，以及提供任务策略可以调用的接口。一项改进，也会改变另外两项所面对的要求。

下面先看 motion tracking 的训练与复用成本，再分析物体操作还需要哪些接触信息、状态估计和任务条件。

## Motion tracking 是可扩展目标，但不是最终任务 {#tracking}

动捕每帧都提供目标。机器人动作稍有偏差，就能在摔倒或长任务结束之前得到信号。这种监督比“把房间收拾好”之类 sparse reward 更容易规模化。但人类动作还要经过 retargeting、物理执行，以及可供外部调用的 command interface。

SONIC 把模型从 1.2M 扩到 42M 参数，从约 700 小时动捕开始，在 retargeting 与过滤后保留 611 小时，报告约 21K GPU-hours 训练。它的另一项贡献是表示：robot、human 与 hybrid command encoder 映射到共享的 Finite Scalar Quantization token space，再由同一个 control decoder 执行。高层 planner、teleoperator 或 VLA 可以通过这个接口发出控制意图。[@sonic-control]

这个接口很重要。高层模型选择一个紧凑、经过 controller 训练的 command，就不必每次独立发现几十个 joint target 应如何共同维持平衡。token 对应底层能执行的一组受约束行为，让 action space 更容易学，但也限制了哪些动作更容易表达。

BeyondMimic 展示另一种路线：先训练稳健的 motion tracker，再 distill 到 diffusion policy，用 test-time cost guidance 引导 waypoint 等任务。项目页也说明了什么时候用动捕辅助定位与状态估计。目标条件化的演示，应保留这些 sensing 假设。[@beyondmimic-control]

训练设定仍需要明确 reference alignment、reward、reset、可执行动作过滤，以及部署 controller。动捕提供了密集目标，但“跟对目标”是什么意思，还是由这些选择决定。少做逐任务 reward，可能意味着把工程投入搬到了数据和环境里。

## SuperMimic 让不同目标共享动力学学习 {#supermimic}

走路、跳舞和失衡恢复的 reference 不同，用的却是同一台机器人的动力学。SuperMimic 用一个可微的 learned world model 复用这部分结构；它**没有对刚体 simulator 求导**。[@supermimic-2026]

训练循环交替完成三步：在 MuJoCo Warp 中收集 transition，从 replay 拟合 world model，再通过 imagined rollout 改善策略。world model 会条件化摩擦、标定偏差等仿真 context；部署 actor 则只接收允许的 observation 和 goal。每次 policy update 内冻结 world model，下轮训练再继续更新。

默认 dynamics fit 使用八步 autoregressive window；policy optimization 对 32 个 imagined control step 反传，并用 critic bootstrap 更远的回报。策略更新通过 surrogate dynamics 的导数获得动作方向，不再完全依靠 PPO 那样的 likelihood-ratio 梯度估计。

这里改变了几项不同的成本：

| 机制 | 可能节省什么 | 不能直接证明什么 |
| --- | --- | --- |
| 更快的 learned rollout | 生成 imagined transition 的时间 | transition 及其导数是否足够准 |
| 解析策略梯度 | 得到有效更新需要的样本 | surrogate 收益是否能在 simulator 兑现 |
| 跨 motion 共享 dynamics | 反复学习相似动作后果的工作 | 对未知地形、物体或执行器的泛化 |
| Critic bootstrap | 很长的可微 rollout | 覆盖分布外的 value estimate 是否无偏 |

可以先看控制变量的 ablation。论文的 walk / run / sprint 实验中，解析更新用约少 64 倍的 imagined step，达到 PPO-on-world-model 的最佳训练 return。另一个吞吐实验，在实际采用的 batch 区间测到 world model 比 MuJoCo Warp 快十倍以上。两者实验协议不同，乘积不是端到端实测加速。

Horizon ablation 提供了一个调参参照：有 critic 的 16 步可以匹配无 critic 的 32 步，128 步却更慢、效果更差。延长 imagination 改变了 credit assignment，也让更新多承受了 model error 和反传成本。

## SuperMimic 的训练成本与对照条件 {#compute}

SuperMimic 报告：单张 H100 三小时后，normalized return 超过已发布的 SONIC checkpoint；SONIC 的公开训练量是 128 张 L40 跑七天。这三小时包含仿真采集、world-model fit 和 policy update，之后的 checkpoint evaluation 不计入。原始比值约为 56× wall time、7,200× GPU-hours，作者保守写成超过 50× 与 1,000×。[@supermimic-project-2026]

这一训练成本降幅并非硬件归一化的 FLOPs 比较，改变的也不止梯度估计器：GPU、数据子集、simulator / training recipe 与停止标准都有差异。SuperMimic 用公开 BONES-SEED 的 264.56 小时，而不是 SONIC 的 611 小时。硬件峰值吞吐之比，不能告诉我们实际 utilization。

论文还提供了更受控的 LAFAN1 对照，保持 motion、observation、reward、termination、randomization 与 actor / critic 大小相同。SuperMimic 单卡 1.2 小时达到指定 evaluation-return 目标，测试的 PPO 配置在 18 小时内没有达到。这更直接支持特定设置下的效率优势，但仍然相对于所选 PPO 超参数与实现。[@supermimic-2026]

论文报告的失败次数也有特定评测范围：129,514 条 benchmark motion 同时属于两种方法的训练数据，从第一帧开始，在固定 physics、无 domain randomization 和 observation noise 下评测。179、25、最终零失败，测的是**这个协议下的覆盖率**，并非任意 unseen motion 或家庭交互的失败概率。

这项 coverage 测试的零失败，说明同一个策略在指定终止规则下保住了这些 clip。Unseen terrain 和 object interaction 需要单独评估；论文也明确将它们放在当前平地训练范围之外。

上述加速比只涉及训练成本。部署 controller 的在线延迟需要另外测量，这和 LLM 要分别测训练 FLOPs 与 decode latency 是同样的道理。

## 状态预测误差与梯度误差 {#gradients}

policy optimization 使用的是 world model 的 Jacobian，不只是 next-state prediction。这是两种不同的准确性要求。

设一个标量 surrogate 的预测误差为 `ε sin(kx)`。它的数值误差最多 `ε`，导数误差幅度却是 `εk`。如果误差变化足够快，forward error 小并不能限制 derivative error。这是一个示意反例，不是说神经机器人模型一定长成这种误差形状。

近期预印本 *Trust What Repeats* 在 G1 tracker 上检查了这一问题：最大梯度的 0.5% imagined rollout，占到梯度 norm 总和的 22%，但重复 rollout 和 simulator 方向检查无法支持那些很大的预测收益。作者按 batch median 限制每条 rollout 的 action gradient，并在 actor 训练未见过的 353 条 motion 上评测。[@trust-gradient-2026]

一个直接的诊断方法是沿预测梯度扰动 action，再用原始 simulator 检查收益方向和幅度。高梯度尾部需要单独检查，因为平均 prediction loss 很低，也可能恰好掩盖了主导 policy update 的那些 rollout。

这里需要分别测试三种迁移：learned model 到训练 simulator、simulator 到真机，以及 motion tracking 到 manipulation。某一种迁移成功，不能代替另外两项测试。Surrogate 也可能学到 simulator 的 bug，使策略更容易利用这些错误。

## Manipulation 需要物体状态与接触信息 {#manipulation}

固定地面的 locomotion，在不同 clip 之间共享了很多结构。manipulation 又加入变化的物体、接触几何、摩擦、机械结构、载荷转移，以及经常出现的 partial observability。同一条手部轨迹，可能在一扇门上成功，在另一扇门上打滑。

一个有用分解是：

$$
z_t=\pi_{\mathrm{task}}(o_{\leq t},g),\qquad a_t=\pi_{\mathrm{body}}(o_t,z_t).
$$

高层选择 command 或 latent `z`，底层把它变成 action。它有效的前提是：`z` 能表达任务需要的行为，observation 也足以选对 `z`。底层 body tracking 再好，也无法替一个完全看不到 slip、或者要求不可实现 grasp 的任务策略补救。

CHAMP 给出了一套将 motion prior 接入机器人控制的流程：先在约 2,298 小时异构数据上预训练 body / hand motion prediction，再把机器人 body trajectory 编成 SONIC latent，通过目标 controller replay，过滤不稳或漂移过大的片段。coordination-oriented action expert 学习 body latent 与 hand command，随后逐任务微调。motion prior 之所以有用，是因为它被接到了具体可执行的接口上。[@champ-2026]

作者也给出边界：motion pretraining 没有显式监督 object dynamics 或 contact force，控制评测限于一个人形平台。更多 kinematic data 可以改善接近与协调，却不必然消除隐藏摩擦或 latch state 的歧义。

继续收集数据之前，需要先判断缺少的是哪个变量。如果歧义来自摩擦或 latch state，运动数据里可能根本没有这项标签。这时可以考虑补充传感器或交互数据。

## 用触觉历史估计接触状态 {#tactile}

Tactile-Driven Motor Adaptation 研究一个具体难例：人形机器人保持平衡，同时拧动圆门把手。预训练 locomotion controller 管腿和腰，upper-body policy 管工作侧手臂与手。该平台的手无法被外力轻易反驱，使 proprioception 尤其难充当 contact force 的可靠代理。[@tma-2026]

方法先用仿真 privileged information 学任务相关 latent，再训练 adaptation encoder，从约两秒的可观测历史估计它。触觉表示拆开 normal load、relative shear 和 shear direction；reward 鼓励在传感区域内形成接触，让有效施力也产生有助于 adaptation 的观测。

关键区别是：**有接触，不代表接触足以完成力学任务。** 指尖碰到门把手，不能说明 normal force 与 friction 足够传递所需 torque。在简单摩擦模型下：

$$
\tau_{\max}\lesssim\sum_i \mu_i n_i r_i.
$$

这个示意上界假设切向施力方向有利、`r_i` 是有效力臂，真实 grasp geometry 和力平衡还会增加约束。可用的 frictional wrench 限制了能施加的扭矩，policy prior 无法消除这个物理约束。论文报告指尖垫损坏后效果下降，与这个物理限制一致。

真机实验的设置是：四种商业门把手，每方法每把手十次试验，单一机器人与手，使用 AprilTag 做 pose estimation，并给接触面加增摩胶带。baseline 同时改变触觉内容与 adaptation，因此完整系统对比没有分别识别每个模块的贡献。结果支持 interaction history 在这组设置下的作用，对其他门把手和机器人还需要另行验证。

## 状态动力学模型与视频 World Model {#world-models}

SuperMimic 的 learned model 给低层控制提供 state transition 和导数；video world model 给视觉策略提供预测 observation。名称相同，解决的计算问题可能相差很远。

WEVO 在 action-conditioned video world model 中优化 whole-body VLA。公开设置用 simulated play data，加每任务 20 次自主真机 rollout，把模型对齐到部署观测，然后评测三个真机任务。这是物理仿真与 learned visual dynamics 互补的例子，不是“不需要真实数据也能出现准确交互”的证明。[@wevo-2026]

World model 的评测应围绕下游用途选择：例如视觉策略的视角和物体身份，或接触 controller 的力方向与执行器延迟。视频可信、下一状态准确、梯度有用，分别回答了不同的下游问题。

## 把协调与接触的贡献拆开 {#experiment}

可以通过控制实验交叉比较三项干预：更强的 motion prior、更高效的 dynamics-based optimizer、以及 contact-aware observation / adaptation。明确 task interface 与训练预算，单列真机数据成本，同时包含 geometry 主导和 friction、load、mechanism state 主导的任务。

评测可以分为未见过的动作、物体及接触属性、变化的执行器响应、未见过的场景几类，训练集覆盖率单独报告。除了平均 pose error，还应记录任务完成、摔倒、打滑、超出力限、恢复时间与尾部表现。

对 learned dynamics，真机之前先做 simulator directional-improvement check；对 latent interface，测试接近 controller 可执行边界的 command；对 tactile adaptation，分别 ablate force information 与 history。world-model fit、replay、retargeting、失败实验和 reset 的成本，也计入。

可观测性假设可以这样检验：固定 motion prior，改变隐藏摩擦和机械状态，再改变策略能获得的反馈。如果纯 kinematic prior 在缺少相关反馈时仍然稳健，增加感知的必要性就会减弱。这项比较有助于区分，接触失败有多少来自 motion prior，又有多少来自缺失信息。
