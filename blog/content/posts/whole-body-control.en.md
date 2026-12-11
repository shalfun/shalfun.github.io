{
  "slug": "whole-body-control",
  "lang": "en",
  "number": 13,
  "date": "2025-11-11",
  "title": "Whole-Body Control: Motion Priors and Contact Feedback",
  "description": "SONIC, SuperMimic, and contact-aware manipulation: motion coverage, training cost, gradient reliability, and the observations needed for object interaction.",
  "category": "Robotics",
  "kicker": "From motion to interaction",
  "tags": [
    "Whole-body control",
    "Humanoid",
    "SuperMimic",
    "SONIC",
    "BeyondMimic",
    "Manipulation",
    "World model",
    "Tactile",
    "CHAMP",
    "TMA"
  ],
  "thesis": "Motion-prior coverage, training cost, and object-interaction performance need separate evaluation. Combining these methods requires checking how trajectory tracking and gradient reliability affect actual task success.",
  "visual_alt": "Motion data and shared dynamics support a controller, while task goals and contact feedback close the loop with an object.",
  "updated": "2026-12-04",
  "date_event": "SONIC paper",
  "date_source": "sonic-control"
}

---

Motion tracking and object manipulation impose different information requirements on a humanoid controller. Turning a round doorknob, for example, requires estimating contact conditions and regulating force while maintaining balance. A kinematically accurate motion prior does not by itself resolve those requirements.

SONIC, SuperMimic, and recent manipulation work address three connected problems: learning reusable behavior, reducing its training cost, and exposing it through an interface a task policy can use. Improvements in one component change the demands on the others.

The sections below first examine the cost of training and reusing motion tracking, then the contact information, state estimation, and task conditioning still needed for object manipulation.

## Motion tracking is a scalable objective, not the final task {#tracking}

Motion capture provides dense targets at every frame. A robot that is slightly wrong receives a useful signal before it falls or finishes a long task. This is a much easier source of learning feedback to scale than a sparse reward for “prepare the room.” But a human motion still needs retargeting, physical execution and a command interface.

SONIC scales model capacity from 1.2M to 42M parameters, starts from roughly 700 hours of motion capture, and reports 611 hours after retargeting and filtering, with about 21K GPU-hours of training. Its contribution is also representational: robot, human and hybrid command encoders map into a shared Finite Scalar Quantization token space, followed by a common control decoder. A higher-level planner, teleoperator or VLA can communicate through that interface. [@sonic-control]

That interface is consequential. A high-level model choosing a compact, controller-trained command need not independently rediscover how dozens of joint targets maintain balance. The token represents a constrained set of behaviors the low-level controller can execute. It can make the action space easier to learn, at the cost of restricting which behaviors are readily expressible.

BeyondMimic illustrates another path: robust motion trackers are distilled into a diffusion policy, then test-time cost guidance steers the learned behavior toward goals such as waypoint following. Its project also states when motion capture supports localization and state estimation. A demonstration of goal-conditioned behavior should retain those sensing assumptions. [@beyondmimic-control]

The training setup still needs to specify reference alignment, rewards, resets, feasible-motion filtering, and the deployed controller. Motion capture supplies dense targets, but these choices determine what matching a target means. Removing per-task reward work can move engineering effort into the data and environment.

## SuperMimic amortizes dynamics across goals {#supermimic}

Walking, dancing and recovering from a stumble use different reference trajectories but the same robot's dynamics. SuperMimic exploits that shared structure with a learned differentiable world model. It does **not** differentiate the rigid-body simulator. [@supermimic-2026]

Its loop alternates among collecting transitions in MuJoCo Warp, fitting the world model from replay, and improving the policy through imagined rollouts. The world model conditions on simulation context such as friction and calibration offsets; the deployed actor receives its allowed observations and goal. The model is frozen within a policy update, then updated again in the next training iteration.

The default dynamics fit uses eight-step autoregressive windows. Policy optimization differentiates through 32 imagined control steps, with a critic bootstrapping beyond that horizon. The policy update obtains derivatives through the surrogate dynamics instead of estimating the whole effect through a likelihood-ratio gradient such as PPO's.

This changes two costs separately:

| Mechanism | What it can save | What it does not establish |
| --- | --- | --- |
| Fast learned rollouts | Time to produce imagined transitions | That the transitions or their derivatives are sufficiently accurate |
| Analytic policy gradients | Samples needed for a useful update | That the surrogate improvement transfers to the simulator |
| Shared dynamics across motions | Repeated learning of similar action consequences | Generalization to unmodeled terrain, objects or actuators |
| Critic bootstrap | A very long differentiable rollout | An unbiased value estimate outside the covered state distribution |

The controlled ablations help separate the sources of improvement. On the paper's walk/run/sprint study, the analytic update reaches PPO-on-world-model's best training return with about 64× fewer imagined steps. The separate throughput study reports over 10× faster rollout than MuJoCo Warp at its practical batch sizes. Those gains use different protocols; their product is not a measured end-to-end speedup.

The horizon ablation gives a useful tuning reference. A critic lets 16 steps match a critic-free 32-step setup; 128 steps take longer and perform worse than shorter choices. Extending imagination changes credit assignment, but also exposes the update to more model error and more backpropagation cost.

## SuperMimic training cost and comparison conditions {#compute}

SuperMimic reports exceeding the released SONIC checkpoint's normalized return after three hours on one H100, compared with SONIC's reported seven days on 128 L40s. Its training loop includes simulation collection, world-model fitting and policy updates; later checkpoint evaluation is excluded. The raw ratios are roughly 56× wall-clock time and 7,200× GPU-hours, conservatively presented as over 50× and over 1,000×. [@supermimic-project-2026]

The reported training-cost reduction is not a hardware-normalized FLOP comparison. The comparison changes more than the gradient estimator: GPU type, data subset, simulator/training recipe and the stopping criterion differ. SuperMimic uses 264.56 hours of the public BONES-SEED subset, rather than SONIC's 611 hours. Peak hardware throughput ratios do not tell us achieved utilization.

The paper does include a tighter LAFAN1 comparison with shared motions, observations, reward, termination, randomization and actor/critic sizes. SuperMimic reaches the specified evaluation-return target in 1.2 hours on one GPU; the tested PPO configurations do not reach it within 18 hours. This supports an efficiency advantage under a more controlled setup, while remaining a comparison to the chosen PPO hyperparameters and implementation. [@supermimic-2026]

The reported failure counts also have a specific evaluation scope. The 129,514-motion benchmark consists of training motions for both methods, evaluated from their first frames under fixed physics without domain randomization or observation noise. Counts of 179, 25 and eventually zero failures measure **coverage under that protocol**. They do not estimate the probability of failure on arbitrary unseen motions or household interactions.

Zero failures on the coverage test means that one policy retains all those clips under the stated termination rule. Unseen terrain and object interaction require separate evaluation; the paper explicitly leaves them outside its flat-ground training scope.

These speedups concern training cost. The deployed controller’s online latency needs a separate measurement, just as training FLOPs and decode latency do for an LLM.

## State prediction error and gradient error {#gradients}

Policy optimization uses the world model's Jacobian, not just its predicted next state. These are different accuracy requirements.

Consider a scalar toy surrogate with prediction error `ε sin(kx)`. Its value error is bounded by `ε`; its derivative error has amplitude `εk`. Making the forward error small does not bound the derivative if the error oscillates rapidly. This is an illustrative counterexample, not a claim that neural robot models have exactly this error shape.

The recent preprint *Trust What Repeats* examines this issue on a G1 tracker. The largest-gradient 0.5% of imagined rollouts carry 22% of the summed gradient norm, but repeated rollouts and simulator directional checks fail to confirm the large predicted gains. The study caps rollout action gradients relative to the batch median and evaluates on 353 motions held out from actor training. [@trust-gradient-2026]

A direct diagnostic would perturb actions along the predicted gradient, then check the sign and scale of improvement in the original simulator. The high-gradient tail merits separate inspection. A low average prediction loss can hide precisely the rollouts that dominate the policy update.

Three transfers need separate tests: learned model to training simulator, simulator to hardware, and motion tracking to manipulation. Success in one does not establish success in the others. A surrogate may also learn simulator bugs and make them easier for the policy to exploit.

## Manipulation needs object state and contact information {#manipulation}

For locomotion on a fixed surface, much of the relevant structure is shared across clips. Manipulation adds changing objects, contact geometry, friction, mechanisms, load transfer and often partial observability. The same hand trajectory can succeed on one door and slip on another.

A useful decomposition is:

$$
z_t=\pi_{\mathrm{task}}(o_{\leq t},g),\qquad a_t=\pi_{\mathrm{body}}(o_t,z_t).
$$

The high-level policy chooses a command or latent `z`; the low-level policy turns it into action. This helps only if `z` can express what the task needs and the observations contain enough information to choose it. A perfect body tracker cannot compensate for a task policy that never observes slip or commands an infeasible grasp.

CHAMP provides a procedure for connecting a motion prior to robot control. It pretrains body-and-hand motion prediction on roughly 2,298 hours of heterogeneous data, then converts robot body trajectories into SONIC latents, replays them through the target controller and filters unstable or drifting sequences. A coordination-oriented action expert learns body latents and hand commands, with task-specific fine-tuning. Its motion prior is useful because it is connected to a particular executable interface. [@champ-2026]

The authors also state the boundary: their motion pretraining lacks explicit object-dynamics and contact-force supervision, and evaluation uses one humanoid platform. More kinematic data may improve approach and coordination without resolving a hidden friction or latch-state ambiguity.

Further data collection depends on identifying the missing variable. If the ambiguity is friction or latch state, motion data alone may never label it. Additional sensing or interaction data may help in this case.

## Estimating contact state from tactile history {#tactile}

Tactile-Driven Motor Adaptation studies a concrete difficult case: turning round doorknobs while maintaining humanoid balance. A pretrained locomotion controller handles legs and waist; an upper-body policy controls the working arm and hand. The hand's non-backdrivable mechanics make proprioception an especially weak proxy for contact force in this setup. [@tma-2026]

The method first learns a task-relevant latent with privileged simulation information, then trains an adaptation encoder to infer that latent from approximately two seconds of observed history. Its tactile representation separates normal load, relative shear and shear direction. The task reward encourages contacts inside the sensing regions, linking successful actuation to observations that can support adaptation.

The important distinction is between **contact present** and **contact mechanically useful**. A fingertip touching a knob says little about whether its normal force and friction can transmit the required torque. In a simple friction model:

$$
\tau_{\max}\lesssim\sum_i \mu_i n_i r_i.
$$

This is an illustrative bound for favorable tangential force directions and effective lever arms; real grasp geometry and force balance add constraints. The available frictional wrench limits the torque that can be applied; a policy prior cannot remove that physical constraint. The paper reports degradation after fingertip-pad damage, consistent with this physical constraint.

The hardware experiment uses four commercial knobs, ten trials per method per knob, one robot/hand configuration, AprilTag pose estimation, and friction-enhancing tape. The compared systems change tactile content and adaptation together, so the complete-system comparison does not independently identify every contribution. The result supports the role of interaction history in this setup; other knobs and robots require further evaluation.

## State dynamics models and video world models {#world-models}

SuperMimic's learned model supplies state transitions and derivatives for low-level control. A video world model instead supplies predicted observations to a visual policy. They may share a label while solving different computational problems.

WEVO explores whole-body VLA optimization in an action-conditioned video world model. Its reported setup uses simulated play data plus 20 autonomous real-robot rollouts per task to align the model with deployment observations, then evaluates three real tasks. That is a useful example of combining physical simulation and learned visual dynamics; it is not a claim that accurate interaction emerges without real data. [@wevo-2026]

World-model evaluation should follow the downstream use: viewpoint and object identity for a visual policy, for example, or force direction and actuator delay for a contact controller. A convincing video, an accurate next state, and a useful gradient each answer a different downstream question.

## Separating coordination from contact {#experiment}

A controlled experiment could cross three interventions: a stronger motion prior, a more efficient dynamics-based optimizer, and contact-aware observations/adaptation. Keep the task interface and training budget visible, and report any real-data collection separately. Include tasks where geometry dominates and tasks where friction, load or mechanism state determines success.

Split evaluation along independent axes: unseen motion, unseen object/contact properties, changed actuator behavior, and unseen scene. Training-set coverage remains useful, but occupies its own column. Report task completion, falls, slip, force-limit violations, recovery time and tail outcomes, not just average pose error.

For learned dynamics, add directional-improvement tests against the simulator before hardware trials. For latent interfaces, test commands that lie near the boundary of what the controller can execute. For tactile adaptation, ablate force information and history separately. Include the cost of world-model fitting, replay, retargeting, failed runs and resets.

The observability hypothesis can be tested by holding the motion prior fixed, varying hidden friction and mechanism state, and then changing the feedback available to the policy. If a purely kinematic prior remains robust without relevant interaction feedback, the case for additional sensing weakens. This comparison would help determine how much contact failure comes from the motion prior and how much from missing information.
