{
  "slug": "simulation-reality",
  "lang": "en",
  "number": 14,
  "date": "2026-07-05",
  "title": "Simulation Audits: Parameters, Control, and Scoring",
  "description": "Parameter delivery, controller semantics, and scoring in simulation, using the RoboDojo audit by Bo Peng, Wenhao Chai, and Zhifei Li as a case study.",
  "category": "Robotics",
  "kicker": "Simulation and its evidence",
  "tags": [
    "Simulation",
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
  "thesis": "Evaluating a simulator requires checking its physical assumptions, configuration, execution, observations, and scoring to confirm that it preserves the differences relevant to policy decisions. Rendering quality, randomization range, and rollout speed do not replace these checks.",
  "visual_alt": "A simulation audit follows physical assumptions through runtime parameters, controller execution, observations and the task score.",
  "updated": "2026-12-04",
  "date_event": "RoboDojo benchmark paper",
  "date_source": "robodojo-benchmark-2026"
}

---

Bo Peng, Wenhao Chai, and Zhifei Li’s *What does RoboDojo really simulate?* audits the path from simulation configuration to runtime behavior. It identifies failures that precede any sim-to-real comparison. The experimental findings discussed here come from their audit and have not been independently reproduced for this article. [@robodojo-audit-2026]

The cases include a configured parameter that never reaches the engine, a controller that changes a command’s effect, and a score that accepts a different task. Each calls for a different repair; grouping them under a physics gap obscures the cause.

Domain randomization requires the engine to use the parameter. If the runtime replaces it with a constant, widening the randomization range has no effect. If the evaluator gives full credit for the wrong behavior, further policy optimization does not fix the scoring error.

The checks can follow **physical assumptions, configuration, execution, observation, and scoring**. This applies to rigid-body engines, GPU training stacks, and action-conditioned video models, with specific tests chosen for each system’s intended use.

## Checking each stage from configuration to scoring {#chain}

The audit separately checks physical parameter values, their delivery into the engine, numerical computation, and scoring. Rendered video alone can miss errors in any of these stages. Execution checks also need to cover the controller and observation path.

| Claim | Evidence that addresses it | What is insufficient |
| --- | --- | --- |
| The parameters describe the intended object/robot | Measurements, specifications, units and plausibility checks | A realistic mesh |
| The runtime uses those parameters | Engine readback after initialization and reset | A configuration file |
| Actions have the intended semantics | Traces through the deployed controller, limits and timing | Applying forces directly in a debugging script |
| Dynamics and observations preserve relevant behavior | Controlled physical probes, numerical checks and sensor validation | One successful rollout |
| The score measures task completion | Valid solutions plus deliberate near-miss counterexamples | A high leaderboard score |

The decision a simulator needs to support determines the relevant checks. Collision-free reaching and transmitting a stable frictional torque need different fidelity. Reproducing more detail is useful only when it changes the conclusion we plan to draw.

## The podcast debate contains several different simulation problems {#perspectives}

These discussions concern different uses of simulation. The table draws on Ming-Yu Liu’s Practical AI transcript, relevant passages of the Demis Hassabis interview, and TWIML’s publisher summaries for the other three episodes. The latter three rows are limited to topics supported by those summaries. Checks in the final column are proposed here, rather than attributed to the speakers.

| Conversation | What it emphasizes | What would establish usefulness for control? |
| --- | --- | --- |
| Demis Hassabis, Lex Fridman #475, July 2025 | Coherent generated video as evidence of learned intuitive physics; future interactive worlds | Correct responses to controlled actions, including cases where similar images conceal different physical states [@hassabis-worlds-podcast] |
| Ming-Yu Liu, Practical AI, October 2026 | World simulation as a way to compare policy checkpoints and narrow the set requiring physical tests | Preserving consequential policy rankings and detecting failures before the physical test [@practicalai-physical-2026] |
| Nikita Rudin, TWIML #760, January 2026 | Real-to-sim refinement, visual transfer difficulties, and hierarchical control | Measured parameter delivery, sensing conditions, and robustness of the deployed controller [@rudin-podcast-2026] |
| Marius Memmel, TWIML #695, July 2024 | Active system identification through ASID and articulated scene construction through URDFormer | Interventions that distinguish plausible dynamics, followed by held-out interaction tests [@memmel-podcast-2024] |
| Justin Johnson, TWIML #775, September 2026 | Explicit 3D and generative world representations, navigation, planning, and open evaluation questions | Geometry and view consistency, plus action consequences when the intended use requires dynamics [@johnson-podcast-2026] |

The coherent motion prediction Hassabis describes may encode useful regularities for control. For a particular action, the remaining question is whether the relevant physical quantities can be identified from the observations. A stationary block can look identical with static-friction coefficients 0.2 and 0.8. Those observations alone do not determine when a calibrated push will make it slip. Under a simple horizontal Coulomb-friction model, the threshold identifies the product `μₛmg`; separating friction from mass requires additional information. This is an illustrative ambiguity, not a claim that passive data can never contain the needed evidence.

These sources of information can be combined: learn priors from observational data, execute actions through geometry models and controllers, and calibrate contact parameters through interaction. Accurate visual prediction may still require calibration for a specific contact task; a useful contact model need not generate photorealistic video. The experiment should identify which capability the downstream task requires.

## Domain randomization can be disconnected from dynamics {#delivery}

The RoboDojo authors report that configured object friction did not reach the active physics state: materials were attached after initialization, while the engine continued using a default coefficient of 0.5. One conspicuous configured value was 10,000, but the runtime never used it. These values describe the authors’ audited implementation and have not been independently measured for this article. [@robodojo-audit-2026]

The consequence goes beyond one wrong constant. Suppose training samples a configured parameter `θ_config`, but the actual transition function uses `θ_used = c`. Then:

$$
\frac{\partial\theta_{\mathrm{used}}}{\partial\theta_{\mathrm{config}}}=0.
$$

A broad randomization range in the YAML creates no corresponding diversity in that part of the dynamics. A training plot can show thousands of randomized environments while all experience the same friction. The missing test is a readback and a behavioral intervention, not a larger randomization range.

A minimal probe would change one parameter, read it back, and check one expected physical consequence through the normal task path. A controlled slide is enough to ask whether friction changes behavior at all. Keeping the action, initial state, and controller fixed makes this a small, attributable experiment.

The audit also reports a mass/inertia inconsistency: changing mass after initialization did not produce the intended rotational response. Geometry, mass, center of mass and inertia are related physical quantities. An engine may legitimately permit independent values; the scene author still owns whether that combination describes the intended object.

## The controller is part of the simulated plant {#controller}

In the audit's gripper example, direct force actuation could hold a bottle, while the benchmark's ordinary control path could not. The reported path capped the grip around 25 N and reset its buildup with new commands at 25 Hz. Demonstrations recorded that capped behavior. Testing only the direct-force path would have certified a capability unavailable to the policy. [@robodojo-audit-2026]

This is a general source of mismatch. Position targets, incremental targets, velocities and torques are not interchangeable actions. A gain, saturation, filter, action delay, motor inertia or command reset can change the closed-loop dynamics as much as a contact coefficient.

Reflected motor inertia deserves particular care. It contributes to apparent joint dynamics through the transmission; it should not be casually interpreted as adding the same physical mass to a finger's mesh. The audit's “heavier fingers” narrative motivates checking the actuator model and its effective inertia together with the controller.

The observation path matters equally. A simulator may expose exact state, noiseless contact or a future-aligned camera frame that a deployed policy will not receive. Conversely, a training wrapper may discard useful tactile information that the real robot has. The policy is trained against the wrapped process, not an abstract engine name.

Diagnosing this path requires logs of requested and filtered actions, applied efforts, joint states, sensor timestamps, and termination reasons. If the demonstrations encode a different command path, the policy may be learning it accurately while still missing the behavior we intended.

## Numerical checks need a physical expectation {#numerics}

The audit reports sliding behavior that changes unexpectedly with timestep refinement, and a collision where a bottle leaves with more upward speed than expected from the incoming motion. Interpreting these anomalies requires checking the full energy balance and control process. Motors, constraints and moving boundaries can legitimately add energy; a passive drop test must account for those channels before calling an increase artificial.

For a controlled passive experiment, one can track an approximate balance:

$$
\Delta E=W_{\mathrm{external}}+W_{\mathrm{actuation}}-D+E_{\mathrm{numerical}}.
$$

This equation is used to check the energy residual; it is not an exact conservation relation for every contact discretization. The question is whether the unexplained residual is small enough for the intended task. Penetration correction, stabilization and solver tolerances can create systematic artifacts even when a rendered trajectory looks plausible.

MuJoCo's documentation explains that its soft-contact formulation and hard-contact complementarity models are different approximations to physical reality. The choice of friction cone, regularization, and compliance changes the modeling assumptions as well as runtime. [@mujoco-computation]

Timestep refinement should therefore be assessed through a convergence envelope and task-relevant quantities, not an expectation that every individual nonsmooth collision improves monotonically. Vary timestep, solver settings, precision, batching and processor where supported. Check whether the conclusion survives, and investigate systematic sensitivity.

A more accurate simulation can also make an old policy look worse. That may mean the policy relied on an artifact, not that the corrected simulator regressed. Keep an independently specified feasible controller as a positive control so that “harder” does not silently become “impossible.”

## Do the scoring conditions match the task? {#scoring}

The RoboDojo audit reports full xylophone credit when a mallet passes above keys without contact, and partial bottle-task credit for pushing bottles into a bin without the requested pick-up. These examples show that meeting a spatial condition does not establish that the requested strike or grasp took place. [@robodojo-audit-2026]

A score based on proximity can be perfectly implemented and still measure the wrong thing. A stronger evaluator may need contact events, grasp state, temporal order or a task-specific consequence. More conditions are not automatically better either: an overconstrained checker can reject legitimate alternative solutions. The test suite needs both honest successes and carefully designed near misses.

This is especially important under optimization. A bug encountered occasionally in passive data can become a dominant strategy once RL or search rewards it. Better training may widen the gap between score and intended behavior. The [reward-hacking essay](evaluation-and-reward.html) analyzes the same mechanism for LLMs.

The audit's scope must remain visible: three tasks were examined deeply, 51 received lighter checks, and corrected hand-written solutions were compared across 20 layouts. The results do not establish a ranking reversal for every trained policy, nor do they measure all physical parameters on the actual robot.

There is also a version issue. The v1 paper snapshot and the abstract of [v3](https://arxiv.org/html/2607.04434v3) both report 42 simulation tasks and 18 real tasks; the audit describes 54 simulated tasks. Those releases have not been reconciled through runs of pinned commits in this article. Treating all these counts as one immutable benchmark would be unwarranted. The benchmark paper also describes complementary physical tasks rather than a one-to-one matched simulation/real-world suite. A shared interface does not itself establish sim-real rank correlation. [@robodojo-benchmark-2026]

## Simulation throughput and scenario coverage {#throughput}

GPU simulation makes large policy sweeps and diverse environments practical. But “steps per second” is incomplete without the number of environments, physics substeps, control rate, sensors, rendering, reset work and policy inference. One control step with four physics substeps is not the same unit as one physics step.

The software layer also matters. Newton's current README describes a GPU physics framework built on Warp and integrating MuJoCo Warp as a primary backend. Comparing “Newton versus MuJoCo Warp” without specifying the selected solver can compare a framework against one of its own components. Likewise, a task framework, a rendering application and a contact solver should not be treated as equivalent benchmark units. [@newton-readme]

A useful throughput measure is the cost of producing a valid training or evaluation transition under the required sensors and dynamics. A faster configuration that removes the task's decisive contact behavior changes the experiment. A thousand cloned environments can improve estimation within a condition while adding little coverage of new objects or mechanisms.

Extra throughput can expand coverage of contact transitions, recovery near failure, uncertain parameters, varied initial states, and held-out scenes. The configuration needs validation first; otherwise, faster training may also accelerate exploitation of simulation errors.

## Action encoding and responses in visual simulation {#visual}

NVIDIA's current Cosmos engineering article distinguishes workflows that render visual variation from externally maintained physical state from workflows that directly predict the next observation from scene and action. For example, its robot Sim-Transfer path changes visual appearance while a physics simulator maintains state; Sim-Bimanual predicts subsequent observations from robot actions. These have different sources of physical consistency. [@cosmos-simulation-2026]

A renderer can improve visual diversity without being responsible for dynamics. An action-conditioned predictor must additionally preserve what a different action would cause. A convincing video under one recorded action sequence does not validate counterfactual control.

Before measuring that model, verify the action encoding. A recent Navigation World Models audit finds mismatches in reference frame, normalization offset and yaw wrapping between training and rollout code. Correcting inputs to one frozen checkpoint reduces reported mean DreamSim error by 42% on 150 RECON clips; a one-chunk check misses the problem, and fixing only one mismatch makes it worse. Improved downstream control remains unproven in that study. [@action-interface-2026]

As in the friction-delivery bug, the model receives something different from the intended input. An interface check can isolate that discrepancy before changing the model. Otherwise a new architecture may spend capacity compensating for preprocessing.

Physical appearance also leaves hidden variables. *Can Visual World Models See Force?* probes 13 models on two synchronized video/force datasets and separates contact detection, temporal force tracking and force magnitude. Its results find contact detection much easier than recovering force magnitude. A limited probe failing to decode a quantity does not prove the representation contains no relevant information, but it does challenge the assumption that persuasive motion implies usable force knowledge. [@visual-force-2026]

WorldPhy adds fine-grained ratings of robotic video plausibility and reports weaknesses in contact causality and support dynamics. That is a useful evaluation layer, while its learned reward model remains a judge with an error distribution. Human-aligned plausibility scores do not replace measured forces, consistent action interventions or downstream policy transfer. [@worldphy-2026]

## For checkpoint selection, measure the cost of the wrong ranking {#selection}

Ming-Yu Liu describes a concrete workflow around 29:36–31:26 in the Practical AI transcript: use simulated interactions to narrow policy hypotheses, then physically test the promising few. This gives simulation a specific decision to support. It need not reproduce every pixel equally well; it must avoid discarding the policies worth testing. [@practicalai-physical-2026]

For a fixed candidate set `P`, let `Sₖ` be the top `k` policies according to simulation, and let `Qᵣ` denote a higher-is-better physical-task score. A useful diagnostic is selection regret:

$$
\mathcal{R}_k=\max_{\pi\in P}Q_r(\pi)-\max_{\pi\in S_k}Q_r(\pi).
$$

In an illustrative four-policy comparison, suppose simulation ranks A, B, C, D while their true physical success probabilities are 0.60, 0.55, 0.90, 0.40. Keeping only A and B loses the best policy and incurs 0.30 regret, or 30 percentage points. A low average visual error would not repair that decision.

Measuring this quantity requires physical evidence outside the chosen shortlist, such as a fully evaluated held-out candidate set or an explicitly designed audit sample. Testing only the selected policies cannot establish what was missed. Finite-trial uncertainty also matters: maxima of noisy success estimates can exaggerate apparent regret. Report uncertainty and task-level coverage rather than treating repeated runs as independent new tasks.

This objective differs from training a policy through a learned model's gradients. An evaluator that ranks a fixed set correctly may still expose exploitable errors once an optimizer searches against it. Hold out policy families and test increasingly optimized candidates. The intended decision—shortlisting, gradient-based improvement, or failure detection—should determine the fidelity criterion.

## Calibrating parameters for the intended decisions {#calibration}

Calibration can prioritize uncertain quantities by their influence on the decision. This gives a more specific criterion for choosing the next measurement than overall digital-twin fidelity.

For a frictional grasp, visual geometry may be well known while pad friction, effort limits and latency dominate failure. A single successful grasp may not identify them: several combinations can explain the same outcome. System identification needs interventions that distinguish plausible models, followed by held-out interactions that test whether the distinction matters.

Randomization should then cover defensible uncertainty, preserve correlations where needed, and be verified in the active engine state. Very broad independent ranges can create implausible robots or teach a policy to avoid useful behavior. Narrow ranges can conceal fragility. The relevant criterion is performance under plausible deployment conditions, not how many parameters appear in the randomization file.

Learned dynamics add another axis. A surrogate can be useful for fast policy improvement while imperfect as a general simulator, provided its updates are validated against the environment that matters. The [whole-body control analysis](whole-body-control.html) explains why forward prediction error and policy-gradient reliability need separate checks.

## Reproducible benchmark releases {#experiment}

A reproducible benchmark release should include a pinned asset/configuration/controller version, engine readbacks after reset, representative physical probes, action/observation timing, success-check counterexamples and known unsupported regimes. Corrections that change dynamics or scoring should produce a new benchmark version and fresh comparable baselines.

To test whether these audits improve research conclusions, run several fixed policies before and after each repair. Separate parameter delivery, physical values, controller behavior and scoring changes. Evaluate a feasible reference controller and adversarial near misses, then compare real-world task performance where matched tasks exist. Use confidence intervals appropriate to distinct tasks and layouts rather than counting correlated repeats as new coverage.

One hypothesis is that repairing execution and scoring will reduce some apparent algorithmic differences. Remaining gaps could then be tested against missing physical or perceptual information. The record of runtime parameters, commands, observations, and success conditions is necessary to make that comparison attributable.
