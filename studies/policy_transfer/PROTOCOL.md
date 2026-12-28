# Protocol: policy transfer between `myosuite-reaf` and MyoSuite

This protocol was committed before any policy of the study was trained. Changes after that are listed at the end.

## Question

Does a policy that was trained in `myosuite-reaf` reach the same success rate in MyoSuite, and does a policy that was trained in MyoSuite reach the same success rate in `myosuite-reaf`?

The [validation](../../docs/VALIDATION_PROTOCOL.md) compared single steps from equal states with random actions. A policy visits other states, and small errors accumulate over an episode. The validation therefore cannot answer this question.

## Conditions

| Factor | Levels |
| :--- | :--- |
| Trained in | `myosuite-reaf` (MuJoCo Warp 4), MyoSuite (`mjlab` backend, MuJoCo Warp 3) |
| Evaluated in | `myosuite-reaf` (MuJoCo 4, CPU), MyoSuite (MuJoCo 3, CPU), MyoSuite with MuJoCo 4 and `myo-sim` 0.3.0 (CPU) |
| Task | the six tasks below |
| Seed | 1 to 5 |

This gives 60 policies. MyoSuite is pinned to `f15e0003`, the commit of the validation, with MuJoCo and MuJoCo Warp 3.17.0. `myosuite-reaf` is `79c6be45`.

| Task | Muscles | Reason | PPO iterations | Steps per world and iteration | Discount |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | 6 | smallest model | 200 | 24 | 0.97 |
| `myoFingerPoseRandom-v0` | 5 | tendon-driven finger | 500 | 24 | 0.97 |
| `myoHandReachRandom-v0` | 39 | five fingertips | 2000 | 24 | 0.97 |
| `myoArmReachRandom-v0` | 50 | shoulder, elbow and wrist | 3000 | 24 | 0.97 |
| `myoTorsoPoseFixed-v0` | 216 | largest muscle count | 300 | 24 | 0.97 |
| `myoLegWalk-v0` | 80 | ground contact, only task with a known MuJoCo version effect | 3000 | 48 | 0.99 |

## Training

Both simulators use the same trainer (`rsl-rl-lib`, PPO) with the same settings and 2048 parallel worlds. The settings are MyoSuite's defaults (`settings.py`). Every run has a fixed length. The policy after the last iteration is evaluated, without early stopping and without choosing a checkpoint. A run that crashes is repeated with the same seed and reported. A run that finishes is never repeated.

## Evaluation

Each policy runs with its mean action in 100 episodes per evaluator. MyoSuite draws the start states and targets once per task. All policies and evaluators use the same ones. The torso and walking tasks always start from one state, so every episode would be the same. Their initial joint velocities receive Gaussian noise (standard deviation 0.05 rad/s, not on the floating base), and coupled joints follow the joints that drive them.

- **Primary measure:** success rate, the share of episodes that MyoSuite's `solved` flag marks as solved in the last step.
- **Secondary measures:** return, share of solved steps, episode length, share of terminated episodes.
- **Controls:** the untrained network of every run, and the return in the training simulator on the GPU.

## Analysis

The unit of analysis is the policy (n = 5 per task and direction). The gap of a policy is its success rate in the other package minus its success rate in its own package, both on the CPU. The report gives the mean gap with a 90 % confidence interval over seeds (t distribution).

| Verdict | Rule |
| :--- | :--- |
| not learned | mean success in the own package below 0.5; no statement about transfer |
| transfers | the 90 % interval lies within ±0.05 (equivalent to two one-sided tests at the 5 % level) |
| differs | the 90 % interval lies completely outside ±0.05 |
| inconclusive | all other cases |

The statement "policies transfer in all learned tasks" requires the verdict "transfers" in every learned task and direction. This needs no correction for multiple tests, because all of them must hold. Single verdicts are not corrected.

The evaluator with MuJoCo 4 separates the causes. `myosuite-reaf` against MyoSuite with MuJoCo 4 shows the effect of the environment code. MyoSuite with MuJoCo 4 against MyoSuite shows the effect of the MuJoCo and `myo-sim` versions. This comparison is descriptive.

## Limits

- The success rate of a policy has a standard error of up to 0.05 with 100 episodes. The gap is less affected, because the episodes are paired.
- Five seeds detect only large differences in training success between the simulators. The study does not test such differences.
- The fatigue, sarcopenia and reafferentation variants are not covered.

## Changes before the first run

Short timing runs with a separate seed (0) preceded this change. No policy of the study had been trained.

1. MyoSuite uses MuJoCo and MuJoCo Warp 3.17.0. `mjlab` 1.6 limits both to 3.11. MuJoCo Warp 3.11 computes wrong lengths for some tendons that wrap on the inside of a geometry ([mujoco_warp#1713](https://github.com/google-deepmind/mujoco_warp/issues/1713), fixed in 3.16). We compared MuJoCo and MuJoCo Warp in 512 random poses per task, with joint angles drawn uniformly from their limits and MuJoCo Warp on its CPU device. With 3.11, the error exceeds 0.1 mm in 31 % of the poses of the hand and arm tasks and reaches 21 mm and 42 mm. The other four tasks stay below 0.03 mm. With 3.17.0 and 4.2.0, all six tasks stay below 0.001 mm. MyoSuite policies would otherwise train with a simulator error that is absent in the evaluation. The results therefore do not cover the hand and arm tasks of a default `myosuite[mjlab]` installation. `check_tendons.py` repeats the comparison.

## Changes after the first run

No task, seed, setting or decision rule changed. One training crashed: walking, `myosuite-reaf`, seed 3, at iteration 1147 with CUDA error 719. It was repeated from the start with the same seed, as planned. The repeat was completed and is used in the results. The per-seed and per-episode comparisons in the report were added after the results were known and are descriptive.
