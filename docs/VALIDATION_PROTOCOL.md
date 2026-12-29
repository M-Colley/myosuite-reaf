# Validation protocol: `myosuite-reaf` against MyoSuite

This protocol was committed before any result was computed. Changes after that are listed at the end.

## Question

Does each of the 59 registered environments behave like the MyoSuite `dev` environment with the same ID?

## Separating causes

MyoSuite requires MuJoCo 3 and `myo-sim` 0.2.5. `myosuite-reaf` requires MuJoCo 4 and `myo-sim` 0.3.0. MyoSuite also runs under MuJoCo 4 if its two version pins are overridden, so four setups replay the same states and actions:

| Setup | Code | MuJoCo | myo-sim |
| :--- | :--- | :--- | :--- |
| `reference` | MyoSuite | as in `myosuite-reaf` | as in `myosuite-reaf` |
| `reaf` | `myosuite-reaf` | 4 | 0.3.0 |
| `ms_assets` | MyoSuite | as in `myosuite-reaf` | 0.2.5 |
| `ms_native` | MyoSuite | 3 | 0.2.5 |

- `reaf` against `reference`: porting error. Everything except the environment code is equal.
- `ms_assets` against `reference`: effect of the `myo-sim` version.
- `ms_native` against `ms_assets`: effect of the MuJoCo version.

The pass or fail verdict of an environment uses only the first comparison. The other two are reported with the same tolerances.

## Replayed episodes

The reference setup generates the episodes. Before every control step, all setups receive the same `qpos`, `qvel`, `act` and solver warm start. Errors therefore do not accumulate, and one step covers the full physics and task code. Counters and fatigue compartments are not overwritten.

1. Two episodes over the full horizon or until termination. One uses independent uniform actions. The other holds each action for 10 steps and exceeds the action limits by up to 20 %, to cover clipping.
2. 40 episodes of up to 4 steps with targets (pose, reach) or root height and yaw (walk) placed on both sides of the success and failure thresholds.
3. Walk only: 211 steps at the target velocity with an interruption, to cover the one-second success rule.
4. One step from a diverging state (`qvel` = 1e11), to cover the termination after a failed simulation. Only `terminated` and a reward of at most 0 are checked.

The first episode is also replayed without overwriting the state. This free-running error is descriptive, because contact dynamics amplify rounding errors.

## Tolerances

`myosuite-reaf` computes controls, observations and rewards in `float32` (relative rounding 6e-8), MyoSuite in `float64`. One control step propagates that rounding through 5 to 10 physics steps. The tolerance leaves a factor of about 100 for this.

| Quantity | Rule |
| :--- | :--- |
| Observation, `qpos`, `act`, `ctrl`, fatigue compartments, reward terms | absolute error at most `1e-5 * (1 + abs(reference))` |
| Total reward | at most the sum of the term tolerances times the absolute weights |
| `terminated`, `truncated`, `solved` | equal in every step |

`qvel` is judged through the observation, which contains it.

## Resets

1000 resets per setup. A component that is constant in the reference must be equal within the tolerance above. Random components are compared with a two-sample Kolmogorov-Smirnov test. The correlations between random components are compared with Fisher's z test. Both use a family-wise error rate of 0.01 per environment (Bonferroni). With 1000 samples, the test detects a distribution difference (KS distance) of roughly 0.1 or more. The fatigue variants are also tested with random initial fatigue.

## Verdict

An environment passes if observations, state, rewards, `terminated`/`truncated`/`solved`, divergence handling and resets all pass. If the reference never produced both values of `terminated` or `solved`, the report marks that outcome as not exercised. All environments are reported.

## Changes after the first run

1. Item 3 used 110 steps. One control step of the walk task lasts 0.01 s, so the one-second rule was never reached. It now uses 211 steps. This adds coverage and changes no tolerance.
2. `ms_native` against `reference` was added. It gives the joint effect of both versions, because the `myo-sim` and MuJoCo effects cancel each other in the arm task.
3. A second analysis was added for environments that exceed a tolerance. It was added after one environment exceeded the observation tolerance in 1 of 338 steps. MyoSuite repeats the episodes with the controls that `myosuite-reaf` computed. The verdict is `rounding` if these controls differ from MyoSuite's by at most 5e-7, MyoSuite then reproduces all outputs within the tolerance, and the reset checks pass. Otherwise it is `fail`. No tolerance changed, and `rounding` is reported separately from `pass`.
4. MyoSuite 3.2.0 requires `myo-sim` 0.3.0, the version of `myosuite-reaf`. From 2026-12-29 on, `ms_assets` is left out, and `ms_native` against `reference` gives the effect of the MuJoCo version. The tolerances are unchanged.
