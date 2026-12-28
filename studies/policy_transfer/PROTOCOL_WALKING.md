# Protocol: walking training in `myosuite-reaf` and MyoSuite

This protocol is a follow-up to the [policy transfer study](PROTOCOL.md). It was written after the [results](RESULTS.md) of that study were known, and committed before any policy of the follow-up was trained. Changes after that are listed at the end.

## Question

Do walking policies fail more often after training in `myosuite-reaf` than after training in MyoSuite?

In the first study, two of five policies from `myosuite-reaf` and none of five policies from MyoSuite failed. This observation led to the question, so it cannot also answer it. The test below uses new policies only.

## Conditions

- **Task:** `myoLegWalk-v0`.
- **Trained in:** `myosuite-reaf` and MyoSuite.
- **Seeds:** 6 to 20 in each simulator. This gives 30 new policies. Equal seeds give different random numbers in the two simulators, so the policies are not paired.
- **Everything else:** as in the first study. This includes the package versions, PPO settings, 3000 iterations, 2048 worlds, the evaluation of the last policy, the three evaluators and the 100 start states.

A run that crashes is repeated with the same seed and reported. A run that finishes is never repeated. The test is run once, after all 30 policies have been trained and evaluated. If the training has to end early, the report gives the number of finished policies and describes them without a test.

## Analysis

The unit of analysis is the policy (n = 15 per simulator).

- **Failure:** a policy fails if its success rate in MyoSuite on the CPU is below 0.5. All policies are judged in the same evaluator. In the first study, `myosuite-reaf` gave the same success rate for every walking policy.
- **Primary test:** two-sided Boschloo exact test of the number of failed policies, at the 5 % level.
- **Effect size:** difference in the share of failed policies with a 95 % confidence interval (Newcombe).

| Result | Statement |
| :--- | :--- |
| p < 0.05, more failures from `myosuite-reaf` | walking training fails more often in `myosuite-reaf` |
| p < 0.05, more failures from MyoSuite | walking training fails more often in MyoSuite |
| all other cases | no difference shown; the interval gives the differences that remain possible |

**Secondary, descriptive:** success rate and return per policy, share of solved steps, terminated episodes, the transfer gaps of the new policies, and the counts of both studies together.

## Number of seeds

The power of the primary test was calculated from exact binomial probabilities.

| Policies per simulator | True failure rates 40 % and 2 % | 40 % and 5 % | 30 % and 2 % |
| ---: | ---: | ---: | ---: |
| 10 | 0.53 | 0.43 | 0.29 |
| 15 | 0.81 | 0.67 | 0.58 |
| 20 | 0.91 | 0.81 | 0.68 |

We chose 15. Twenty policies per simulator would need about one third more GPU time.

## Limits

- The test detects only large differences. The power is 0.58 for failure rates of 30 % and 2 %.
- The simulators differ in the environment code and in the MuJoCo Warp version (4.2.0 and 3.17.0). The study does not separate these causes.
- The result holds for one task, one algorithm and one training length. A failed policy could still succeed with more iterations.

## Changes after the first run

None.
