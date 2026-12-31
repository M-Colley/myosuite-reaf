# Results: walking training in `myosuite-reaf` and MyoSuite

The follow-up shows no difference between the simulators. Three of 15 new policies from `myosuite-reaf` and four of 15 new policies from MyoSuite failed. The [protocol](PROTOCOL_WALKING.md) was fixed before the training and defines the question, the test and the decision rules.

## Primary test

| | `myosuite-reaf` | MyoSuite |
|---|---:|---:|
| New policies | 15 | 15 |
| Failed policies (success rate below 0.5) | 3 (20 %) | 4 (27 %) |

The difference is -6.7 percentage points (95 % CI [-35.1, +23.0], two-sided Boschloo exact test, p = 0.86). According to the protocol, no difference is shown. The interval is wide. It still includes a failure rate that is up to 23 percentage points higher in `myosuite-reaf` and one that is up to 35 points higher in MyoSuite. The result is therefore no proof that both simulators train equally well.

In the first study, two of five policies from `myosuite-reaf` and none of five from MyoSuite failed. The new policies do not repeat this difference. Over both studies, 5 of 20 policies from `myosuite-reaf` and 4 of 20 from MyoSuite failed. This count is descriptive, because the first study led to the question.

## Single policies

The table gives the success rate in MyoSuite on the CPU over 100 episodes.

| Seed | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | Mean |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `myosuite-reaf` | 0.68 | 1.00 | 1.00 | 0.99 | 1.00 | **0.22** | 1.00 | 1.00 | 1.00 | **0.00** | 0.66 | **0.45** | 1.00 | 0.99 | 1.00 | 0.80 |
| MyoSuite | **0.25** | 0.84 | 0.87 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **0.00** | 1.00 | 1.00 | 1.00 | **0.41** | **0.24** | 0.77 |

Bold values mark failed policies. The three failed policies from `myosuite-reaf` end 54 to 85 % of their episodes early. Three of the four failed policies from MyoSuite never end an episode early and miss the speed criterion instead. The fourth (seed 15) ends 9 % of its episodes early. The protocol has no test for this pattern.

About one in five walking policies fails with these settings. A comparison of walking methods therefore needs many more than five seeds.

## Transfer

The new policies also transfer in both directions by the rules of the first study. The mean gap in success rate is +0.001 (90 % CI [-0.005, +0.008]) for policies from `myosuite-reaf` and 0.000 (90 % CI [-0.009, +0.009]) for policies from MyoSuite. The largest gap of a single policy is 0.04.

## Limits

- The test detects only large differences. Its power is 0.81 for true failure rates of 40 % and 2 %.
- The result holds for one task, one algorithm and one training length.
- Other programs used the GPU during a part of the training. The training times are therefore no speed comparison.

No training crashed, and all 30 policies are included.

## Data

The folder [`results_walking`](results_walking) contains the output of `analyse.py` and `compare_walking.py`, all 18000 episodes and the metadata of each run. The package versions are those of the first study (`results/freeze-*.txt`).
