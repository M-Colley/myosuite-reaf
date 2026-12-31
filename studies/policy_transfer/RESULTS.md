# Results: policy transfer between `myosuite-reaf` and MyoSuite

Policies transfer in all six tasks and in both directions. The largest mean gap in success rate is 0.004, and the margin that was fixed before the training is 0.05. The [protocol](PROTOCOL.md) defines the tasks, measures and decision rules.

## Transfer

Each row gives the mean over five policies with 100 episodes each. The gap is the success rate in the other package minus the success rate in the own package.

| Task | Trained in | Success in own package | Success in other package | Gap [90 % CI] | Verdict |
|---|---|---:|---:|---:|---|
| Elbow pose | `myosuite-reaf` | 1.000 | 1.000 | 0.000 [0.000, 0.000] | transfers |
| Elbow pose | MyoSuite | 1.000 | 1.000 | 0.000 [0.000, 0.000] | transfers |
| Finger pose | `myosuite-reaf` | 0.988 | 0.990 | +0.002 [-0.002, +0.006] | transfers |
| Finger pose | MyoSuite | 0.986 | 0.982 | -0.004 [-0.013, +0.005] | transfers |
| Hand reach | `myosuite-reaf` | 0.952 | 0.952 | 0.000 [0.000, 0.000] | transfers |
| Hand reach | MyoSuite | 0.952 | 0.952 | 0.000 [0.000, 0.000] | transfers |
| Arm reach | `myosuite-reaf` | 0.854 | 0.854 | 0.000 [0.000, 0.000] | transfers |
| Arm reach | MyoSuite | 0.882 | 0.882 | 0.000 [0.000, 0.000] | transfers |
| Torso pose | `myosuite-reaf` | 1.000 | 1.000 | 0.000 [0.000, 0.000] | transfers |
| Torso pose | MyoSuite | 1.000 | 1.000 | 0.000 [0.000, 0.000] | transfers |
| Walking | `myosuite-reaf` | 0.600 | 0.600 | 0.000 [0.000, 0.000] | transfers |
| Walking | MyoSuite | 0.986 | 0.986 | 0.000 [0.000, 0.000] | transfers |

Intervals of zero width occur because no policy of that row changed its success rate. The untrained networks solve no episode, except for 15.6 % in the elbow task.

## Single episodes

The success flag differs between the packages in 3 of 6000 paired episodes, all in the finger task. Both packages end every episode at the same step. The median difference in return is below 0.0001 in all tasks except walking, where it is 2.7 to 3.5 at a return of about 20000. The return differs by more than 1 % in 7 of 6000 pairs. The largest difference is 14.6 % in a finger episode.

The MuJoCo version changes no success flag. The three changed episodes therefore come from the comparison between `myosuite-reaf` and MyoSuite with MuJoCo 4, which use the same MuJoCo version.

## Walking

Walking policies from `myosuite-reaf` have a mean success rate of 0.600, and those from MyoSuite 0.986. Both values are the same in both packages, so the difference arises during training. Three of the five `myosuite-reaf` policies succeed in every episode. The policies of seeds 1 and 3 fail in every episode. They never fall, but they leave the permitted speed range at least once in the last second of every episode. Seed 3 is the repeated run, and seed 1 shows the same pattern without a crash.

The study was not designed to compare the training success of the simulators. Two failures in five seeds do not show that walking policies train worse in `myosuite-reaf`. A [follow-up](RESULTS_WALKING.md) with 15 new policies per simulator shows no difference.

## Limits

- The fatigue, sarcopenia and tendon transfer variants were not tested.
- MyoSuite was trained with MuJoCo Warp 3.17.0. The results do not cover the hand and arm tasks of a default `myosuite[mjlab]` installation, which uses version 3.11.
- All policies come from one algorithm with one group of settings.
- Other programs shared the PC during the training. The training times in `runs.csv` are therefore no speed comparison.

## Data

The folder [`results`](results) contains the data behind this page.

- `tables.md`, `transfer.csv`, `scores.csv` and `runs.csv` are the output of `analyse.py`.
- `episodes.csv.gz` has one row for each of the 36000 episodes, including those of the untrained networks.
- `metas.json` holds the settings and versions of each run.
- `freeze-*.txt` list the installed packages. `LOCAL_PATH` replaces a local folder. The `src` folder of `myosuite-reaf` used there is identical to commit 04265abd.

The trained policies are not in the repository.
