Result of the first run, before the porting errors were fixed (commit 6442225b): 0 of 59 environments pass.

- `reference`: mujoco 4.2.0, myo-sim 0.3.0, myosuite 3.1.0, numpy 2.5.5
- `reaf`: mujoco 4.2.0, myo-sim 0.3.0, reaf-sim 1.1.1, torch 2.15.0, numpy 2.5.5
- `ms_assets`: mujoco 4.2.0, myo-sim 0.2.5, myosuite 3.1.0, numpy 2.5.5
- `ms_native`: mujoco 3.17.0, myo-sim 0.2.5, myosuite 3.1.0, numpy 2.5.5

Largest error in units of the tolerance (at most 1 passes).

| Environment | Verdict | observation | state | reward | flags | divergence | resets | terminated / solved steps |
|---|---|---|---|---|---|---|---|---|
| `motorFingerPoseFixed-v0` | **fail** | 0.0085 | 0.002 | 0.0083 | 0 | differs | 0 | 7 / 28 |
| `motorFingerPoseRandom-v0` | **fail** | 0.009 | 0.002 | 0.0085 | 0 | differs | 0.0068 | 7 / 58 |
| `motorFingerReachFixed-v0` | **fail** | 0.0039 | 0.002 | 0.0049 | 0 | differs | 0.00025 | 10 / 10 |
| `motorFingerReachRandom-v0` | **fail** | 0.0038 | 0.0019 | 0.0043 | 0 | differs | 0.0063 | 12 / 14 |
| `myoArmReachFixed-v0` | **fail** | 0.022 | 0.0093 | 0.0059 | 0 | differs | 0.0012 | 12 / 15 |
| `myoArmReachRandom-v0` | **fail** | 0.012 | 0.0076 | 0.007 | 0 | differs | 0.11 | 10 / 12 |
| `myoElbowPose1D6MExoFixed-v0` | **fail** | 0.0098 | 0.0065 | 0.0094 | 0 | differs | 0.014 | 13 / 48 |
| `myoElbowPose1D6MExoRandom-v0` | **fail** | 12 | 3 | 5.7 | 0 | differs | 0.067 | 12 / 29 |
| `myoElbowPose1D6MFixed-v0` | **fail** | 0.017 | 0.0066 | 0.017 | 0 | differs | 0.014 | 11 / 47 |
| `myoElbowPose1D6MRandom-v0` | **fail** | 0.011 | 0.0068 | 0.01 | 0 | differs | 0.016 | 10 / 61 |
| `myoFatiArmReachFixed-v0` | **fail** | 5.7 | 1.4e+03 | 0.029 | 0 | differs | 0.013 | 13 / 9 |
| `myoFatiArmReachRandom-v0` | **fail** | 5.7 | 1.2e+03 | 0.02 | 0 | differs | 0.11 | 10 / 12 |
| `myoFatiElbowPose1D6MExoFixed-v0` | **fail** | 4.9 | 8.3e+02 | 2.2 | 0 | differs | 0.014 | 7 / 69 |
| `myoFatiElbowPose1D6MExoRandom-v0` | **fail** | 11 | 8e+02 | 5.8 | 0 | differs | 0.67 | 15 / 45 |
| `myoFatiElbowPose1D6MFixed-v0` | **fail** | 4.8 | 7.7e+02 | 2.1 | 0 | differs | 0.014 | 11 / 85 |
| `myoFatiElbowPose1D6MRandom-v0` | **fail** | 4.9 | 8.1e+02 | 2.1 | 0 | differs | 0.016 | 14 / 37 |
| `myoFatiFingerPoseFixed-v0` | **fail** | 15 | 2.7e+02 | 0.97 | 0 | differs | 0.051 | 13 / 24 |
| `myoFatiFingerPoseRandom-v0` | **fail** | 5.8e+02 | 3e+02 | 8.8 | 0 | differs | 0.033 | 8 / 17 |
| `myoFatiFingerReachFixed-v0` | **fail** | 8.3 | 3.2e+02 | 0.091 | 0 | differs | 0.17 | 13 / 2 |
| `myoFatiFingerReachRandom-v0` | **fail** | 11 | 4e+02 | 0.14 | 0 | differs | 0.0063 | 7 / 0 |
| `myoFatiHandPoseFixed-v0` | **fail** | 11 | 1.4e+03 | 0.36 | 0 | differs | 0.0039 | 13 / 14 |
| `myoFatiHandPoseRandom-v0` | **fail** | 9.7 | 1.2e+03 | 0.37 | 0 | differs | 0.092 | 12 / 17 |
| `myoFatiHandReachFixed-v0` | **fail** | 8.7 | 1.7e+02 | 0.031 | 0 | differs | 0.04 | 21 / 11 |
| `myoFatiHandReachRandom-v0` | **fail** | 11 | 1.3e+03 | 0.019 | 0 | differs | 0.031 | 11 / 10 |
| `myoFatiLegWalk-v0` | **fail** | 1.3e+05 | 3e+04 | 1e+05 | differs | differs | 0.019 | 38 / 0 |
| `myoFatiTorsoExoPoseFixed-v0` | **fail** | 0.69 | 1.9e+02 | 0.046 | 0 | differs | 0.034 | 13 / 82 |
| `myoFatiTorsoPoseFixed-v0` | **fail** | 0.69 | 1.8e+02 | 0.046 | 0 | differs | 0.034 | 10 / 65 |
| `myoFingerPoseFixed-v0` | **fail** | 0.032 | 0.0063 | 0.0069 | 0 | differs | 0 | 13 / 17 |
| `myoFingerPoseRandom-v0` | **fail** | 0.014 | 0.0066 | 0.0072 | 0 | differs | 0.0068 | 11 / 24 |
| `myoFingerReachFixed-v0` | **fail** | 0.0069 | 0.0064 | 0.003 | 0 | differs | 0.00025 | 13 / 2 |
| `myoFingerReachRandom-v0` | **fail** | 0.018 | 0.0065 | 0.0041 | 0 | differs | 0.0063 | 9 / 1 |
| `myoHandPoseFixed-v0` | **fail** | 0.0094 | 0.0069 | 0.013 | 0 | differs | 0.0016 | 10 / 27 |
| `myoHandPoseRandom-v0` | **fail** | 0.011 | 0.0068 | 0.0095 | 0 | differs | 0.092 | 10 / 17 |
| `myoHandReachFixed-v0` | **fail** | 0.011 | 0.0069 | 0.0096 | 0 | differs | 0.0021 | 19 / 9 |
| `myoHandReachRandom-v0` | **fail** | 0.011 | 0.0069 | 0.008 | 0 | differs | 0.0085 | 13 / 13 |
| `myoLegWalk-v0` | **fail** | 1.5e+05 | 2.7e+04 | 1.8e+04 | 0 | differs | 0.0025 | 32 / 0 |
| `myoReafHandPoseFixed-v0` | **fail** | 0.0078 | 0.0069 | 0.0098 | 0 | differs | 0.0016 | 7 / 27 |
| `myoReafHandPoseRandom-v0` | **fail** | 0.011 | 0.0069 | 0.012 | 0 | differs | 0.092 | 12 / 18 |
| `myoReafHandReachFixed-v0` | **fail** | 0.011 | 0.0069 | 0.01 | 0 | differs | 0.0021 | 24 / 6 |
| `myoReafHandReachRandom-v0` | **fail** | 0.011 | 0.0067 | 0.0087 | 0 | differs | 0.0085 | 15 / 9 |
| `myoSarcArmReachFixed-v0` | **fail** | 1.7e+03 | 6.8e+02 | 42 | 0 | differs | 0.0012 | 10 / 11 |
| `myoSarcArmReachRandom-v0` | **fail** | 3.8e+03 | 1.4e+03 | 39 | 0 | differs | 0.11 | 13 / 15 |
| `myoSarcElbowPose1D6MExoFixed-v0` | **fail** | 1.3e+03 | 2.4e+02 | 1e+05 | differs | differs | 0.014 | 12 / 57 |
| `myoSarcElbowPose1D6MExoRandom-v0` | **fail** | 1e+03 | 2e+02 | 3.3e+04 | differs | differs | 0.067 | 13 / 55 |
| `myoSarcElbowPose1D6MFixed-v0` | **fail** | 1.5e+03 | 2.7e+02 | 5e+04 | 0 | differs | 0.014 | 8 / 62 |
| `myoSarcElbowPose1D6MRandom-v0` | **fail** | 1.5e+03 | 2.9e+02 | 5e+04 | differs | differs | 0.016 | 9 / 56 |
| `myoSarcFingerPoseFixed-v0` | **fail** | 1.1e+04 | 6e+03 | 1e+05 | differs | differs | 0 | 7 / 27 |
| `myoSarcFingerPoseRandom-v0` | **fail** | 9.5e+03 | 3.5e+03 | 3e+03 | 0 | differs | 0.0068 | 11 / 28 |
| `myoSarcFingerReachFixed-v0` | **fail** | 1.3e+04 | 9.2e+03 | 1e+05 | differs | differs | 0.00025 | 8 / 5 |
| `myoSarcFingerReachRandom-v0` | **fail** | 4.9e+03 | 4.8e+03 | 1e+05 | differs | differs | 0.0063 | 12 / 1 |
| `myoSarcHandPoseFixed-v0` | **fail** | 1.2e+03 | 9e+02 | 1.8e+02 | 0 | differs | 0.0016 | 14 / 20 |
| `myoSarcHandPoseRandom-v0` | **fail** | 2.3e+03 | 1.6e+03 | 3.1e+02 | 0 | differs | 0.092 | 10 / 23 |
| `myoSarcHandReachFixed-v0` | **fail** | 1.3e+03 | 9e+02 | 32 | 0 | differs | 0.0021 | 21 / 11 |
| `myoSarcHandReachRandom-v0` | **fail** | 1.2e+03 | 8.9e+02 | 32 | 0 | differs | 0.0085 | 8 / 14 |
| `myoSarcLegWalk-v0` | **fail** | 1e+05 | 2.8e+04 | 1.9e+04 | 0 | differs | 0.0025 | 39 / 0 |
| `myoSarcTorsoExoPoseFixed-v0` | **fail** | 4.7e+02 | 1.4e+02 | 55 | 0 | differs | 0.0028 | 9 / 72 |
| `myoSarcTorsoPoseFixed-v0` | **fail** | 5.4e+02 | 2.6e+02 | 50 | 0 | differs | 0 | 10 / 75 |
| `myoTorsoExoPoseFixed-v0` | **fail** | 0.0073 | 0.0079 | 0.0073 | 0 | differs | 0.0028 | 10 / 90 |
| `myoTorsoPoseFixed-v0` | **fail** | 0.0079 | 0.0076 | 0.012 | 0 | differs | 0 | 10 / 80 |

