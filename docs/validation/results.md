58 of 59 environments pass, 1 exceed the tolerance through float32 rounding of the controls, 0 fail.

- `reference`: mujoco 4.2.0, myo-sim 0.3.0, myosuite 3.1.0 f15e0003, numpy 2.5.5
- `reaf`: mujoco 4.2.0, myo-sim 0.3.0, reaf-sim 1.1.1, torch 2.15.0, numpy 2.5.5
- `ms_assets`: mujoco 4.2.0, myo-sim 0.2.5, myosuite 3.1.0, numpy 2.5.5
- `ms_native`: mujoco 3.17.0, myo-sim 0.2.5, myosuite 3.1.0, numpy 2.5.5

Largest error in units of the tolerance (at most 1 passes).

| Environment | Verdict | observation | state | reward | flags | divergence | resets | terminated / solved steps |
|---|---|---|---|---|---|---|---|---|
| `motorFingerPoseFixed-v0` | pass | 0.0085 | 0.002 | 0.0083 | 0 | 0 | 0 | 7 / 28 |
| `motorFingerPoseRandom-v0` | pass | 0.009 | 0.002 | 0.0085 | 0 | 0 | 0.0068 | 7 / 58 |
| `motorFingerReachFixed-v0` | pass | 0.0039 | 0.002 | 0.0049 | 0 | 0 | 0.00025 | 10 / 10 |
| `motorFingerReachRandom-v0` | pass | 0.0038 | 0.0019 | 0.0043 | 0 | 0 | 0.0065 | 12 / 14 |
| `myoArmReachFixed-v0` | pass | 0.022 | 0.0093 | 0.0059 | 0 | 0 | 0.0012 | 12 / 15 |
| `myoArmReachRandom-v0` | pass | 0.012 | 0.0076 | 0.007 | 0 | 0 | 0.11 | 10 / 12 |
| `myoElbowPose1D6MExoFixed-v0` | pass | 0.0098 | 0.0065 | 0.0094 | 0 | 0 | 0.014 | 13 / 48 |
| `myoElbowPose1D6MExoRandom-v0` | pass | 0.01 | 0.0069 | 0.0088 | 0 | 0 | 0.067 | 12 / 29 |
| `myoElbowPose1D6MFixed-v0` | pass | 0.017 | 0.0066 | 0.017 | 0 | 0 | 0.014 | 11 / 47 |
| `myoElbowPose1D6MRandom-v0` | pass | 0.011 | 0.0068 | 0.01 | 0 | 0 | 0.016 | 10 / 61 |
| `myoFatiArmReachFixed-v0` | pass | 0.013 | 0.018 | 0.0068 | 0 | 0 | 0.013 | 13 / 9 |
| `myoFatiArmReachRandom-v0` | pass | 0.18 | 0.038 | 0.0063 | 0 | 0 | 0.11 | 10 / 12 |
| `myoFatiElbowPose1D6MExoFixed-v0` | pass | 0.011 | 0.011 | 0.011 | 0 | 0 | 0.014 | 7 / 69 |
| `myoFatiElbowPose1D6MExoRandom-v0` | pass | 0.011 | 0.012 | 0.012 | 0 | 0 | 0.67 | 15 / 45 |
| `myoFatiElbowPose1D6MFixed-v0` | pass | 0.013 | 0.02 | 0.012 | 0 | 0 | 0.014 | 11 / 85 |
| `myoFatiElbowPose1D6MRandom-v0` | pass | 0.012 | 0.01 | 0.0086 | 0 | 0 | 0.016 | 14 / 37 |
| `myoFatiFingerPoseFixed-v0` | pass | 0.031 | 0.012 | 0.0078 | 0 | 0 | 0.051 | 13 / 24 |
| `myoFatiFingerPoseRandom-v0` | **rounding** | 2.1 | 0.35 | 0.04 | 0 | 0 | 0.033 | 8 / 17 |
| `myoFatiFingerReachFixed-v0` | pass | 0.093 | 0.0099 | 0.0031 | 0 | 0 | 0.17 | 13 / 2 |
| `myoFatiFingerReachRandom-v0` | pass | 0.014 | 0.014 | 0.003 | 0 | 0 | 0.0065 | 7 / 0 |
| `myoFatiHandPoseFixed-v0` | pass | 0.011 | 0.016 | 0.012 | 0 | 0 | 0.0039 | 13 / 14 |
| `myoFatiHandPoseRandom-v0` | pass | 0.011 | 0.014 | 0.0085 | 0 | 0 | 0.092 | 12 / 17 |
| `myoFatiHandReachFixed-v0` | pass | 0.011 | 0.015 | 0.008 | 0 | 0 | 0.04 | 21 / 11 |
| `myoFatiHandReachRandom-v0` | pass | 0.011 | 0.016 | 0.01 | 0 | 0 | 0.031 | 11 / 10 |
| `myoFatiLegWalk-v0` | pass | 0.034 | 0.011 | 0.033 | 0 | 0 | 0.019 | 37 / 12 |
| `myoFatiTorsoExoPoseFixed-v0` | pass | 0.0077 | 0.021 | 0.0087 | 0 | 0 | 0.034 | 13 / 82 |
| `myoFatiTorsoPoseFixed-v0` | pass | 0.0077 | 0.016 | 0.0083 | 0 | 0 | 0.034 | 10 / 65 |
| `myoFingerPoseFixed-v0` | pass | 0.032 | 0.0063 | 0.0069 | 0 | 0 | 0 | 13 / 17 |
| `myoFingerPoseRandom-v0` | pass | 0.014 | 0.0066 | 0.0072 | 0 | 0 | 0.0068 | 11 / 24 |
| `myoFingerReachFixed-v0` | pass | 0.0069 | 0.0064 | 0.003 | 0 | 0 | 0.00025 | 13 / 2 |
| `myoFingerReachRandom-v0` | pass | 0.018 | 0.0065 | 0.0041 | 0 | 0 | 0.0065 | 9 / 1 |
| `myoHandPoseFixed-v0` | pass | 0.0094 | 0.0069 | 0.013 | 0 | 0 | 0.0016 | 10 / 27 |
| `myoHandPoseRandom-v0` | pass | 0.011 | 0.0068 | 0.0095 | 0 | 0 | 0.092 | 10 / 17 |
| `myoHandReachFixed-v0` | pass | 0.011 | 0.0069 | 0.0096 | 0 | 0 | 0.0021 | 19 / 9 |
| `myoHandReachRandom-v0` | pass | 0.011 | 0.0069 | 0.008 | 0 | 0 | 0.0085 | 13 / 13 |
| `myoLegWalk-v0` | pass | 0.055 | 0 | 0.032 | 0 | 0 | 0.0025 | 32 / 12 |
| `myoReafHandPoseFixed-v0` | pass | 0.0078 | 0.0069 | 0.0098 | 0 | 0 | 0.0016 | 7 / 27 |
| `myoReafHandPoseRandom-v0` | pass | 0.011 | 0.0069 | 0.012 | 0 | 0 | 0.092 | 12 / 18 |
| `myoReafHandReachFixed-v0` | pass | 0.011 | 0.0069 | 0.01 | 0 | 0 | 0.0021 | 24 / 6 |
| `myoReafHandReachRandom-v0` | pass | 0.011 | 0.0067 | 0.0087 | 0 | 0 | 0.0085 | 15 / 9 |
| `myoSarcArmReachFixed-v0` | pass | 0.03 | 0.011 | 0.0056 | 0 | 0 | 0.0012 | 10 / 11 |
| `myoSarcArmReachRandom-v0` | pass | 0.019 | 0.0071 | 0.0076 | 0 | 0 | 0.11 | 13 / 15 |
| `myoSarcElbowPose1D6MExoFixed-v0` | pass | 0.016 | 0.0067 | 0.015 | 0 | 0 | 0.014 | 12 / 57 |
| `myoSarcElbowPose1D6MExoRandom-v0` | pass | 0.01 | 0.0068 | 0.01 | 0 | 0 | 0.067 | 13 / 55 |
| `myoSarcElbowPose1D6MFixed-v0` | pass | 0.011 | 0.0066 | 0.011 | 0 | 0 | 0.014 | 8 / 62 |
| `myoSarcElbowPose1D6MRandom-v0` | pass | 0.018 | 0.0065 | 0.0076 | 0 | 0 | 0.016 | 9 / 56 |
| `myoSarcFingerPoseFixed-v0` | pass | 0.0092 | 0.0066 | 0.0084 | 0 | 0 | 0 | 7 / 27 |
| `myoSarcFingerPoseRandom-v0` | pass | 0.0095 | 0.0065 | 0.0099 | 0 | 0 | 0.0068 | 11 / 28 |
| `myoSarcFingerReachFixed-v0` | pass | 0.0068 | 0.0066 | 0.0033 | 0 | 0 | 0.00025 | 8 / 5 |
| `myoSarcFingerReachRandom-v0` | pass | 0.0068 | 0.0066 | 0.0037 | 0 | 0 | 0.0065 | 12 / 1 |
| `myoSarcHandPoseFixed-v0` | pass | 0.0093 | 0.0075 | 0.012 | 0 | 0 | 0.0016 | 14 / 20 |
| `myoSarcHandPoseRandom-v0` | pass | 0.011 | 0.0069 | 0.011 | 0 | 0 | 0.092 | 10 / 23 |
| `myoSarcHandReachFixed-v0` | pass | 0.011 | 0.007 | 0.0074 | 0 | 0 | 0.0021 | 21 / 11 |
| `myoSarcHandReachRandom-v0` | pass | 0.011 | 0.0076 | 0.0071 | 0 | 0 | 0.0085 | 8 / 14 |
| `myoSarcLegWalk-v0` | pass | 0.045 | 0 | 0.033 | 0 | 0 | 0.0025 | 38 / 12 |
| `myoSarcTorsoExoPoseFixed-v0` | pass | 0.0079 | 0.0076 | 0.0078 | 0 | 0 | 0.0028 | 9 / 72 |
| `myoSarcTorsoPoseFixed-v0` | pass | 0.0075 | 0.0076 | 0.0083 | 0 | 0 | 0 | 10 / 75 |
| `myoTorsoExoPoseFixed-v0` | pass | 0.0073 | 0.0079 | 0.0073 | 0 | 0 | 0.0028 | 10 / 90 |
| `myoTorsoPoseFixed-v0` | pass | 0.0079 | 0.0076 | 0.012 | 0 | 0 | 0 | 10 / 80 |

### Effect of the version: myo-sim

| Environment | observation | state | reward | flags | divergence | resets | qpos error, step 20 |
|---|---|---|---|---|---|---|---|
| `motorFingerPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `motorFingerPoseRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.001 | 0.0e+00 |
| `motorFingerReachFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `motorFingerReachRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.0017 | 0.0e+00 |
| `myoArmReachFixed-v0` | 1.3e+03 | 2e+02 | 12 | 0 | 0 | 0 | 4.1e-03 |
| `myoArmReachRandom-v0` | 5.2e+02 | 2.3e+02 | 11 | 0 | 0 | 0.0017 | 7.5e-03 |
| `myoElbowPose1D6MExoFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0.01 | 0.0e+00 |
| `myoElbowPose1D6MExoRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.001 | 0.0e+00 |
| `myoElbowPose1D6MFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0.01 | 0.0e+00 |
| `myoElbowPose1D6MRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.0033 | 0.0e+00 |
| `myoFatiArmReachFixed-v0` | 3.1e+02 | 2.5e+02 | 18 | 0 | 0 | 8.8e-07 | 1.7e-02 |
| `myoFatiArmReachRandom-v0` | 2.7e+02 | 1.9e+02 | 10 | 0 | 0 | 0.0017 | 1.1e-02 |
| `myoFatiElbowPose1D6MExoFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0.01 | 0.0e+00 |
| `myoFatiElbowPose1D6MExoRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.001 | 0.0e+00 |
| `myoFatiElbowPose1D6MFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0.01 | 0.0e+00 |
| `myoFatiElbowPose1D6MRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.0033 | 0.0e+00 |
| `myoFatiFingerPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 8.3e-05 | 0.0e+00 |
| `myoFatiFingerPoseRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.001 | 0.0e+00 |
| `myoFatiFingerReachFixed-v0` | 0 | 0 | 0 | 0 | 0 | 8.3e-05 | 0.0e+00 |
| `myoFatiFingerReachRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.0017 | 0.0e+00 |
| `myoFatiHandPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 1.4e-06 | 0.0e+00 |
| `myoFatiHandPoseRandom-v0` | 0 | 0 | 0 | 0 | 0 | 1.1e-05 | 0.0e+00 |
| `myoFatiHandReachFixed-v0` | 0 | 0 | 0 | 0 | 0 | 1.4e-06 | 0.0e+00 |
| `myoFatiHandReachRandom-v0` | 0 | 0 | 0 | 0 | 0 | 8.3e-05 | 0.0e+00 |
| `myoFatiLegWalk-v0` | 0 | 0 | 0 | 0 | 0 | 3.5e-07 | 0.0e+00 |
| `myoFatiTorsoExoPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 4.8e-08 | 0.0e+00 |
| `myoFatiTorsoPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 4.8e-08 | 0.0e+00 |
| `myoFingerPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoFingerPoseRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.001 | 0.0e+00 |
| `myoFingerReachFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoFingerReachRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.0017 | 0.0e+00 |
| `myoHandPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoHandPoseRandom-v0` | 0 | 0 | 0 | 0 | 0 | 1.1e-05 | 0.0e+00 |
| `myoHandReachFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoHandReachRandom-v0` | 0 | 0 | 0 | 0 | 0 | 8.3e-05 | 0.0e+00 |
| `myoLegWalk-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoReafHandPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoReafHandPoseRandom-v0` | 0 | 0 | 0 | 0 | 0 | 1.1e-05 | 0.0e+00 |
| `myoReafHandReachFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoReafHandReachRandom-v0` | 0 | 0 | 0 | 0 | 0 | 8.3e-05 | 0.0e+00 |
| `myoSarcArmReachFixed-v0` | 4.5e+02 | 1.4e+02 | 5.2 | 0 | 0 | 0 | 7.4e-03 |
| `myoSarcArmReachRandom-v0` | 9e+02 | 1.9e+02 | 8.1 | 0 | 0 | 0.0017 | 2.9e-03 |
| `myoSarcElbowPose1D6MExoFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0.01 | 0.0e+00 |
| `myoSarcElbowPose1D6MExoRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.001 | 0.0e+00 |
| `myoSarcElbowPose1D6MFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0.01 | 0.0e+00 |
| `myoSarcElbowPose1D6MRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.0033 | 0.0e+00 |
| `myoSarcFingerPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoSarcFingerPoseRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.001 | 0.0e+00 |
| `myoSarcFingerReachFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoSarcFingerReachRandom-v0` | 0 | 0 | 0 | 0 | 0 | 0.0017 | 0.0e+00 |
| `myoSarcHandPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoSarcHandPoseRandom-v0` | 0 | 0 | 0 | 0 | 0 | 1.1e-05 | 0.0e+00 |
| `myoSarcHandReachFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoSarcHandReachRandom-v0` | 0 | 0 | 0 | 0 | 0 | 8.3e-05 | 0.0e+00 |
| `myoSarcLegWalk-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoSarcTorsoExoPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoSarcTorsoPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoTorsoExoPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |
| `myoTorsoPoseFixed-v0` | 0 | 0 | 0 | 0 | 0 | 0 | 0.0e+00 |

### Effect of the version: MuJoCo

| Environment | observation | state | reward | flags | divergence | resets | qpos error, step 20 |
|---|---|---|---|---|---|---|---|
| `motorFingerPoseFixed-v0` | 0 | 1.1e-11 | 1e-11 | 0 | 0 | 0 | 1.1e-15 |
| `motorFingerPoseRandom-v0` | 0 | 1.5e-11 | 1.7e-11 | 0 | 0 | 0.001 | 3.3e-16 |
| `motorFingerReachFixed-v0` | 0 | 1.1e-11 | 1.3e-11 | 0 | 0 | 0 | 3.3e-16 |
| `motorFingerReachRandom-v0` | 0 | 1.1e-11 | 1.3e-11 | 0 | 0 | 0.0017 | 3.1e-16 |
| `myoArmReachFixed-v0` | 1.3e+03 | 2e+02 | 12 | 0 | 0 | 0 | 4.1e-03 |
| `myoArmReachRandom-v0` | 5.2e+02 | 2.3e+02 | 11 | 0 | 0 | 0.0017 | 7.5e-03 |
| `myoElbowPose1D6MExoFixed-v0` | 0 | 1.4e-11 | 3.4e-11 | 0 | 0 | 0.01 | 2.2e-16 |
| `myoElbowPose1D6MExoRandom-v0` | 0 | 1.1e-11 | 1.5e-11 | 0 | 0 | 0.001 | 1.5e-15 |
| `myoElbowPose1D6MFixed-v0` | 0 | 1.9e-11 | 3.4e-11 | 0 | 0 | 0.01 | 8.9e-16 |
| `myoElbowPose1D6MRandom-v0` | 0 | 1e-11 | 2.2e-11 | 0 | 0 | 0.0033 | 2.2e-16 |
| `myoFatiArmReachFixed-v0` | 3.1e+02 | 2.5e+02 | 18 | 0 | 0 | 8.8e-07 | 1.7e-02 |
| `myoFatiArmReachRandom-v0` | 2.7e+02 | 1.9e+02 | 10 | 0 | 0 | 0.0017 | 1.1e-02 |
| `myoFatiElbowPose1D6MExoFixed-v0` | 0 | 1.9e-11 | 4.1e-11 | 0 | 0 | 0.01 | 1.6e-15 |
| `myoFatiElbowPose1D6MExoRandom-v0` | 0 | 1.5e-11 | 3.4e-11 | 0 | 0 | 0.001 | 4.7e-16 |
| `myoFatiElbowPose1D6MFixed-v0` | 0 | 2e-11 | 4.3e-11 | 0 | 0 | 0.01 | 6.7e-16 |
| `myoFatiElbowPose1D6MRandom-v0` | 0 | 1.9e-11 | 3e-11 | 0 | 0 | 0.0033 | 2.2e-16 |
| `myoFatiFingerPoseFixed-v0` | 0 | 5.9e-10 | 5.6e-10 | 0 | 0 | 8.3e-05 | 3.3e-13 |
| `myoFatiFingerPoseRandom-v0` | 0 | 2.2e-07 | 2.1e-08 | 0 | 0 | 0.001 | 1.9e-13 |
| `myoFatiFingerReachFixed-v0` | 4.6e-05 | 5.2e-10 | 9e-11 | 0 | 0 | 8.3e-05 | 5.6e-14 |
| `myoFatiFingerReachRandom-v0` | 0 | 5.1e-10 | 1.4e-10 | 0 | 0 | 0.0017 | 2.6e-11 |
| `myoFatiHandPoseFixed-v0` | 0 | 2.6e-10 | 3.1e-11 | 0 | 0 | 1.4e-06 | 1.0e-14 |
| `myoFatiHandPoseRandom-v0` | 0 | 1.4e-10 | 4.3e-11 | 0 | 0 | 1.1e-05 | 9.5e-15 |
| `myoFatiHandReachFixed-v0` | 2.2e-11 | 1.9e-10 | 2.2e-11 | 0 | 0 | 1.4e-06 | 4.4e-15 |
| `myoFatiHandReachRandom-v0` | 2.2e-11 | 2.9e-10 | 2.8e-11 | 0 | 0 | 8.3e-05 | 3.4e-15 |
| `myoFatiLegWalk-v0` | 7.3e+04 | 2.8e+03 | 6.1e+02 | 0 | 0 | 3.5e-07 | 1.3e-14 |
| `myoFatiTorsoExoPoseFixed-v0` | 0 | 5.2e-11 | 1.8e-11 | 0 | 0 | 4.8e-08 | 5.6e-16 |
| `myoFatiTorsoPoseFixed-v0` | 2.2e-11 | 4.1e-11 | 1.7e-11 | 0 | 0 | 4.8e-08 | 3.9e-16 |
| `myoFingerPoseFixed-v0` | 0 | 1.1e-09 | 4.9e-10 | 0 | 0 | 0 | 2.8e-14 |
| `myoFingerPoseRandom-v0` | 0 | 9.6e-10 | 3.8e-10 | 0 | 0 | 0.001 | 2.4e-12 |
| `myoFingerReachFixed-v0` | 0 | 1.7e-09 | 1.4e-10 | 0 | 0 | 0 | 6.6e-15 |
| `myoFingerReachRandom-v0` | 0 | 1.4e-09 | 1.1e-10 | 0 | 0 | 0.0017 | 1.1e-14 |
| `myoHandPoseFixed-v0` | 0 | 1.9e-10 | 5.5e-11 | 0 | 0 | 0 | 4.1e-15 |
| `myoHandPoseRandom-v0` | 0 | 1.2e-10 | 4e-11 | 0 | 0 | 1.1e-05 | 6.0e-15 |
| `myoHandReachFixed-v0` | 2.2e-11 | 1.3e-10 | 3.4e-11 | 0 | 0 | 0 | 7.4e-15 |
| `myoHandReachRandom-v0` | 2.2e-11 | 3.6e-10 | 5.5e-11 | 0 | 0 | 8.3e-05 | 2.7e-14 |
| `myoLegWalk-v0` | 8e+04 | 3.6e+03 | 1.2e+03 | 0 | 0 | 0 | 1.9e-14 |
| `myoReafHandPoseFixed-v0` | 0 | 1.7e-10 | 4.1e-11 | 0 | 0 | 0 | 5.8e-15 |
| `myoReafHandPoseRandom-v0` | 0 | 1.4e-10 | 4.2e-11 | 0 | 0 | 1.1e-05 | 8.0e-15 |
| `myoReafHandReachFixed-v0` | 2.2e-11 | 1.7e-10 | 4.4e-11 | 0 | 0 | 0 | 3.8e-15 |
| `myoReafHandReachRandom-v0` | 2.2e-11 | 2.6e-10 | 3.7e-11 | 0 | 0 | 8.3e-05 | 6.7e-15 |
| `myoSarcArmReachFixed-v0` | 4.5e+02 | 1.4e+02 | 5.2 | 0 | 0 | 0 | 7.4e-03 |
| `myoSarcArmReachRandom-v0` | 9.1e+02 | 1.9e+02 | 8.1 | 0 | 0 | 0.0017 | 2.9e-03 |
| `myoSarcElbowPose1D6MExoFixed-v0` | 0 | 1.2e-11 | 1.7e-11 | 0 | 0 | 0.01 | 4.4e-16 |
| `myoSarcElbowPose1D6MExoRandom-v0` | 0 | 9.2e-12 | 1.4e-11 | 0 | 0 | 0.001 | 7.8e-16 |
| `myoSarcElbowPose1D6MFixed-v0` | 0 | 1.4e-11 | 2e-11 | 0 | 0 | 0.01 | 6.7e-16 |
| `myoSarcElbowPose1D6MRandom-v0` | 0 | 1.1e-11 | 2.1e-11 | 0 | 0 | 0.0033 | 0.0e+00 |
| `myoSarcFingerPoseFixed-v0` | 0 | 2.3e-10 | 8.2e-11 | 0 | 0 | 0 | 1.8e-15 |
| `myoSarcFingerPoseRandom-v0` | 0 | 2.1e-10 | 8.6e-11 | 0 | 0 | 0.001 | 1.1e-15 |
| `myoSarcFingerReachFixed-v0` | 0 | 2.8e-10 | 5.7e-11 | 0 | 0 | 0 | 3.3e-15 |
| `myoSarcFingerReachRandom-v0` | 0 | 1.2e-10 | 3.5e-11 | 0 | 0 | 0.0017 | 2.4e-15 |
| `myoSarcHandPoseFixed-v0` | 0 | 2.1e-10 | 3.3e-11 | 0 | 0 | 0 | 2.2e-15 |
| `myoSarcHandPoseRandom-v0` | 0 | 1.3e-10 | 2.9e-11 | 0 | 0 | 1.1e-05 | 4.0e-15 |
| `myoSarcHandReachFixed-v0` | 2.2e-11 | 2.3e-10 | 3.1e-11 | 0 | 0 | 0 | 3.1e-15 |
| `myoSarcHandReachRandom-v0` | 2.2e-11 | 1.1e-10 | 3.8e-11 | 0 | 0 | 8.3e-05 | 3.0e-15 |
| `myoSarcLegWalk-v0` | 1.2e+05 | 1.7e+03 | 4.4e+02 | 0 | 0 | 0 | 1.3e-14 |
| `myoSarcTorsoExoPoseFixed-v0` | 0 | 7.1e-11 | 1.7e-11 | 0 | 0 | 0 | 6.7e-16 |
| `myoSarcTorsoPoseFixed-v0` | 0 | 5.3e-11 | 1.6e-11 | 0 | 0 | 0 | 9.0e-17 |
| `myoTorsoExoPoseFixed-v0` | 0 | 6e-11 | 1.9e-11 | 0 | 0 | 0 | 5.6e-16 |
| `myoTorsoPoseFixed-v0` | 0 | 4.3e-11 | 1.6e-11 | 0 | 0 | 0 | 4.8e-16 |

### Effect of the version: myo-sim and MuJoCo

| Environment | observation | state | reward | flags | divergence | resets | qpos error, step 20 |
|---|---|---|---|---|---|---|---|
| `motorFingerPoseFixed-v0` | 0 | 1.1e-11 | 1e-11 | 0 | 0 | 0 | 1.1e-15 |
| `motorFingerPoseRandom-v0` | 0 | 1.5e-11 | 1.7e-11 | 0 | 0 | 0.001 | 3.3e-16 |
| `motorFingerReachFixed-v0` | 0 | 1.1e-11 | 1.3e-11 | 0 | 0 | 0 | 3.3e-16 |
| `motorFingerReachRandom-v0` | 0 | 1.1e-11 | 1.3e-11 | 0 | 0 | 0.0017 | 3.1e-16 |
| `myoArmReachFixed-v0` | 0.028 | 0.015 | 0.001 | 0 | 0 | 0 | 1.4e-07 |
| `myoArmReachRandom-v0` | 0.025 | 0.016 | 0.00086 | 0 | 0 | 0.0017 | 1.5e-07 |
| `myoElbowPose1D6MExoFixed-v0` | 0 | 1.4e-11 | 3.4e-11 | 0 | 0 | 0.01 | 2.2e-16 |
| `myoElbowPose1D6MExoRandom-v0` | 0 | 1.1e-11 | 1.5e-11 | 0 | 0 | 0.001 | 1.5e-15 |
| `myoElbowPose1D6MFixed-v0` | 0 | 1.9e-11 | 3.4e-11 | 0 | 0 | 0.01 | 8.9e-16 |
| `myoElbowPose1D6MRandom-v0` | 0 | 1e-11 | 2.2e-11 | 0 | 0 | 0.0033 | 2.2e-16 |
| `myoFatiArmReachFixed-v0` | 0.016 | 0.015 | 0.00045 | 0 | 0 | 8.8e-07 | 1.0e-07 |
| `myoFatiArmReachRandom-v0` | 0.06 | 0.016 | 0.00062 | 0 | 0 | 0.0017 | 6.8e-08 |
| `myoFatiElbowPose1D6MExoFixed-v0` | 0 | 1.9e-11 | 4.1e-11 | 0 | 0 | 0.01 | 1.6e-15 |
| `myoFatiElbowPose1D6MExoRandom-v0` | 0 | 1.5e-11 | 3.4e-11 | 0 | 0 | 0.001 | 4.7e-16 |
| `myoFatiElbowPose1D6MFixed-v0` | 0 | 2e-11 | 4.3e-11 | 0 | 0 | 0.01 | 6.7e-16 |
| `myoFatiElbowPose1D6MRandom-v0` | 0 | 1.9e-11 | 3e-11 | 0 | 0 | 0.0033 | 2.2e-16 |
| `myoFatiFingerPoseFixed-v0` | 0 | 5.9e-10 | 5.6e-10 | 0 | 0 | 8.3e-05 | 3.3e-13 |
| `myoFatiFingerPoseRandom-v0` | 0 | 2.2e-07 | 2.1e-08 | 0 | 0 | 0.001 | 1.9e-13 |
| `myoFatiFingerReachFixed-v0` | 4.6e-05 | 5.2e-10 | 9e-11 | 0 | 0 | 8.3e-05 | 5.6e-14 |
| `myoFatiFingerReachRandom-v0` | 0 | 5.1e-10 | 1.4e-10 | 0 | 0 | 0.0017 | 2.6e-11 |
| `myoFatiHandPoseFixed-v0` | 0 | 2.6e-10 | 3.1e-11 | 0 | 0 | 1.4e-06 | 1.0e-14 |
| `myoFatiHandPoseRandom-v0` | 0 | 1.4e-10 | 4.3e-11 | 0 | 0 | 1.1e-05 | 9.5e-15 |
| `myoFatiHandReachFixed-v0` | 2.2e-11 | 1.9e-10 | 2.2e-11 | 0 | 0 | 1.4e-06 | 4.4e-15 |
| `myoFatiHandReachRandom-v0` | 2.2e-11 | 2.9e-10 | 2.8e-11 | 0 | 0 | 8.3e-05 | 3.4e-15 |
| `myoFatiLegWalk-v0` | 7.3e+04 | 2.8e+03 | 6.1e+02 | 0 | 0 | 3.5e-07 | 1.3e-14 |
| `myoFatiTorsoExoPoseFixed-v0` | 0 | 5.2e-11 | 1.8e-11 | 0 | 0 | 4.8e-08 | 5.6e-16 |
| `myoFatiTorsoPoseFixed-v0` | 2.2e-11 | 4.1e-11 | 1.7e-11 | 0 | 0 | 4.8e-08 | 3.9e-16 |
| `myoFingerPoseFixed-v0` | 0 | 1.1e-09 | 4.9e-10 | 0 | 0 | 0 | 2.8e-14 |
| `myoFingerPoseRandom-v0` | 0 | 9.6e-10 | 3.8e-10 | 0 | 0 | 0.001 | 2.4e-12 |
| `myoFingerReachFixed-v0` | 0 | 1.7e-09 | 1.4e-10 | 0 | 0 | 0 | 6.6e-15 |
| `myoFingerReachRandom-v0` | 0 | 1.4e-09 | 1.1e-10 | 0 | 0 | 0.0017 | 1.1e-14 |
| `myoHandPoseFixed-v0` | 0 | 1.9e-10 | 5.5e-11 | 0 | 0 | 0 | 4.1e-15 |
| `myoHandPoseRandom-v0` | 0 | 1.2e-10 | 4e-11 | 0 | 0 | 1.1e-05 | 6.0e-15 |
| `myoHandReachFixed-v0` | 2.2e-11 | 1.3e-10 | 3.4e-11 | 0 | 0 | 0 | 7.4e-15 |
| `myoHandReachRandom-v0` | 2.2e-11 | 3.6e-10 | 5.5e-11 | 0 | 0 | 8.3e-05 | 2.7e-14 |
| `myoLegWalk-v0` | 8e+04 | 3.6e+03 | 1.2e+03 | 0 | 0 | 0 | 1.9e-14 |
| `myoReafHandPoseFixed-v0` | 0 | 1.7e-10 | 4.1e-11 | 0 | 0 | 0 | 5.8e-15 |
| `myoReafHandPoseRandom-v0` | 0 | 1.4e-10 | 4.2e-11 | 0 | 0 | 1.1e-05 | 8.0e-15 |
| `myoReafHandReachFixed-v0` | 2.2e-11 | 1.7e-10 | 4.4e-11 | 0 | 0 | 0 | 3.8e-15 |
| `myoReafHandReachRandom-v0` | 2.2e-11 | 2.6e-10 | 3.7e-11 | 0 | 0 | 8.3e-05 | 6.7e-15 |
| `myoSarcArmReachFixed-v0` | 0.026 | 0.013 | 0.00064 | 0 | 0 | 0 | 1.1e-07 |
| `myoSarcArmReachRandom-v0` | 0.03 | 0.017 | 0.00057 | 0 | 0 | 0.0017 | 1.4e-07 |
| `myoSarcElbowPose1D6MExoFixed-v0` | 0 | 1.2e-11 | 1.7e-11 | 0 | 0 | 0.01 | 4.4e-16 |
| `myoSarcElbowPose1D6MExoRandom-v0` | 0 | 9.2e-12 | 1.4e-11 | 0 | 0 | 0.001 | 7.8e-16 |
| `myoSarcElbowPose1D6MFixed-v0` | 0 | 1.4e-11 | 2e-11 | 0 | 0 | 0.01 | 6.7e-16 |
| `myoSarcElbowPose1D6MRandom-v0` | 0 | 1.1e-11 | 2.1e-11 | 0 | 0 | 0.0033 | 0.0e+00 |
| `myoSarcFingerPoseFixed-v0` | 0 | 2.3e-10 | 8.2e-11 | 0 | 0 | 0 | 1.8e-15 |
| `myoSarcFingerPoseRandom-v0` | 0 | 2.1e-10 | 8.6e-11 | 0 | 0 | 0.001 | 1.1e-15 |
| `myoSarcFingerReachFixed-v0` | 0 | 2.8e-10 | 5.7e-11 | 0 | 0 | 0 | 3.3e-15 |
| `myoSarcFingerReachRandom-v0` | 0 | 1.2e-10 | 3.5e-11 | 0 | 0 | 0.0017 | 2.4e-15 |
| `myoSarcHandPoseFixed-v0` | 0 | 2.1e-10 | 3.3e-11 | 0 | 0 | 0 | 2.2e-15 |
| `myoSarcHandPoseRandom-v0` | 0 | 1.3e-10 | 2.9e-11 | 0 | 0 | 1.1e-05 | 4.0e-15 |
| `myoSarcHandReachFixed-v0` | 2.2e-11 | 2.3e-10 | 3.1e-11 | 0 | 0 | 0 | 3.1e-15 |
| `myoSarcHandReachRandom-v0` | 2.2e-11 | 1.1e-10 | 3.8e-11 | 0 | 0 | 8.3e-05 | 3.0e-15 |
| `myoSarcLegWalk-v0` | 1.2e+05 | 1.7e+03 | 4.4e+02 | 0 | 0 | 0 | 1.3e-14 |
| `myoSarcTorsoExoPoseFixed-v0` | 0 | 7.1e-11 | 1.7e-11 | 0 | 0 | 0 | 6.7e-16 |
| `myoSarcTorsoPoseFixed-v0` | 0 | 5.3e-11 | 1.6e-11 | 0 | 0 | 0 | 9.0e-17 |
| `myoTorsoExoPoseFixed-v0` | 0 | 6e-11 | 1.9e-11 | 0 | 0 | 0 | 5.6e-16 |
| `myoTorsoPoseFixed-v0` | 0 | 4.3e-11 | 1.6e-11 | 0 | 0 | 0 | 4.8e-16 |
