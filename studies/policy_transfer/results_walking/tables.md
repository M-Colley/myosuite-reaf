## Transfer between the packages (primary)

| Task | From | To | Success from | Success to | Gap [90 % CI] | Verdict |
|---|---|---|---:|---:|---:|---|
| `myoLegWalk-v0` | reaf | MyoSuite | 0.798 | 0.799 | +0.001 [-0.005, +0.008] | transfers |
| `myoLegWalk-v0` | MyoSuite | reaf | 0.774 | 0.774 | +0.000 [-0.009, +0.009] | transfers |

## Causes: environment code (reaf to MyoSuite, MuJoCo 4) and MuJoCo version

| Task | From | To | Success from | Success to | Gap [90 % CI] | Verdict |
|---|---|---|---:|---:|---:|---|
| `myoLegWalk-v0` | reaf | MyoSuite, MuJoCo 4 | 0.798 | 0.805 | +0.007 [-0.009, +0.023] | transfers |
| `myoLegWalk-v0` | MyoSuite, MuJoCo 4 | MyoSuite | 0.805 | 0.799 | -0.005 [-0.016, +0.006] | transfers |
| `myoLegWalk-v0` | reaf | MyoSuite, MuJoCo 4 | 0.774 | 0.775 | +0.001 [-0.019, +0.020] | transfers |
| `myoLegWalk-v0` | MyoSuite, MuJoCo 4 | MyoSuite | 0.775 | 0.774 | -0.001 [-0.014, +0.012] | transfers |

## Means per evaluator

```
                                       return                          success                    
evaluator                            myosuite myosuite_mj4       reaf myosuite myosuite_mj4   reaf
task          trained_in stage                                                                    
myoLegWalk-v0 myosuite   final      19651.756    19653.189  19655.478    0.774        0.775  0.774
                         untrained    201.054      201.054    201.054    0.000        0.000  0.000
              reaf       final      18320.233    18309.291  18322.733    0.799        0.805  0.798
                         untrained    201.054      201.054    201.054    0.000        0.000  0.000
```

## Return in the training simulator on the GPU, and training time

```
                          gpu_return  train_seconds
task          trained_in                           
myoLegWalk-v0 myosuite       19713.0         7699.7
              reaf           18086.8         4344.5
```
