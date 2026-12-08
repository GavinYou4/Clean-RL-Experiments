# Here is everything I did in order:

## Fewer steps
1. Copied everything from cleanRL repo's PPO file into this repo as a standalone script 
2. Made Conda environment for dependencies
3. Ran a quick smoke test with seed 1 to make sure everything was working - only ran 2048 steps here
4. Then I ran the default PPO configuration for each of the 5 seeds and put the results in baseline-seed[].log files
    a. About this step: each run had 500,000 environment steps which is the default for CleanRL and used 4 parallel environments with 128 steps per enviornment; this gave 512 transitions per rollout
5. ChatGPT made a python script for plotting all of these 5 seeds; I ran it and saved the results in cartpole-five-seeds.png
6. I ran another experiment with seed 1 but this time lowered the number of steps in each environment - before it was 128 and I tried 64 steps. This means the policy starts learning from a batch in less time steps.
    a. About this step: everything else was the same - still 4 default environments giving 256 transitions per rollout. I set --total-timesteps to 499712 which matches the baseline's expected whole-rollout budget (500,000 divided by 512 gives quotient of 976 which is 499712 steps)
    b. Output was stored in rollout64-seed1.log
    c. RESULTS: this run took 60.60 real time seconds which is about 10 seconds slower than all the baseline ones. This makes sense because 64 steps is a shorter rollout - causing double the amount of training rounds - the 64 batch one did twice as many optimizer steps that were each done on half as much data. The time taken didn't double because the time isn't purely optimizing - the amount of steps collecting experience didn't change so the time taken only increased by 10%.
    THOUGHTS: I think that increasing batch size (say doubling it) would cause the algorithm to run faster I will test that later.
7. Next, I checked how quickly the smaller batch size reached the goal - I checked which one (out of 128 batch size and 64-size) reached an average return of 475 quicker
    a. RESULTS: the baseline seed1 reached 475 at 258,312 steps while the 64-step result was lower at 199,088 steps - in other words, the 64-step ppo got to the end quicker. This make sense because the 64-step run had more chances to learn from experience and use what it learned. After 256 steps, the policy got updated and the agent used that policy for the next 512 steps; with a 128 batch size the first update gets skipped.
    b. The tradeoff was time; as the previous result showed, the smaller batch size took 20% more seconds to complete, but reached the goal in fewer steps; I wonder how fast the 64-batch one would run if we stopped running episodes as soon as a score of 475 is reached. Before I do that, I will run it for seeds 2-5 to see if the pattern is consistent.
8. I just ran the 64-sized batche runs for seeds 2-5 to check for consistency - the results did hold. the 64-step rollouts performed consistently better - seeds 1-5 took 59,224 114,904 111,896 81,524 186,892 less steps in the 64-step runs than in the 128-step ones respectively. In other words, they consistently reached an average return of 475 quicker. At the same time, they all took consistently longer - taking 60.60, 56.85, 59.35, 56.49, 72.59 real seconds respectively which were all higher than the 128-step runs.
9. I then tried several other batch sizes and graphed them. As expected, the 32-sized rollouts performed the best (got to 475 average fastest) while the 512 ones performed the worst (slowest to get there). However, also as expected, the 32-sized rollouts took the longest itme and the 512-sized ones were the quickest in terms of compute time.
10. Now, I'm moving on to DQN - I just copy pasted the CleanRL's dqn repository and ran a quick smoke test to see if it works and it did so I will move onto running it with 499712 steps like before and evaluating how that performed.
11. Ran the full 499712 steps with DQN - found that they ran quicker than the ppo ones - they averaged about 46 seconds to complete but they each took around 270,000 steps to reach a 100-episode mean that was greater than 475. So PPO got to the 475 average quicker on 4 out of the 5 seeds.
12. I graphed the DQN results against the PPO results. From what I see, PPO did better (baseline); probably have to change some hyperparameters for the DQN to be better
13. Just spent some time outside of experiments and wrote comments on the ppo file since before I didn't really understand what was happening in there now I have a slightly better idea
14. Now, I ran the DQN algorithm with --exploration-fraction 0.25 (before it was 0.5 as default). Now it is exploring less and the hypothesis is that it will reach higher returns sooner but the trade off is that it could hurt learning.
    a. RESULTS: they each ran in about 51 seconds, slightly longer than the baseline DQN ones, but same as the baseilne PPO ones. In terms of how quickly they reached an average return of 475, the ones with lower exploration did get there quicker:
    

    | Seed | DQN baseline | Explore 0.25 | Steps saved |
    | --- | ---: | ---: | ---: |
    | 1 | 273,053 | 283,804 | -10,751 |
    | 2 | 262,720 | 233,648 | +29,072 |
    | 3 | 283,342 | 187,769 | +95,573 |
    | 4 | 292,859 | 203,057 | +89,802 |
    | 5 | 263,651 | 214,587 | +49,064 |


    Not only did it get to the goal faster than the DQN, it also get there in less steps than the baseline PPO ones (but still not quite as good ast he 64-step PPO ones). Next I am going to play more with PPO and the other hyperparameters.
15. I edited the learning rate of the PPO from 0.00025 to 0.0005 which is now double the old learning rate - the hypothesis is that it should get there quicker since it's learning faster, I feel like more significant annealing could counteract any negative stuff that comes with this overcorrection
    a. RESULTS: it was indeed much better, they reached an average of 475 in around 180k steps for most of them which is significantly better than the baseline results AND it did this quickly - while decreasing batch size increased the compile time, this one didn't, averaging a time of only about 40 seconds.

| Seed | Baseline steps | Tuned steps | Steps saved | Tuned final mean |
| --- | ---: | ---: | ---: | ---: |
| 1 | 258,312 | 132,664 | +125,648 | 493.92 |
| 2 | 258,932 | 260,680 | -1,748 | 471.82 |
| 3 | 282,820 | 160,580 | +122,240 | 496.53 |
| 4 | 290,036 | 236,380 | +53,656 | 491.13 |
| 5 | 346,196 | 165,016 | +181,180 | 479.14 |
16. For my last experiment with this, I updated the epoch size to 8 (with still 0.0005 learning rate) instead of 4 - so the PPO passes through the experience 8 times now. The results were not consistent at all - 3 seeds saved around 100k steps each but the other two took around 100k steps more; my guess is that if the experience has a bad signal than over training it on twice the amount of run throughs is bad. Here's the results:

| Seed | 4 epochs | 8 epochs | Steps saved |
| --- | ---: | ---: | ---: |
| 1 | 132,664 | 265,392 | -132,728 |
| 2 | 260,680 | 135,432 | +125,248 |
| 3 | 160,580 | 118,584 | +41,996 |
| 4 | 236,380 | 163,260 | +73,120 |
| 5 | 165,016 | 243,248 | -78,232 |


## Running it faster
1. I made a new file - faster_ppo.py for making it faster
2. First, I added some code to profile where most of the time was being spent. The results were as follows:

| Category | Time (s) | Percentage |
|---|---:|---:|
| Policy inference | 14.997 | 41.29% |
| Environment stepping | 5.701 | 15.70% |
| PPO optimization | 8.963 | 24.68% |
| Other | 6.659 | 18.33% |
| **Total** | **36.321** | **100.00%** |
    So: most time was being spent on policy inference and PPO optimization I will focus onthings that can shorten those. Also The time to beat right now is 36.55 seconds.
3. First thing I tried was decreasing the amount of threads - originally, my pytorch was running on 6 cpu threads which isn't really necessary when we're dealing with really small actor and critic neural networks (like only 2x64 neurons each). Having multiple threads requires the CPU to distribute work and coordinate memory access - that's why for smaller one's it might be better to go in and change it to 1 thread.
    a. The results: the real time spent didnt change but the total CPU time decreased by about 80% (from 167.06s to 33.13s). This means we were able to train PPO in the same amount of time while using significantly fewer CPU resources.

| Metric | 6 Threads | 1 Thread |
|---|---:|---:|
| Wall-clock time | 28.36s | 28.37s |
| User CPU time | 140.48s | 28.45s |
| System CPU time | 26.58s | 4.68s |
| Total CPU time | 167.06s | 33.13s |
4. I noticed that on each rollout collection step, PPO calculates the entropy of the action distribution but just disposes it without even using it. This makes about 124,928 useless calculations. So I modified the get action and value function to only calculate the entropy during PPO optimization.

| Metric | Before | After |
|---|---:|---:|
| Wall-clock time | 28.37s | 26.78s |
| Total CPU time | 33.13s | 31.47s |

This resulted in a 5.60% reduction in training time without
modifying the learning algorithm.

5. Since CartPole only has two possible actions, I replaced the general-purpose Categorical sampling during rollout collection with simpler binary sampling using sigmoid. This preserves the same mathematical action distribution while reducing the number of operations needed.

| Metric | Before | After |
|---|---:|---:|
| Wall-clock time | 26.78s | 21.58s |
| Total CPU time | 31.47s | 26.57s |

This reduced runtime by 19.42%

Basically, when there are only two possible actions, softmax can be simplified into a sigmoid
So before, we sampled an action from the softmax probability distribution
But this time, we just use sigmoid probability instead of calculating softmax.
This makes PPO faster since there's no distribution object this time, it uses random number comparison instead of general purpose categorical sampling. Note this only works because it's specialized for two actions.

6. I originally hypothesized that moving this onto my gpu (macbook silicon) would make it run faster. But because the neural networks were so small, the GPU kernel dispatch and GPU-GPU synchronization probably brought move overhead than the GPU acceleration saved. Testing showed that the GPU implementation was about 13x slower: 

| Device | Runtime | Final SPS |
|---|---:|---:|
| CPU (optimized) | 21.58s | 24,061 |
| GPU (MPS) | 275.53s | 1,819 |

The GPU implementation was approximately 12.77x slower.

So I will return to CPU and try the JAX and end-to-end compilation stuff

7. I switched to JAX by using PureJaxRL's PPO implementation. From what I understand so far, JAX (as opposed to pytorch) lets us compile the entire training pipeline (environment stepping, inference, GAE, optimization), reducing load on Python and lets compiler fuse operations. The results were:

| Metric | Result |
|---|---:|
| Compilation time | 0.783s |
| Training execution time | 4.750s |
| Total wall-clock time | 7.86s |
| Total transitions | 499,712 |

And comparing that to our original ppo file: 

| Implementation | Runtime | Speedup |
|---|---:|---:|
| Original PyTorch PPO | 28.36s | 1.00x |
| End-to-end compiled JAX PPO | 7.86s | 3.61x |

So: Just by switching to JAX, we got a 3x faster runtime. Also, this was entirely done on cpu (not mps or cuda).
