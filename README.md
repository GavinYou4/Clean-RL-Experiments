# Here is everything I did in order:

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
    ### THOUGHTS RIGHT NOW
    I think that increasing batch size (say doubling it) would cause the algorithm to run faster I will test that later.
7. Next, I checked how quickly the smaller batch size reached the goal - I checked which one (out of 128 batch size and 64-size) reached an average return of 475 quicker
    a. RESULTS: the baseline seed1 reached 475 at 258,312 steps while the 64-step result was lower at 199,088 steps - in other words, the 64-step ppo got to the end quicker. This make sense because the 64-step run had more chances to learn from experience and use what it learned. After 256 steps, the policy got updated and the agent used that policy for the next 512 steps; with a 128 batch size the first update gets skipped.
    b. The tradeoff was time; as the previous result showed, the smaller batch size took 20% more seconds to complete, but reached the goal in fewer steps; I wonder how fast the 64-batch one would run if we stopped running episodes as soon as a score of 475 is reached. Before I do that, I will run it for seeds 2-5 to see if the pattern is consistent.
8. I just ran the 64-sized batche runs for seeds 2-5 to check for consistency - the results did hold. the 64-step rollouts performed consistently better - seeds 1-5 took 59,224 114,904 111,896 81,524 186,892 less steps in the 64-step runs than in the 128-step ones respectively. In other words, they consistently reached an average return of 475 quicker. At the same time, they all took consistently longer - taking 60.60, 56.85, 59.35, 56.49, 72.59 real seconds respectively which were all higher than the 128-step runs.
9. I then tried several other batch sizes and graphed them. As expected, the 32-sized rollouts performed the best (got to 475 average fastest) while the 512 ones performed the worst (slowest to get there). However, also as expected, the 32-sized rollouts took the longest itme and the 512-sized ones were the quickest in terms of compute time.
