## Here is everything I did in order:

1. Copied everything from cleanRL repo's PPO file into this repo as a standalone script 
2. Made Conda environment for dependencies
3. Ran a quick smoke test with seed 1 to make sure everything was working - only ran 2048 steps here
4. Then I ran the default PPO configuration for each of the 5 seeds and put the results in baseline-seed[].log files
    a. About this step: each run had 500,000 environment steps which is the default for CleanRL and used 4 parallel environments with 128 steps per enviornment; this gave 512 transitions per rollout
5. ChatGPT made a python script for plotting all of these 5 seeds; I ran it and saved the results in cartpole-five-seeds.png
6. I ran another experiment with seed 1 but this time lowered the number of steps in each environment - before it was 128 and I tried 64 steps. This means the policy starts learning from a batch in less time steps.
    a. About this step: everything else was the same - still 4 default environments giving 256 transitions per rollout. I set --total-timesteps to 499712 which matches the baseline's expected whole-rollout budget (500,000 divided by 512 gives quotient of 976 which is about 499712 steps)
    b. Output was stored in rollout64-seed1.log
    c. RESULTS: this run took 60.60 real time seconds which is about 10 seconds slower than all the baseline ones. This makes sense because 64 steps is a shorter rollout - causing double the amount of training rounds - the 64 batch one did twice as many optimizer steps that were each done on half as much data. The time taken didn't double because the time isn't purely optimizing - the amount of steps collecting experience didn't change so the time taken only increased by 10%.
    # THOUGHTS RIGHT NOW
    I think that increasing batch size (say doubling it) would cause the algorithm to run faster I will test that later.
