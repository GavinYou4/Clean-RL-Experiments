# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy
import os
import random # random number generator
import time # used measuring speed of training

# lets us organize configuration parameters into a class
from dataclasses import dataclass

# provides the environment - handles states actions rewards and episode endings
import gymnasium as gym
# for numerical operations on arrays and matrices
import numpy as np
# provides tensors automatic differntiation and tools for NNs
import torch
# neural network compenents such as linear layers and activation functions
import torch.nn as nn
# optimiztion algorithms like Adam
import torch.optim as optim
# lets us use command line arguments to set configuration parameters
import tyro
# probability distribution over discrete actions - there's only two for CartPole
from torch.distributions.categorical import Categorical
# Records stats and metrics for visualization in TensorBoard
from torch.utils.tensorboard import SummaryWriter



@dataclass
class Args:
    # just naming the document after this python file and removing the .py extension
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""

    # Determines the random seed to replicate randomness in future tests
    # Randomness affects initialization of neural network weights, environment randomness, and action selection randomness
    seed: int = 1
    """seed of the experiment"""

    # Tries to make certain GPU operations deterministic, which can help with reproducibility but may reduce performance
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""

    # whether to use a NVDIA GPU through CUDA, if available - if it's not available it'll just use CPU
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""

    # whether to track this experiment with Weights and Biases, a tool for experiment tracking and visualization
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""

    # not important
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    # Algorithm specific arguments
    # The gymnasium environment to use - CartPole is a simple environment where the agent must balance a pole on a cart
    env_id: str = "CartPole-v1"
    """the id of the environment"""

    # defualt amount of global transitions we want to collect across all environments
    total_timesteps: int = 500000
    """total timesteps of the experiments"""

    # controls how large each neural network update is
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""

    # controls how many parallel environments we run at once - more environments means more data per update, but also more memory usage
    # each one uses the same actor and critic networks but the agent collects experience from four separate games
    num_envs: int = 4
    """the number of parallel game environments"""

    # controls how many steps we run in each environment before updating the neural networks - we experimented with this before
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""

    # Whether to anneal the learning rate over time - this can help with convergence and stability of training
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""

    # discount factor for future rewards - how much we care about future rewards compared to immediate rewards
    gamma: float = 0.99
    """the discount factor gamma"""

    # controls how much we care about future advantages compared to immediate advantages, used in the Generalized Advantage Estimation algorithm
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""

    # controls how many mini-batches we split our batch into for each update - more mini-batches means more updates per batch, but also more computation
    num_minibatches: int = 4
    """the number of mini-batches"""

    # number of complete passes through the collected rollout before collecting new experience
    # ppo lets us reuse recently collected experience, PPO is more sample-efficient
    update_epochs: int = 4
    """the K epochs to update the policy"""

    # true means to normalize advantage estimates within each minibatch
    norm_adv: bool = True
    """Toggles advantages normalization"""

    # clipping parameter - represented by epsilon 0.2 means a range of 0.8-1.2
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""

    # whether or not to use a clipped loss for the value function
    # discourages very large changes in the critic's predictions
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""

    # how much we care about the entropy of the policy - higher entropy means more exploration, lower entropy means more exploitation
    ent_coef: float = 0.01
    """coefficient of the entropy"""

    # how much we care about the value function loss - higher means we care more about the critic's predictions, lower means we care more about the actor's predictions
    vf_coef: float = 0.5
    """coefficient of the value function"""

    # maximum allowed combined gradient norm - if the gradient norm exceeds this value, it will be scaled down to this value
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    #  optimal threshold for KL divergence 
    # If a threshold is provided, PPO will stop performing additional optimization epochs when the change is too large
    target_kl: float = None
    """the target KL divergence threshold"""

    # to be filled in runtime

    # Total amount of transitions in one rollout
    # num_envs * num_steps = batch_size
    batch_size: int = 0
    """the batch size (computed in runtime)"""

    # number of transitions in each minibatch
    # batch_size // num_minibatches = minibatch_size
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def make_env(env_id, idx, capture_video, run_name):
    # Function that delays an operation until its called - this is useful for creating multiple environments in parallel
    def thunk():
        # only record the first environmnet, all 4 is unnecessary and takes up a lot of space
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            # just create the environment without recording video
            # Use the environment ID from above 
            env = gym.make(env_id)
        # wrapper adds functionality around existing environment
        # This wrapper records episode statistics like total reward and length of the episode, which can be useful for monitoring training progress
        env = gym.wrappers.RecordEpisodeStatistics(env)
        return env
    # return the environment creation function
    return thunk


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    # gives weight matrix an orthogonal structure scaled by std
    # This is to maintain useful signal and gradient magnitudes throughout the network, which can help with convergence and stability of training
    torch.nn.init.orthogonal_(layer.weight, std)
    # Initialize the bias vector to 0 which is common practice
    torch.nn.init.constant_(layer.bias, bias_const)
    # return the initialized layer so we can use this function to initialize layers in our neural network
    return layer



# PPO is actor-critic so there's two neural networks
# ACTOR determines probability of taking each action in a state
# CRITIC predicts the expected discounted future return from a state
# actor learns which actions are good and critic determines how good the action actually was
# Both neural networs get the same state observation as input and output different things
class Agent(nn.Module):
    def __init__(self, envs):
        # initialize parent pyTorch module - this is necessary for the neural network/gradients to work properly
        super().__init__()

        # Critic network
        # V_pi(s) = E_pi[G_t | S_t = s]
        # Give it a state, it predicts the expected discounted future return from that state with current policy
        # For cartpole: give it 4 observations -> 64 neurons -> 64 neurons -> 1 output (expected discounted future return)
        self.critic = nn.Sequential(
            # First fully connected layer envs.single_observation_space.shape is a tuple of the shape of the observation space
            #np.array converts it to a numpy array, .prod() multiplies all the dimensions together to get the total number of input features
            # Input: 4 state features, Output: 64 neurons, Activation: Tanh
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
            nn.Tanh(),
            # Second fully connected layer: 64 neurons -> 64 neurons, Activation: Tanh
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            # Third fully connected layer: 64 neurons -> 1 output, Activation: Linear (no activation)
            # Produces one scalar value prediction per state
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        # Actor network
        # pi_theta(a|s)
        # Give it a state, it predicts the probability of taking each action in that state with current policy
        # For cartpole: give it 4 observations -> 64 neurons -> 64 neurons -> 2 logits (one for each action)
        # logits are unnormalized log probabilities, we can convert them to probabilities with a softmax function
        self.actor = nn.Sequential(
            # Convert four state features into 64 neurons, Activation: Tanh
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
            nn.Tanh(),
            # Convert 64 neurons into 64 neurons, Activation: Tanh
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            # Convert 64 neurons into number of actions, Activation: Linear (no activation)
            # Produces one logit per action
            layer_init(nn.Linear(64, envs.single_action_space.n), std=0.01),
        )

    # Get the value of a state
    def get_value(self, x):
        # x is one or more state observations
        # pass x through the critic network to get the predicted value of each state
        # example: give it x: [4x4] which is 4 state observations with 4 features each
        # it will output [4x1] which is 4 predicted values, one for each environment
        return self.critic(x)


    # Get action, log probability, entropy, and value of a state
    def get_action_and_value(self, x, action=None):
        # pas the observation through the actor network
        # You get logits which ocontain raw scores for each possible action (2 for cartpole)
        logits = self.actor(x)
        # Make a categorial probability distribution from the logits
        # Pytorch normalizes hem with a softmax function
        probs = Categorical(logits=logits)
        # if no action was provided, then sample one from the probability distribution
        # during optimization, an action is provided because we want to calculate the log probability of the action that was actually taken
        if action is None:
            action = probs.sample()
        # Return: the selected action for each state shape [K]
        # the natrual log of the probability of the selected action [K]
        # the entropy of the action distribution - higher means more uncertainty and mor exploration [K]
        # the predicted value of each state - the critic's estimate of the state value V(s) [K, 1]
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)

# Training program

if __name__ == "__main__":
    # read default hyperparameters from Args class and override them with command line arguments
    args = tyro.cli(Args)
    # calculate batch size minibatch size and number of iterations based on the hyperparameters
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    # make a unique name for this run based on the environment, experiment name, seed, and current time
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    # experiment tracking, imma ignore this for now
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    # create tensorboard writer that stores logs
    writer = SummaryWriter(f"runs/{run_name}")
    # record hyperparameters in tensorboard
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # Random seeding and computational devic

    # TRY NOT TO MODIFY: seeding
    # setting the seed for python's built-in random number generator
    random.seed(args.seed)
    # setting the seed for numpys random number generator -> affects minibatch sampling and environment randomness
    np.random.seed(args.seed)
    # setting the seed for pytorch's random number generator -> affects weight initialization and action selection sampling
    torch.manual_seed(args.seed)
    # don't really understand this tbh
    torch.backends.cudnn.deterministic = args.torch_deterministic

    # select the device to run the neural network on - if a GPU is available and the user wants to use it, then use it, otherwise use CPU
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # Creating the vector environment
    # Make many independent environments
    # syncvectorenv lets us advance all 4 environments with one step() call
    # but it still runs then synchronously, even though the interactions are batched
    # each environment has its own state, rewards and episode progress but share the same actor and critic networks


    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, i, args.capture_video, run_name) for i in range(args.num_envs)],
    )

    # verify the environment has a discrete action space, not continuous
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    # create the actor-critic agent and move the two networks to the selected device (GPU or CPU)
    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # Storage setup
    # Make sure tensors can store all information for the PPO updates
    # each tensor has 2 dimensions: 0: timestep within the rollout (up to num_steps), 1: environment index (up to num_envs)
    # storage is reused for each new rollout
    # ALGO Logic: Storage setup

    # Store observations for every timestep and environment, shape: [num_steps, num_envs, obs_dim]
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    # store actions selected by the actor shape: [num_steps, num_envs]
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    # Store the log probabilities of the selected actions shape: [num_steps, num_envs]
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    # Store the rewards received from the environment shape: [num_steps, num_envs]
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    # Store the episode boundary indicators dones[t] indicates if the transition 
    # right before the observation at index t ended the episode shape: [num_steps, num_envs]
    # so dones[t+1] tells us if the action taken at timestep t ended the episode
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    # Store the critic's estimated value of each observation at the time the experience was collected
    # shape: [num_steps, num_envs]
    # will be used to calculate TD errors estimate advantages and perform value function clipping
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # resetting the environments 
    # TRY NOT TO MODIFY: start the game
    # count total amount of individual environment transitions across all environments since training started
    global_step = 0
    # record the time when training started so we can calculate the speed of training in steps per second
    start_time = time.time()
    # reset all environments to their initial states
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    #outer training loop
    #   Each iteration performs one complete PPO training cycle:
    #
    #   1. Collect experience using the current policy.
    #   2. Calculate advantages using GAE.
    #   3. Calculate value function training targets.
    #   4. Optimize the actor and critic using the collected data.
    #   5. Record statistics.
    #   6. Repeat using the updated policy.
    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            # calculate the fraction of the original learning rate that should still be used
            # near the end frac should approach 0
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            # scale the original learning rate by this fraction
            lrnow = frac * args.learning_rate
            # update adam's current learning rate to this new value
            optimizer.param_groups[0]["lr"] = lrnow

        # collecting experience, not updating the neural networks yet
        # policy interats with the environments and colelcts experience we will learn from
        # runs 128 times by default (or whatever num steps is set to)
        # each iteration advances all 4 environments for total of 512 transitions
        for step in range(0, args.num_steps):
            # each environment contributes one transition
            global_step += args.num_envs
            # store observations that the agent will use to select actions
            obs[step] = next_obs
            # store whether each environment's previous transition ended an episode
            dones[step] = next_done

            # sample actions from current policy

            # ALGO LOGIC: action logic

            # disables gradient tracking - we're only collecting experience, not training yet
            # so don't need to remember every NN operation for backpropogation
            with torch.no_grad():
                # pass current states through the agent
                # actor samples one action per environment, critic predicts one value per environment
                # omit entropy with _ because it is recalculated during optimization
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                # remove the final size-1 dimension so something [4, 1] becomes [4]
                # so it fits in the values storage tensor
                values[step] = value.flatten()

            # store the selected action A_t and the log probability of that action log pi(A_t|S_t) for each environment
            actions[step] = action
            logprobs[step] = logprob

            # executing actions in the enviornment

            # TRY NOT TO MODIFY: execute the game and log data.

            # move action tensor to the cpu and convert it to a numpy array so the environment can understand it
            # then env.step returns:
            # next_obs:
            #   The new observations after executing the actions.
            #   Shape: [4, 4]
            #
            # reward:
            #   Immediate rewards received from each environment.
            #   Shape: [4]
            #
            # terminations:
            #   Whether each episode ended naturally.
            #   Example: the CartPole pole fell too far.
            #   Shape: [4]
            #
            # truncations:
            #   Whether each episode ended because of an
            #   external limit, such as the 500-step time limit.
            #   Shape: [4]
            #
            # infos:
            #   Additional environment information, including
            #   episode statistics when available.
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            # mark an episode as done if it ended naturally or was truncated due to a time limit
            # this implementation treats truncation and termination as the same
            next_done = np.logical_or(terminations, truncations)
            # convert rewards into a pytorch tensor 
            # view (-1) make sure the rewards have shape [4]
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            # convert new observations and done flags into pytorch tensors
            # one flags become numerical values - true is 1 false is 0
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            #record completed episodes
            # final_info contains info about environments that just finished episodes
            if "final_info" in infos:
                # inspect each environment's final information
                for info in infos["final_info"]:
                    # only continue if valid episode stats are there
                    if info and "episode" in info:
                        # print global timestep and the total undiscounted reward
                        print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                        # record the cumulative episode reward and the amount of timesteps contained in the completed episode
                        writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                        writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)

        # bootstrap value if not done

        # calculating advantages using GAE
        # A(s,a) = Q(s,a) - V(s)
        # essentially how much better or worse taking an action was compared to what the critic expected from that state
        # positive advantage means we want to increase the probability of taking that action, negative means decrease it

        # disable gradient tracking because we want the advantages and target returns to stay constant during optimization
        with torch.no_grad():
            # get the critic's predicted value of the state AFTER the last transition in each environment
            # we need this because a rollout can end before the actual episode ends, so we bootstrap
            # reshape from [num_envs, 1] to [1, num_envs]
            next_value = agent.get_value(next_obs).reshape(1, -1)

            # create a tensor to store the advantage of every action taken during the rollout
            # same shape as rewards: [num_steps, num_envs]
            advantages = torch.zeros_like(rewards).to(device)

            # stores the advantage calculated at the next timestep A_(t+1)
            # initially 0 because there are no more TD errors beyond the rollout
            lastgaelam = 0

            # go backwards through the rollout because the advantage at timestep t depends on the advantage at t+1
            for t in reversed(range(args.num_steps)):
                # if we're at the last timestep of the rollout, we don't have values[t+1] stored
                if t == args.num_steps - 1:
                    # 1 if the episode is still going, 0 if it ended
                    # this makes sure we don't include future values or advantages from a different episode
                    nextnonterminal = 1.0 - next_done
                    # use the value we bootstrapped earlier
                    nextvalues = next_value
                else:
                    # remember dones[t+1] tells us if the action taken at timestep t ended the episode
                    nextnonterminal = 1.0 - dones[t + 1]
                    # use the critic's predicted value of the next state that we stored during the rollout
                    nextvalues = values[t + 1]

                # calculate the TD error
                # delta_t = R_(t+1) + gamma * V(S_(t+1)) - V(S_t)
                # essentially the difference between what the critic expected and what we now expect after observing the reward and next state
                # if the episode ended, nextnonterminal is 0 so we don't bootstrap
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]

                # GAE: A_t = delta_t + gamma * lambda * delta_(t+1) + (gamma * lambda)^2 * delta_(t+2) + ...
                # we can rewrite this recursively as A_t = delta_t + gamma * lambda * A_(t+1)
                # gamma discounts future TD errors and lambda controls how much we rely on them
                # higher lambda means we rely more on observed experience, lower lambda means we rely more on the critic
                # nextnonterminal makes sure advantages don't carry over between episodes
                # store the advantage for timestep t and update lastgaelam so we can use it in the next backwards iteration
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam

            # since A(s,a) = Q(s,a) - V(s), we can rearrange to get Q(s,a) = A(s,a) + V(s)
            # use this to construct the estimated returns that the critic will be trained to predict
            # these aren't necessarily actual Monte Carlo returns since we're using bootstrapping and GAE
            # shape: [num_steps, num_envs]
            returns = advantages + values

        # flatten the batch
        # previously we organized everything by timestep and environment because we needed the order to calculate GAE
        # now we can treat each transition as an individual training example
        # combine the timestep and environment dimensions into one dimension of size batch_size
        # by default: 128 * 4 = 512 transitions

        # observations: [128, 4, 4] -> [512, 4], still keep the 4 features of each observation
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        # everything else goes from [128, 4] -> [512], one scalar per transition
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        # now we're actually training the actor and critic using the experience we collected
        # actor: learn to take actions with higher advantages
        # critic: get better at predicting the expected discounted future return from a state

        # make an array of indices for all transitions in the batch (0 to 511 by default)
        # easier to shuffle indices than to shuffle all the tensors individually
        b_inds = np.arange(args.batch_size)

        # stores the fraction of probability ratios outside the clipping range for each minibatch
        # useful for seeing how much the policy is changing during optimization
        clipfracs = []

        # go through the same batch of experience multiple times before collecting new experience
        # by default 4 epochs with 4 minibatches each = 16 NN updates per rollout
        # the actor and critic change throughout these updates but the collected experience stays the same
        for epoch in range(args.update_epochs):
            # shuffle the indices so we get different groups of transitions in each minibatch every epoch
            np.random.shuffle(b_inds)

            # go through each minibatch - by default start is 0, 128, 256, 384
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                # get the indices of the transitions in this minibatch
                # shape: [minibatch_size]
                mb_inds = b_inds[start:end]

                # pass the original observations AND actions through the updated actor and critic
                # we're NOT sampling new actions, we're seeing how the current policy evaluates the actions we took earlier
                # .long() converts the actions to integers because we're dealing with discrete actions
                # newlogprob: log probability of taking the original action under the current policy [128]
                # entropy: entropy of the current action distribution for each state [128]
                # newvalue: current critic's predicted value of each state [128, 1]
                # this time we're tracking gradients because we're actually training the networks
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])

                # calculating the probability ratio used in PPO
                # r_t(theta) = pi_theta(A_t|S_t) / pi_old(A_t|S_t)
                # essentially how much more or less likely the current policy is to take the same action compared to the old policy
                # similar concept to importance sampling since we're learning from experience collected under an older policy
                # log(a/b) = log(a) - log(b)
                logratio = newlogprob - b_logprobs[mb_inds]

                # exponentiate the log ratio to get the actual probability ratio
                # ratio = 1 means the probability hasn't changed
                # ratio > 1 means the action is more likely under the current policy
                # ratio < 1 means the action is less likely under the current policy
                # example: old probability = 0.4, new probability = 0.6 -> ratio = 1.5
                # shape: [minibatch_size]
                ratio = logratio.exp()

                # calculating metrics to see how much the policy has changed
                # don't need gradients for these because they're not directly part of the loss
                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html

                    # KL divergence measures the difference between two probability distributions
                    # in this case we're estimating how different the old and new policies are
                    # KL(pi_old || pi_new) = E[log(pi_old / pi_new)]
                    old_approx_kl = (-logratio).mean()

                    # another way of estimating the same KL divergence, but this one is always nonnegative (ignoring numerical errors)
                    # used later to determine whether we should stop optimization early
                    approx_kl = ((ratio - 1) - logratio).mean()

                    # calculate the fraction of ratios that are outside the clipping range (0.8-1.2 by default)
                    # abs(ratio - 1) > clip_coef gives us true/false for each ratio
                    # convert to 1s and 0s and take the mean to get the fraction
                    # .item() converts the scalar tensor into a regular python number
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                # get the advantages we calculated earlier for the transitions in this minibatch
                # shape: [minibatch_size]
                mb_advantages = b_advantages[mb_inds]

                # normalize the advantages so they have a mean of 0 and approximately a standard deviation of 1
                # helps keep the magnitude of policy updates consistent even if the advantages are really large or small
                # 1e-8 is just there to prevent division by 0
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss (training the ACTOR)
                # PPO objective: E[min(ratio * A, clip(ratio, 1-epsilon, 1+epsilon) * A)]
                # we want to maximize this objective but the optimizer minimizes loss, so we negate everything

                # regular unclipped objective, multiplied by -1
                # positive advantage -> increasing the ratio decreases the loss
                # negative advantage -> decreasing the ratio decreases the loss
                pg_loss1 = -mb_advantages * ratio

                # same thing but clip the ratio to be within 0.8-1.2 (with default epsilon of 0.2)
                # this is the alternative objective that we compare with the original one
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)

                # take the maximum of the two losses since max(-a, -b) = -min(a, b)
                # essentially we're taking the more conservative of the two objectives
                # if the advantage is positive, there's no additional benefit to increasing the ratio beyond 1.2
                # if the advantage is negative, there's no additional benefit to decreasing the ratio below 0.8
                # BUT if the policy changes in the wrong direction we still penalize it normally
                # clipping doesn't actually prevent ratios from going outside 0.8-1.2, it just removes the incentive to go further in the beneficial direction
                # take the mean of all the losses in the minibatch to get one scalar policy loss
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss (training the CRITIC)
                # unlike the actor, we're just trying to get the critic's predicted values closer to the estimated returns we calculated earlier
                # reshape newvalue from [128, 1] to [128] so it matches the shape of the returns
                newvalue = newvalue.view(-1)

                # if we want to clip the value function loss as well
                if args.clip_vloss:
                    # calculate the squared error between the current critic's prediction and the estimated return
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2

                    # calculate how much the critic's prediction has changed compared to its original prediction during the rollout
                    # clip that difference to be within -0.2 and +0.2, then add it back to the original value
                    # example: old value = 10, new value = 12 -> clipped value = 10.2
                    # unlike policy clipping this is an absolute difference, not a ratio
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )

                    # calculate the squared error again but with the clipped value prediction
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2

                    # take whichever loss is larger for each transition
                    # same general idea as policy clipping - discourages overly large changes in the critic's predictions
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)

                    # take the mean across the minibatch and multiply by 0.5
                    # the 0.5 is just to cancel out the 2 when we differentiate the squared error
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    # if we're not clipping the value loss, just use half the mean squared error
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                # entropy measures how uncertain the actor is about which action to take
                # example: probabilities [0.5, 0.5] have higher entropy than [0.99, 0.01]
                # we want to encourage some entropy so the agent doesn't stop exploring too early
                # take the average entropy across all states in the minibatch
                entropy_loss = entropy.mean()

                # combine all 3 components into one loss
                # pg_loss: improve the actor's policy
                # entropy_loss: encourage exploration (negative because we want to MAXIMIZE entropy while minimizing loss)
                # v_loss: improve the critic's value predictions
                # ent_coef and vf_coef control how much we care about entropy and value loss respectively
                # policy loss and entropy affect the actor, value loss affects the critic
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                # actually updating the neural networks

                # reset gradients from the previous minibatch because pytorch accumulates gradients by default
                # doesn't reset the weights of the neural networks
                optimizer.zero_grad()

                # backpropagation - calculate the gradient of the loss with respect to the actor and critic's parameters
                # doesn't actually update the weights yet, just calculates how they should change
                loss.backward()

                # if the combined gradient norm is greater than max_grad_norm (0.5), scale all the gradients down proportionally
                # prevents extremely large gradients from causing unstable updates
                # this is separate from PPO's probability ratio clipping and value clipping
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)

                # Adam uses the calculated gradients and learning rate to actually update the actor and critic's weights
                # next minibatch will use these updated networks but still use the original rollout data
                optimizer.step()

            # if we set a target KL divergence and the current policy has changed too much from the old policy, stop optimizing this rollout
            # this is checked after each epoch using the approximate KL from the last minibatch
            # by default target_kl is None so this doesn't happen
            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        # evaluating how well the critic is predicting returns
        # y_pred: the critic's original value predictions from the rollout (not the updated predictions)
        # y_true: the estimated returns we calculated using GAE
        # move both to CPU and convert to numpy arrays, shape: [batch_size]
        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()

        # calculate the variance of the estimated returns
        var_y = np.var(y_true)

        # explained variance = 1 - variance of prediction errors / variance of estimated returns
        # essentially how well the critic explains the variation in the returns
        # close to 1 means good at explaining variation, close to 0 means it explains very little
        # negative means the prediction errors have more variance than the returns themselves
        # if var_y is 0 we return NaN to avoid dividing by 0
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes

        # just recording all the relevant metrics in tensorboard so we can compare performance between runs later
        # the losses, entropy and KL divergence are from the last minibatch, not averaged across the whole rollout
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)

        # average fraction of probability ratios outside the clipping range across all minibatches
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)

        # record how well the critic explains the variation in returns
        writer.add_scalar("losses/explained_variance", explained_var, global_step)

        # SPS = steps per second, total amount of environment transitions divided by total time spent training
        # measures computational performance, NOT how well the agent is actually learning
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

    # close the environments and tensorboard writer after training is done
    envs.close()
    writer.close()