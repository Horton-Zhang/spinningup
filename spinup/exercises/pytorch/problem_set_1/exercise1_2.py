import torch
import torch.nn as nn
import numpy as np
from spinup.exercises.pytorch.problem_set_1 import exercise1_1
from spinup.exercises.pytorch.problem_set_1 import exercise1_2_auxiliary

"""

Exercise 1.2: PPO Gaussian Policy

You will implement an MLP diagonal Gaussian policy for PPO by
writing an MLP-builder, and a few other key functions.

Log-likelihoods will be computed using your answer to Exercise 1.1,
so make sure to complete that exercise before beginning this one.

"""

def mlp(sizes, activation, output_activation=nn.Identity):
    """
    Build a multi-layer perceptron in PyTorch.

    Args:
        sizes: Tuple, list, or other iterable giving the number of units
            for each layer of the MLP. 

        activation: Activation function for all layers except last.

        output_activation: Activation function for last layer.

    Returns:
        A PyTorch module that can be called to give the output of the MLP.
        (Use an nn.Sequential module.)

    """
    layers = []
    for idx in range(len(sizes) - 1):
        act_cls = activation if idx < len(sizes) - 2 else output_activation
        layers.append(nn.Linear(sizes[idx], sizes[idx + 1]))
        layers.append(act_cls())
    return nn.Sequential(*layers)

class DiagonalGaussianDistribution:

    def __init__(self, mu, log_std):
        self.mu = mu
        self.log_std = log_std

    def sample(self):
        """
        Returns:
            A PyTorch Tensor of samples from the diagonal Gaussian distribution with
            mean and log_std given by self.mu and self.log_std.
        """
        std = torch.exp(self.log_std)
        noise = torch.randn_like(self.mu)
        return self.mu + std * noise

    #================================(Given, ignore)==========================================#
    def log_prob(self, value):
        return exercise1_1.gaussian_likelihood(value, self.mu, self.log_std)

    def entropy(self):
        return 0.5 + 0.5 * np.log(2 * np.pi) + self.log_std.sum(axis=-1)
    #=========================================================================================#


class MLPGaussianActor(nn.Module):

    def __init__(self, obs_dim, act_dim, hidden_sizes, activation):
        super().__init__()
        """
        Initialize an MLP Gaussian Actor by making a PyTorch module for computing the
        mean of the distribution given a batch of observations, and a log_std parameter.

        Make log_std a PyTorch Parameter with the same shape as the action vector, 
        independent of observations, initialized to [-0.5, -0.5, ..., -0.5].
        (Make sure it's trainable!)
        """
        #######################
        #                     #
        #   YOUR CODE HERE    #
        #                     #
        #######################
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))
        layer_sizes = [obs_dim] + list(hidden_sizes) + [act_dim]
        self.mu_net = mlp(layer_sizes, activation)

    #================================(Given, ignore)==========================================#
    def forward(self, obs, act=None):
        mu = self.mu_net(obs)
        pi = DiagonalGaussianDistribution(mu, self.log_std)
        logp_a = None
        if act is not None:
            logp_a = pi.log_prob(act)
        return pi, logp_a
    #=========================================================================================#



if __name__ == '__main__':
    """
    Run this file to verify your solution.
    """

    from spinup import ppo_pytorch as ppo
    from spinup.exercises.common import print_result
    from functools import partial
    import gym
    import os
    import pandas as pd
    import psutil
    import time

    logdir = "/tmp/experiments/%i" % int(time.time())

    ActorCritic = partial(
        exercise1_2_auxiliary.ExerciseActorCritic,
        actor=MLPGaussianActor,
    )

    env_options = [
        (
            "InvertedPendulum-v2",
            lambda scores: np.mean(scores) > 500 or np.max(scores) == 1e3,
            None,
        ),
        (
            "Pendulum-v1",
            lambda scores: np.mean(scores) > -300,
            "[exercise1_2] Falling back to Pendulum-v1 because MuJoCo is unavailable.",
        ),
        (
            "Pendulum-v0",
            lambda scores: np.mean(scores) > -300,
            "[exercise1_2] Using Pendulum-v0 because newer versions are unavailable.",
        ),
    ]

    target_env_id, success_check = None, None
    for env_id, check_fn, notice in env_options:
        try:
            gym.make(env_id).close()
            target_env_id = env_id
            success_check = check_fn
            if notice:
                print(notice, flush=True)
            break
        except Exception:
            continue

    if target_env_id is None:
        raise RuntimeError(
            "[exercise1_2] No compatible Gym environment found. "
            "Install MuJoCo or ensure Pendulum envs are available."
        )

    def env_fn():
        return gym.make(target_env_id)

    ppo(
        env_fn=env_fn,
        actor_critic=ActorCritic,
        ac_kwargs=dict(hidden_sizes=(64,)),
        steps_per_epoch=4000,
        epochs=20,
        logger_kwargs=dict(output_dir=logdir),
    )

    # Get scores from last five epochs to evaluate success.
    data = pd.read_table(os.path.join(logdir, "progress.txt"))
    last_scores = data["AverageEpRet"][-5:]

    correct = success_check(last_scores)
    print_result(correct)