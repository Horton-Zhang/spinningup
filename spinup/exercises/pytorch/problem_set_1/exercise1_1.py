import torch
import numpy as np
import math

"""

Exercise 1.1: Diagonal Gaussian Likelihood

Write a function that takes in PyTorch Tensors for the means and 
log stds of a batch of diagonal Gaussian distributions, along with a 
PyTorch Tensor for (previously-generated) samples from those 
distributions, and returns a Tensor containing the log 
likelihoods of those samples.

"""

def gaussian_likelihood(x, mu, log_std):
    """
    Args:
        x: Tensor with shape [batch, dim]
        mu: Tensor with shape [batch, dim]
        log_std: Tensor with shape [batch, dim] or [dim]

    Returns:
        Tensor with shape [batch]
    """
    #######################
    #                     #
    #   YOUR CODE HERE    #
    #                     #
    #######################
    # 计算标准差
    std = torch.exp(log_std)

    # 如果 log_std 的形状是 [dim]，需要广播到 [batch, dim]
    if log_std.dim() == 1:
        std = std.unsqueeze(0).expand(x.shape[0], -1)
        log_std = log_std.unsqueeze(0).expand(x.shape[0], -1)

    # 计算对数似然
    # log p(x|μ,σ) = -0.5 * log(2π) - log(σ) - 0.5 * ((x-μ)/σ)²
    # 对于多维情况，对所有维度求和
    log_likelihood = -0.5 * torch.log(torch.tensor(2 * math.pi)) - log_std - 0.5 * ((x - mu) / std) ** 2
    log_likelihood = torch.sum(log_likelihood, dim=-1)

    return log_likelihood


if __name__ == '__main__':
    """
    Run this file to verify your solution.
    """
    from spinup.exercises.pytorch.problem_set_1_solutions import exercise1_1_soln
    from spinup.exercises.common import print_result

    batch_size = 32
    dim = 10

    x = torch.rand(batch_size, dim)
    mu = torch.rand(batch_size, dim)
    log_std = torch.rand(dim)

    your_gaussian_likelihood = gaussian_likelihood(x, mu, log_std)
    true_gaussian_likelihood = exercise1_1_soln.gaussian_likelihood(x, mu, log_std)

    your_result = your_gaussian_likelihood.detach().numpy()
    true_result = true_gaussian_likelihood.detach().numpy()

    correct = np.allclose(your_result, true_result)
    print_result(correct)