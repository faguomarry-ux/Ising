"""单层掩码伯努利 VAN，采用无偏的得分函数梯度估计。 / Single-layer masked Bernoulli VAN with an unbiased score-function gradient."""
import torch
from torch import nn
from torch.nn import functional as F

from .ising import energy


class VAN(nn.Module):
    def __init__(self, sites):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(sites, sites))
        self.bias = nn.Parameter(torch.zeros(sites))
        self.register_buffer("mask", torch.ones(sites, sites).tril(-1))

    def log_prob(self, spins):
        logits = F.linear(spins, self.weight * self.mask, self.bias)
        return F.logsigmoid(spins * logits).sum(-1)

    @torch.no_grad()
    def sample(self, count):
        # 逐个累加已确定自旋对后续对数几率的贡献。 / Accumulate the logit contributions of each completed spin.
        logits = self.bias.expand(count, -1).clone()
        spins = torch.empty_like(logits)
        uniforms = torch.rand_like(logits)
        for i in range(len(self.bias)):
            spin = torch.where(uniforms[:, i] < logits[:, i].sigmoid(), 1., -1.)
            spins[:, i] = spin
            logits[:, i+1:] += spin[:, None] * self.weight[i+1:, i]
        return spins


def train(model, shape, beta, steps, batch, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for step in range(steps):
        spins = model.sample(batch)
        logq = model.log_prob(spins)
        score = (beta * energy(spins, shape) + logq).detach()
        # 留一基线保持梯度无偏。 / Leave-one-out keeps the gradient unbiased.
        advantage = (score - score.mean()) * (batch / (batch - 1))
        opt.zero_grad(set_to_none=True)
        (advantage * logq).mean().backward()
        opt.step()
        if step % max(1, steps // 50) == 0 or step + 1 == steps:
            history.append((step + 1, score.mean().item() / (beta * shape.numel())))
    return history
