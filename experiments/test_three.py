"""独立检验网络的因果掩码和后验双自旋更新。
Small independent checks for architecture masks and paired posterior updates.
"""
import unittest

import numpy as np
import torch

from .architecture_study import build, NETWORKS
from .denoise_study import X, D, P, I, J, contract, rates
from .flow_study import channel


class ThreeQuestions(unittest.TestCase):
    def test_masks(self):
        x = torch.from_numpy(X).reshape(-1, 1, 3, 3)
        for key in NETWORKS:
            model = build(key)
            with torch.no_grad():
                pred = model(x).reshape(-1, 9)
                for i in range(9):
                    # 前 i 位相同的构型必须对下一位给出相同预测。
                    # Configurations whose first i spins agree must predict identically.
                    grouped = pred[:, i].reshape(-1, 2**i)
                    torch.testing.assert_close(grouped, grouped[:1].expand_as(grouped))
                self.assertAlmostEqual(model.log_prob(x).exp().sum().item(), 1., places=10)

    def test_pair_probabilities(self):
        t, u = .375, .625
        means, cov = contract(X, t)
        post = channel(t, D)*P
        post /= post.sum(1, keepdims=True)
        for method in ('flow', 'diffusion'):
            offset, slope = rates(method, t, u)
            next_mean = offset*X+slope*means
            plus = (1+next_mean)/2
            predicted = plus[:, I]*plus[:, J]+slope**2*cov/4
            if method == 'diffusion':
                full = channel(t/u, D)*(channel(u, D)@P)
                full /= full.sum(1, keepdims=True)
                direct = full@((X[:, I]+1)*(X[:, J]+1)/4)
            else:
                # 对完整后验求平均，得到条件切换规则的边缘结果。
                # Integrate the conditional switching rule over the full posterior.
                direct = np.empty_like(predicted)
                for n, y in enumerate(X):
                    chance = (1+y)/2+(X-y)*(u-t)/(2*(1-t))
                    direct[n] = post[n]@(chance[:, I]*chance[:, J])
            np.testing.assert_allclose(predicted, direct, atol=2e-12, rtol=0)
