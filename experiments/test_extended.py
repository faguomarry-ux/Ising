"""扩展实验的概率与抽样检查。 / Probability checks for the two extensions."""
import unittest

import numpy as np
import torch

from .generalization import NETWORKS, build, log_density, samples
from .edge_study import project, draw, I, J, X


class ExtendedTests(unittest.TestCase):
    def test_log_density(self):
        x = torch.tensor(X).reshape(-1, 1, 3, 3)
        for name in NETWORKS:
            model = build(name)
            ref = model.log_prob(x)
            model.net[-1] = torch.nn.Identity()
            model.x_hat_bias.zero_()
            logq = log_density(model, x)
            torch.testing.assert_close(logq, ref)
            torch.testing.assert_close(logq.exp().sum(), torch.tensor(1., dtype=x.dtype))
            torch.testing.assert_close(logq.exp()[x[:, 0, 0, 0] > 0].sum(),
                                       torch.tensor(.5, dtype=x.dtype))

    def test_nested_data(self):
        prev = 0
        for n, p, train, test in samples(.4, 101):
            self.assertTrue((train*n >= prev).all())
            prev = train*n
            for q in (p, train, test):
                self.assertAlmostEqual(q.sum().item(), 1.)

    def test_projection(self):
        rng = np.random.default_rng(5)
        m = rng.uniform(-1, 1, (512, 9))
        c = project(m, rng.uniform(-1, 1, (512, 12)))
        for i in (-1, 1):
            for j in (-1, 1):
                mass = ((1+i*m[:, I])*(1+j*m[:, J])+i*j*c)/4
                self.assertTrue((mass >= -1e-14).all())

    def test_draw(self):
        from .denoise_timing import sample
        for method in ('flow', 'diffusion'):
            a = sample(method, 'maxcov', 4, np.random.default_rng(1))
            b = draw(None, method, 'maxcov', 4, np.random.default_rng(1))
            np.testing.assert_array_equal(a, b)
