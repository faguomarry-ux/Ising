"""用有限求和进行确定性核对，并以固定种子检验抽样。
Deterministic checks against finite sums, plus a seeded sampling check.
"""
import math
import unittest

import numpy as np
import torch

from .ising import configurations, energy, exact_reference
from .run import tau_int
from .tensor_sampler import SliceSampler
from .van import VAN


class SmallLatticeChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)

    def test_open_square_partition_function(self):
        beta = 0.4
        z = 4 * math.cosh(4*beta) + 12
        ref = exact_reference(torch.Size([2, 2]), [beta])[beta]
        self.assertAlmostEqual(ref["f"], -math.log(z) / (4*beta), places=12)
        self.assertAlmostEqual(ref["e"], -4*math.sinh(4*beta)/z, places=12)
        self.assertEqual(energy(torch.ones(1, 8), (2, 2, 2)).item(), -12)

    def test_van_density_and_direct_draws(self):
        model = VAN(4).double()
        with torch.no_grad():
            model.weight.normal_()
            model.bias.normal_()
        states = configurations(torch.arange(16), 4).double()
        q = model.log_prob(states).exp()
        self.assertAlmostEqual(q.sum().item(), 1., places=12)
        draws = model.sample(8000)
        ids = (((draws+1)/2).long() * (2**torch.arange(4))).sum(1)
        freq = ids.bincount(minlength=16) / len(draws)
        self.assertTrue(torch.all((freq-q).abs() < 5*(q*(1-q)/len(draws)).sqrt()+1/len(draws)))

    def test_tn_conditionals_and_mh_detailed_balance(self):
        sampler = SliceSampler(2, torch.device("cpu"))
        field = torch.tensor([[[1., -1.], [1., 1.]]])
        states = configurations(torch.arange(16), 4).reshape(-1, 2, 2)
        energies = sampler.plane_energy(states, field).double()
        beta, proposal_beta = 0.6, 0.48
        forward, transfer = sampler.messages(field, proposal_beta)
        row_ids = ((states.long()+1)//2 * torch.tensor([1, 2])).sum(-1)
        first, last = row_ids.T
        q = (forward[1][0].softmax(0)[last] *
             (forward[0] + transfer[last]).softmax(1)[torch.arange(16), first])
        torch.testing.assert_close(q, (-proposal_beta*energies).softmax(0))
        p = (-beta*energies).softmax(0)
        delta = energies[None, :] - energies[:, None]
        flow = p[:, None]*q[None, :]*(-(beta-proposal_beta)*delta).clamp_max(0).exp()
        torch.testing.assert_close(flow, flow.T)
        plane = states.clone()
        accepted = sampler.update(plane, field.expand_as(plane), beta, 1.)
        self.assertTrue(accepted.all())

    def test_tau_on_independent_and_frozen_series(self):
        self.assertTrue(np.isnan(tau_int(np.ones(30))))
        self.assertAlmostEqual(tau_int(np.random.default_rng(7).normal(size=10000)), 0.5, delta=0.06)


if __name__ == "__main__":
    unittest.main()
