# 核对论文复现中的配分函数、能量和采样步骤。
# Check partition functions, energies and sampling steps in the paper reproductions.
import math
import unittest

import torch

from .boundary_mps import BoundarySampler, PlaneProposal, plane_energy
from .ising import configurations, exact_reference, torus_free_energy
from .reproduce_tn import LocalSampler, glass_energy, make_bonds
from .reproduce_van import PRESETS, build_model


class ReproductionChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(71)

    def test_torus_formula_vs_periodic_enumeration(self):
        critical = math.log(1+math.sqrt(2))/2
        betas = [0.1, critical, 0.8]
        for size in (2, 3, 4):
            exact = exact_reference(torch.Size([size, size]), betas, "periodic")
            for beta in betas:
                self.assertAlmostEqual(torus_free_energy(size, beta), exact[beta]["f"], places=12)

    def test_wu_models_density_and_spin_flip_symmetry(self):
        spins = configurations(torch.arange(16), 4).reshape(-1, 1, 2, 2)
        for preset in PRESETS:
            model = build_model(preset, 2)
            logq = model.log_prob(spins)
            torch.testing.assert_close(logq, model.log_prob(-spins))
            self.assertAlmostEqual(logq.exp().sum().item(), 1., places=5)
            with torch.no_grad():
                samples, _ = model.sample(4)
                self.assertEqual(tuple(samples.shape), (4, 1, 2, 2))
                self.assertTrue(torch.all(samples.abs() == 1))

    def test_plane_proposals_against_all_configurations(self):
        spins = configurations(torch.arange(512), 9).reshape(-1, 3, 3)
        horizontal, vertical, field = torch.randint(2, (3, 3, 3)).double()*2-1
        field = field.expand_as(spins)
        beta = 0.7
        target = (-beta * plane_energy(spins.double(), field, horizontal, vertical)).log_softmax(0)
        for chi in [1, 4]:
            proposal = PlaneProposal(field, horizontal, vertical, beta, chi)
            _, logq = proposal.visit(spins)
            self.assertAlmostEqual(logq.exp().sum().item(), 1., places=11)
            drawn, reported = proposal.visit()
            _, replayed = proposal.visit(drawn)
            torch.testing.assert_close(reported, replayed)
            if chi == 4:
                torch.testing.assert_close(logq, target, atol=1e-10, rtol=0)
            else:
                self.assertGreater((target-logq).abs().max().item(), 0.01)
                ratio = target-logq
                logflow = target[:, None] + logq[None, :] + (ratio[None, :]-ratio[:, None]).clamp_max(0)
                torch.testing.assert_close(logflow, logflow.T)

    def test_ea_bonds_and_local_energy_changes(self):
        bonds = make_bonds(3, 17, "cpu")
        sampler = LocalSampler(bonds)
        grid = torch.randint(2, (1, 3, 3, 3)).float()*2-1
        before = glass_energy(grid, bonds)
        for site in range(27):
            after = grid.clone()
            after.view(-1)[site] *= -1
            delta = 2*grid.view(-1)[site]*(grid.view(-1)[sampler.neighbors[site]]*sampler.weights[site]).sum()
            torch.testing.assert_close((glass_energy(after, bonds)-before).squeeze(), delta)

    @unittest.skipUnless(torch.cuda.is_available(), "requires NVIDIA CUDA")
    def test_cuda_training_and_truncated_slice(self):
        model = build_model("conv3", 3).cuda()
        with torch.no_grad():
            drawn, _ = model.sample(4)
        model.log_prob(drawn).mean().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))
        bonds = make_bonds(3, 17, "cuda")
        grid = torch.ones(4, 3, 3, 3, device="cuda")
        sampler = BoundarySampler(bonds, 1)
        for axis in range(3):
            accepted = sampler.sweep(grid, 0.8, axis)
            self.assertTrue(((accepted >= 0) & (accepted <= 1)).all())


if __name__ == "__main__":
    unittest.main()
