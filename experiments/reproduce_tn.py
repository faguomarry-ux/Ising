"""在三维开边界 Edwards–Anderson 模型上计算 Chen 等图 2(a) 的观测量。
Chen et al. Fig. 2(a) observables for the open 3D Edwards-Anderson model.
"""
import argparse
import csv
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch

from .boundary_mps import BoundarySampler
from .run import tau_int, timer


def make_bonds(size, seed, device):
    # 在 CPU 上生成无序样本，确保跨设备传输时每条键保持一致。
    # Generate on CPU so transferring a disorder realization preserves every bond.
    generator = torch.Generator().manual_seed(seed)
    bonds = torch.randint(2, (3, size, size, size), generator=generator).float()*2-1
    for axis in range(3):
        bonds[axis].select(axis, size-1).zero_()
    return bonds.to(device)


def glass_energy(grid, bonds):
    total = grid.new_zeros(len(grid))
    for axis in range(3):
        total -= (grid*grid.roll(-1, dims=axis+1)*bonds[axis]).flatten(1).sum(1)
    return total


class LocalSampler:
    def __init__(self, bonds):
        ids = torch.arange(bonds[0].numel(), device=bonds.device).reshape_as(bonds[0])
        sites, weights = [], []
        for axis in range(3):
            sites.extend([ids.roll(-1, axis), ids.roll(1, axis)])
            weights.extend([bonds[axis], bonds[axis].roll(1, axis)])
        self.neighbors = torch.stack(sites, -1).reshape(-1, 6)
        self.weights = torch.stack(weights, -1).reshape(-1, 6)

    def sweep(self, grid, beta, index):
        flat = grid.flatten(1)
        batch, sites = flat.shape
        chain = torch.arange(batch, device=grid.device)
        accepted = grid.new_zeros(batch)
        locations = torch.randint(sites, (sites, batch), device=grid.device)
        uniforms = torch.rand((sites, batch), device=grid.device)
        for site, u in zip(locations, uniforms):
            spin = flat[chain, site]
            field = (flat[chain[:, None], self.neighbors[site]]*self.weights[site]).sum(1)
            accept = u.log() < -2*beta*spin*field
            flat[chain, site] = torch.where(accept, -spin, spin)
            accepted += accept
        return accepted/sites


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=3)
    p.add_argument("--betas", type=float, nargs="+", default=[0.8, 0.9, 1.0])
    p.add_argument("--bond-dim", type=int, default=2)
    p.add_argument("--pairs", type=int, default=2, help="Independent pairs of replicas per disorder realization")
    p.add_argument("--warmup", type=int, default=16)
    p.add_argument("--sweeps", type=int, default=64)
    p.add_argument("--disorder-seed", type=int, default=17)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if (a.size < 2 or min(a.bond_dim, a.pairs) < 1 or a.sweeps < 2 or a.warmup < 0 or
            any(not math.isfinite(b) or b <= 0 for b in a.betas) or len(set(a.betas)) != len(a.betas)
            or not all(0 <= s < 2**32 for s in (a.seed, a.disorder_seed))):
        p.error("invalid lattice, beta, seed or sampling budget")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    device = torch.device(a.device)
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    bonds = make_bonds(a.size, a.disorder_seed, device)
    np.save(a.out/"bonds.npy", bonds.cpu().numpy())
    metadata = dict(vars(a), out=str(a.out), torch=str(torch.__version__), platform=platform.platform(),
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
                    boundary="open", model="3D EA with equiprobable +/-1 couplings", time_unit="wall seconds")
    (a.out/"config.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    fields = ["method", "beta", "seed", "mean_abs_q", "e_per_spin", "accept", "tau_abs_q",
              "warmup_s", "sweep_s", "tau_times_sweep_s"]
    with (a.out/"summary.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, beta in enumerate(a.betas):
            for j, method in enumerate(("metropolis", "tnmcmc1")):
                seed = a.seed + 2*i + j
                torch.manual_seed(seed)
                grid = torch.randint(2, (2*a.pairs, a.size, a.size, a.size), device=device).float()*2-1
                sampler = LocalSampler(bonds) if method == "metropolis" else BoundarySampler(bonds, a.bond_dim)
                start = timer(device)
                for step in range(a.warmup):
                    sampler.sweep(grid, beta, step)
                ready = timer(device)
                q = grid.new_empty(a.sweeps, a.pairs)
                e = grid.new_empty(a.sweeps, 2*a.pairs)
                accept = grid.new_zeros(())
                for step in range(a.sweeps):
                    accept += sampler.sweep(grid, beta, a.warmup+step).mean()
                    q[step] = (grid[::2]*grid[1::2]).flatten(1).mean(1)
                    e[step] = glass_energy(grid, bonds)/a.size**3
                elapsed = timer(device)-ready
                q, e = q.cpu().numpy(), e.cpu().numpy()
                taus = [tau_int(np.abs(series)) for series in q.T]
                tau = float(np.mean(taus))
                np.savez_compressed(a.out/f"{method}-{i:03d}.npz", overlap=q, e_per_spin=e, tau_by_pair=taus)
                row = dict(method=method, beta=beta, seed=seed, mean_abs_q=np.abs(q).mean(),
                           e_per_spin=e.mean(), accept=accept.item()/a.sweeps, tau_abs_q=tau,
                           warmup_s=ready-start, sweep_s=elapsed/a.sweeps,
                           tau_times_sweep_s=tau*elapsed/a.sweeps)
                writer.writerow(row)
                f.flush()
                print(f"{method} beta={beta:g} tau(|q|)={tau:.4g}", flush=True)


if __name__ == "__main__":
    main()
