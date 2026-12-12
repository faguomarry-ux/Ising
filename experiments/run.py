"""执行温度扫描。CPU 和 CUDA 命令见 README.md。
Run a temperature scan. See README.md for the CPU and CUDA commands.
"""
import argparse
import csv
import json
import math
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .ising import energy, exact_reference
from .boundary_mps import BoundarySampler
from .tensor_sampler import SliceSampler
from .van import VAN, train


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=["both", "van", "tn"], default="both")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    p.add_argument("--dim", type=int, choices=[2, 3], default=2)
    p.add_argument("--size", type=int, default=3)
    p.add_argument("--betas", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--samples", type=int, default=1024, help="Independent VAN evaluation draws")
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--warmup", type=int, default=32)
    p.add_argument("--sweeps", type=int, default=128, help="Production sweeps per chain")
    proposal = p.add_mutually_exclusive_group()
    proposal.add_argument("--proposal-scale", type=float, help="Dense transfer proposal temperature scale (default 0.8)")
    proposal.add_argument("--bond-dim", type=int, help="Use boundary MPS at target beta with this SVD cutoff")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=1, help="CPU intra-op threads")
    p.add_argument("--out", type=Path, help="New output directory")
    a = p.parse_args(argv)
    if a.bond_dim is not None and (a.bond_dim < 1 or a.method == "van"):
        p.error("--bond-dim requires a TN run and a positive dimension")
    if a.proposal_scale is None and a.bond_dim is None:
        a.proposal_scale = 0.8
    if a.size < 2 or (a.method != "van" and a.bond_dim is None and a.size > 8):
        p.error("size must be >=2; TN dense row transfers require size <=8")
    if min(a.steps, a.chains, a.threads) < 1 or min(a.samples, a.batch, a.sweeps) < 2 or a.warmup < 0:
        p.error("invalid training or sampling budget")
    if (a.proposal_scale is not None and not 0 < a.proposal_scale <= 1) or not (math.isfinite(a.lr) and a.lr > 0):
        p.error("require 0 < proposal-scale <= 1 and finite lr > 0")
    if any(not math.isfinite(b) or b <= 0 for b in a.betas) or a.betas != sorted(set(a.betas)):
        p.error("betas must be positive, finite, strictly increasing")
    if not 0 <= a.seed < 2**32:
        p.error("seed must be in [0, 2^32)")
    return a


def timer(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def tau_int(series):
    """从正滞后开始累加，在自相关首次非正前截断。
    Positive-lag window ending before the first nonpositive autocorrelation.
    """
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    if not x.any():
        return float("nan")
    spectrum = np.fft.rfft(x, n=2 * len(x))
    cov = np.fft.irfft(spectrum * spectrum.conj(), n=2 * len(x))[:len(x)]
    rho = cov[1:] / cov[0]
    stop = np.flatnonzero(rho <= 0)
    return float(0.5 + rho[:stop[0] if len(stop) else len(rho)].sum())


def run_van(a, shape, beta, device, prefix):
    start = timer(device)
    model = VAN(shape.numel()).to(device)
    history = train(model, shape, beta, a.steps, a.batch, a.lr)
    trained = timer(device)
    energies, free = [], []
    model.eval()
    with torch.no_grad():
        for offset in range(0, a.samples, a.batch):
            spins = model.sample(min(a.batch, a.samples - offset))
            e = energy(spins, shape) / shape.numel()
            energies.append(e)
            free.append(e + model.log_prob(spins) / (beta * shape.numel()))
    energies = torch.cat(energies).cpu().numpy()
    free = torch.cat(free).cpu().numpy()
    finished = timer(device)
    np.savez_compressed(prefix.with_suffix(".npz"), energy=energies, free_energy=free,
                        training_step_and_free_energy=np.asarray(history))
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, prefix.with_suffix(".pt"))
    return dict(method="van", e=float(energies.mean()), f=float(free.mean()),
                tau=tau_int(energies), accept=None, setup_s=trained-start,
                sampling_s=finished-trained, total_s=finished-start)


@torch.no_grad()
def run_tn(a, shape, beta, device, prefix):
    start = timer(device)
    grid = torch.randint(2, (a.chains, *shape), device=device).float().mul_(2).sub_(1)
    if a.bond_dim is None:
        sampler = SliceSampler(a.size, device)
        def sweep(grid, i):
            return sampler.sweep(grid, beta, a.proposal_scale, i)
    else:
        sampler = BoundarySampler(torch.ones((len(shape), *shape), device=device), a.bond_dim)
        def sweep(grid, i):
            return sampler.sweep(grid, beta, i)
        if len(shape) == 2:
            sweep = sampler.fixed_plane_sweep(grid, beta)
    for i in range(a.warmup):
        sweep(grid, i)
    warmed = timer(device)
    trace = torch.empty((a.sweeps, a.chains), device=device)
    acceptance = torch.zeros(a.chains, device=device)
    for i in range(a.sweeps):
        acceptance += sweep(grid, a.warmup+i)
        trace[i] = energy(grid, shape) / shape.numel()
    traces = trace.T.cpu().numpy()
    accept = acceptance.mean().item() / a.sweeps
    finished = timer(device)
    taus = np.array([tau_int(chain) for chain in traces])
    np.savez_compressed(prefix.with_suffix(".npz"), energy=traces, tau_by_chain=taus)
    # 冻结链的自关联时间无定义，保留这一诊断信息。
    # A frozen chain has undefined tau; keep that diagnostic visible.
    return dict(method="tn", e=float(traces.mean()), tau=float(taus.mean()), accept=accept,
                setup_s=warmed-start, sampling_s=finished-warmed, total_s=finished-start)


def main(argv=None):
    a = arguments(argv)
    backend = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if backend == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable. Check nvidia-smi and the installed torch build.")
    device = torch.device(backend)
    torch.set_num_threads(a.threads)
    shape = torch.Size([a.size] * a.dim)
    out = a.out or Path("results") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(vars(a), out=str(out), python=platform.python_version(), platform=platform.platform(),
                    torch=torch.__version__, numpy=np.__version__, cuda_runtime=torch.version.cuda,
                    device_used=backend, gpu=torch.cuda.get_device_name(device) if backend == "cuda" else None,
                    boundary="open", coupling=1.0, energy_units="per spin", sites=shape.numel())
    (out / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    reference = exact_reference(shape, a.betas)
    # 当 β=0 时，自旋独立且均匀分布，每自旋平均能量严格为零。
    # At beta=0 the independent uniform spins give <H>/N=0 exactly.
    prev_beta = prev_e = integral = path_time = 0.0
    fields = ["method", "beta", "T", "seed_used", "e", "e_ref", "f", "f_ref", "abs_f_error",
              "tau", "accept", "setup_s", "sampling_s", "total_s", "free_energy_cost_s"]
    with (out / "summary.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, beta in enumerate(a.betas):
            ref = reference.get(beta, {})
            for method in ("van", "tn"):
                if a.method not in ("both", method):
                    continue
                seed = a.seed + 2*i + int(method == "tn")
                torch.manual_seed(seed)
                prefix = out / f"{method}-{i:03d}"
                if method == "van":
                    row = run_van(a, shape, beta, device, prefix)
                    cost = row["total_s"]
                else:
                    row = run_tn(a, shape, beta, device, prefix)
                    integral += (beta-prev_beta) * (row["e"]+prev_e) / 2
                    row["f"] = (integral-math.log(2)) / beta
                    prev_beta, prev_e = beta, row["e"]
                    path_time += row["total_s"]
                    cost = path_time
                row.update(beta=beta, T=1/beta, seed_used=seed, e_ref=ref.get("e"),
                           f_ref=ref.get("f"), free_energy_cost_s=cost,
                           abs_f_error=abs(row["f"]-ref["f"]) if ref else None)
                writer.writerow(row)
                stream.flush()
                print(f'{method} beta={beta:g} f={row["f"]:.6f} tau={row["tau"]:.3f}', flush=True)
    print(out.resolve())


if __name__ == "__main__":
    main()
