"""课程报告的小格点预算对照实验。
Reproducible small-lattice budget study for the course report.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from . import run
from .boundary_mps import PlaneProposal
from .ising import configurations, energy, exact_reference
from .van import VAN


# 依次为训练步数、预热轮数和正式采样轮数。成本由实际计时得到。
# Steps, MCMC warmup and production sweeps. The actual cost is measured, not inferred.
BUDGETS = {"low": (400, 8, 24), "medium": (900, 16, 56), "high": (1800, 24, 112)}
SEEDS = (101, 1009, 2027, 4099)
BETAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def cases():
    for dim, size, budgets, betas in [(2, 3, BUDGETS, BETAS), (3, 2, ["medium"], BETAS[:4])]:
        for k, seed in enumerate(SEEDS):
            order = list(budgets)
            for level in order[k % len(order):] + order[:k % len(order)]:
                yield dim, size, level, seed, betas


def case_dir(root, dim, level, seed):
    return root/f"{dim}d-{level}-{seed}"


def collect(root, device):
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    # 优化器首次更新会触发模块加载，在计时前预热。
    # The first optimizer step triggers one-time imports. Warm up outside the measured runs.
    param = torch.nn.Parameter(torch.ones(1, device=device))
    opt = torch.optim.Adam([param])
    param.sum().backward()
    opt.step()
    for dim, size, level, seed, betas in cases():
        steps, warmup, sweeps = BUDGETS[level]
        prefix = case_dir(root, dim, level, seed)
        print(f"Running {prefix.name}", flush=True)
        run.main(["--device", device, "--dim", str(dim), "--size", str(size),
                  "--betas", *map(str, betas), "--steps", str(steps), "--bond-dim", "1",
                  "--batch", "128", "--samples", "2048", "--chains", "8", "--threads", "1",
                  "--warmup", str(warmup), "--sweeps", str(sweeps), "--seed", str(seed),
                  "--out", str(prefix)])


@torch.no_grad()
def exact_kernel(beta, chi):
    """构造 512 个状态的独立提议 MH 核，解泊松方程求能量自关联时间。
    Independent-MH kernel on all 512 states; solve the Poisson equation for tau_H.
    """
    states = configurations(torch.arange(512), 9).reshape(-1, 3, 3).double()
    h = energy(states, (3, 3))
    target = (-beta*h).log_softmax(0)
    p = target.exp()
    if chi is None:
        ids = torch.arange(len(p))
        neighbors = ids[:, None] ^ (1 << torch.arange(9))
        acceptance = (target[neighbors]-target[:, None]).clamp_max(0).exp()
        mean_accept = p @ acceptance.mean(1)
        one = torch.zeros((len(p), len(p)), dtype=h.dtype)
        one.scatter_(1, neighbors, acceptance/9)
        one.diagonal().add_(1-one.sum(1))
        transitions = torch.linalg.matrix_power(one, 9)
    else:
        bonds = torch.ones((3, 3), dtype=torch.float64)
        proposal = PlaneProposal(torch.zeros_like(states), bonds, bonds, beta, chi)
        _, logq = proposal.visit(states)
        torch.testing.assert_close(logq.logsumexp(0), h.new_zeros(()), atol=1e-10, rtol=0)
        ratio = target-logq
        accept = (ratio[None, :]-ratio[:, None]).clamp_max(0).exp()
        transitions = accept * logq.exp()[None, :]
        mean_accept = p @ transitions.sum(1)
        transitions.diagonal().add_(1-transitions.sum(1))
    torch.testing.assert_close(transitions.sum(1), torch.ones_like(p))
    flow = p[:, None]*transitions
    torch.testing.assert_close(flow, flow.T)
    torch.testing.assert_close(p @ transitions, p)
    mean_zero_h = h - p @ h
    solution = torch.linalg.solve(torch.eye(512, dtype=h.dtype)-transitions+p[None, :], mean_zero_h)
    tau = (p*mean_zero_h) @ solution / (p @ mean_zero_h.square()) - 0.5
    hot = torch.full_like(p, 1/len(p))
    ordered = torch.zeros_like(p)
    ordered[-1] = 1
    result = dict(beta=beta, method="local" if chi is None else "mps", chi=chi, tau=tau.item(), accept=mean_accept.item())
    for step in range(1, 25):
        hot, ordered = hot @ transitions, ordered @ transitions
        if step in (8, 16, 24):
            result[f"tv_hot_{step}"] = (hot-p).abs().sum().item()/2
            result[f"tv_ordered_{step}"] = (ordered-p).abs().sum().item()/2
    return result


@torch.no_grad()
def free_energy_components(directory, rows, shape, betas):
    """用冻结的模型权重和各温度节点的精确能量分解有符号误差。
    Use the frozen weights and exact node energies to separate signed errors.
    """
    states = configurations(torch.arange(2**shape.numel()), shape.numel()).double()
    h = energy(states, shape)
    model = VAN(shape.numel()).double()
    lookup = {(r["method"], float(r["beta"])): r for r in rows}
    grid, node_e = [0.0], [0.0]
    for i, b in enumerate(betas):
        model.load_state_dict(torch.load(directory/f"van-{i:03d}.pt", map_location="cpu", weights_only=True))
        logq = model.log_prob(states)
        f_model = ((h+logq/b)*logq.exp()).sum().item()/shape.numel()
        tn, van = lookup["tn", b], lookup["van", b]
        # 另用双精度重新抽样以诊断单精度评估的误差下限，不计入耗时。
        # Fresh float64 draws diagnose the float32 evaluation floor. Excluded from timing.
        torch.manual_seed(1000000+int(van["seed_used"]))
        draws = model.sample(2048)
        van["eval64_abs_error"] = abs(((energy(draws, shape)+model.log_prob(draws)/b).mean()
                                      /shape.numel()).item()-float(van["f_ref"]))
        tn["eval64_abs_error"] = ""
        grid.append(b)
        node_e.append(float(tn["e_ref"]))
        f_grid = (np.trapezoid(node_e, grid)-np.log(2))/b
        for row, center in ((van, f_model), (tn, f_grid)):
            row["intrinsic"] = center-float(row["f_ref"])
            row["mc_residual"] = float(row["f"])-center


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(root):
    torch.set_num_threads(1)
    groups = {}
    individual = []
    for dim, size, level, seed, betas in cases():
        directory = case_dir(root, dim, level, seed)
        config = json.loads((directory/"config.json").read_text(encoding="utf-8"))
        with (directory/"summary.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        expected = {(method, b) for method in ("van", "tn") for b in betas}
        if ({(r["method"], float(r["beta"])) for r in rows} != expected or len(rows) != len(expected)
                or (config["dim"], config["size"], config["seed"], config["bond_dim"]) != (dim, size, seed, 1)
                or tuple(config[k] for k in ("steps", "warmup", "sweeps")) != BUDGETS[level]):
            raise ValueError(f"Incomplete or incompatible run: {directory}")
        free_energy_components(directory, rows, torch.Size([size]*dim), betas)
        for row in rows:
            key = (dim, level, float(row["beta"]), row["method"])
            groups.setdefault(key, []).append(row)
            individual.append(dict(dim=dim, budget=level, base_seed=seed, **row))
    summary = []
    for (dim, level, beta, method), rows in groups.items():
        result = dict(dim=dim, budget=level, beta=beta, method=method, n=len(rows))
        for field in ("tau", "abs_f_error", "free_energy_cost_s", "accept", "intrinsic", "mc_residual"):
            if field == "accept" and method == "van":
                result.update(accept_mean=None, accept_sd=None)
                continue
            values = np.array([float(row[field]) for row in rows])
            if field == "tau":
                # 能量恒定时自关联时间无定义，记录有效种子数，不用独立抽样基准填补缺失值。
                # Report valid seed counts for constant traces. Never impute the independent baseline.
                values = values[np.isfinite(values)]
                result["tau_n"] = len(values)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {field} in {dim}D/{level}/{beta}/{method}")
            result[field+"_mean"] = values.mean() if len(values) else float("nan")
            result[field+"_sd"] = values.std(ddof=1) if len(values) > 1 else float("nan")
        summary.append(result)
    kernels = [exact_kernel(b, chi) for b in BETAS for chi in (1, 2, None)]
    integration = []
    for dim, size in [(2, 3), (3, 2)]:
        for nintervals in [2, 4, 8, 16]:
            grid = np.linspace(0, 0.4, nintervals+1)
            ref = exact_reference(torch.Size([size]*dim), grid[1:])
            f_grid = (np.trapezoid([0]+[ref[b]["e"] for b in grid[1:]], grid)-np.log(2))/grid[-1]
            integration.append(dict(dim=dim, step=0.4/nintervals, f_grid=f_grid,
                                    signed_error=f_grid-ref[grid[-1]]["f"]))
    write_rows(root/"aggregate.csv", summary)
    write_rows(root/"per-run.csv", individual)
    write_rows(root/"exact-kernel.csv", kernels)
    write_rows(root/"integration.csv", integration)
    figures(root, summary, kernels, groups)


def figures(root, summary, kernels, groups):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    colors = {"van": "#166785", "tn": "#ad5028"}
    names = {"van": "VAN", "tn": "MPS-MH"}
    for kind in ("tau", "cost"):
        fig, ax = plt.subplots(figsize=(3.35, 2.55), layout="constrained")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        for method in names:
            data = [r for r in summary if r["dim"] == 2 and r["method"] == method]
            if kind == "tau":
                rows = sorted((r for r in data if r["budget"] == "high"), key=lambda r: 1/r["beta"])
                ax.errorbar([1/r["beta"] for r in rows], [r["tau_mean"] for r in rows],
                            yerr=[r["tau_sd"] for r in rows], fmt="o", capsize=2,
                            color=colors[method], label=names[method], ms=3)
            else:
                rows = sorted((r for r in data if r["beta"] == 0.4), key=lambda r: r["free_energy_cost_s_mean"])
                ax.errorbar([r["free_energy_cost_s_mean"] for r in rows], [r["abs_f_error_mean"] for r in rows],
                            fmt="o-", capsize=2, color=colors[method], label=names[method], ms=3)
        if kind == "tau":
            curve = sorted((r for r in kernels if r["chi"] == 1), key=lambda r: 1/r["beta"])
            ax.plot([1/r["beta"] for r in curve], [r["tau"] for r in curve], "--",
                    color=colors["tn"], label="Exact MPS-MH")
            ax.axhline(.5, color=colors["van"], ls=":", label="Independent draws")
            local = sorted((r for r in kernels if r["method"] == "local"), key=lambda r: 1/r["beta"])
            ax.plot([1/r["beta"] for r in local], [r["tau"] for r in local], "-.",
                    color="0.36", label="Exact local MC")
            ax.set(xlabel="Temperature", ylabel="Energy correlation time")
        else:
            for (dim, level, beta, method), observations in groups.items():
                if dim == 2 and beta == 0.4:
                    ax.scatter([float(r["free_energy_cost_s"]) for r in observations],
                               [float(r["abs_f_error"]) for r in observations],
                               color=colors[method], s=8, alpha=.42)
            ax.set(xlabel="Compute time (s)", ylabel="Absolute error per spin", yscale="log")
        ax.legend(fontsize=7, frameon=False)
        fig.savefig(root/f"sampling-{kind}.pdf")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.5), sharey=True, layout="constrained")
    for dim, ax in enumerate(axes, start=2):
        for method in names:
            rows = sorted((r for r in summary if r["dim"] == dim and r["budget"] == "medium"
                           and r["method"] == method and r["beta"] <= .4), key=lambda r: r["beta"])
            ax.plot([r["beta"] for r in rows], [r["abs_f_error_mean"] for r in rows],
                    "o-", color=colors[method], label=names[method], ms=3)
            for r in rows:
                values = [float(v["abs_f_error"]) for v in groups[dim, "medium", r["beta"], method]]
                ax.scatter([r["beta"]]*len(values), values, color=colors[method], alpha=.4, s=8)
        ax.set(yscale="log", xlabel="Inverse temperature", title="3 × 3 square" if dim == 2 else "2 × 2 × 2 cube")
        ax.set_xticks([.1, .2, .3, .4])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Absolute error per spin")
    axes[1].legend(fontsize=8, frameon=False)
    fig.savefig(root/"dimensions.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--analyze-only", action="store_true")
    a = parser.parse_args()
    if not a.analyze_only:
        if a.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable")
        collect(a.out, a.device)
    analyze(a.out)


if __name__ == "__main__":
    main()
