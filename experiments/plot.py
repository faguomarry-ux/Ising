"""用一组或多组参数相容的温度扫描结果生成报告中的两幅图。
Generate the two report figures from one or more compatible scans.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--beta", type=float, required=True, help="Fixed beta for the cost comparison")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scans = []
    signature = None
    for path in args.runs:
        config = json.loads((path/"config.json").read_text(encoding="utf-8"))
        settings = tuple(config[k] for k in ("dim", "size", "betas", "device_used", "gpu", "threads", "boundary", "coupling"))
        if signature is not None and signature != settings:
            parser.error("compare runs with matching lattice, temperature grid, device and threads")
        signature = settings
        if args.beta not in config["betas"] or config["sites"] > 16:
            parser.error("cost comparison requires the requested beta and an available exact reference")
        with (path/"summary.csv").open(encoding="utf-8") as stream:
            chi = config.get("bond_dim")
            tn_label = f"TN MPS (chi={chi})" if chi is not None else f"TN dense (scale={config['proposal_scale']:g})"
            scans.append((path.name, tn_label, list(csv.DictReader(stream))))

    tau_fig, tau_ax = plt.subplots(layout="constrained")
    cost_fig, cost_ax = plt.subplots(layout="constrained")
    styles = {"van": ("VAN", "C0", "o"), "tn": ("TN slice", "C1", "s")}
    for name, tn_label, records in scans:
        for method, (label, color, marker) in styles.items():
            rows = sorted((r for r in records if r["method"] == method), key=lambda r: float(r["T"]))
            if not rows:
                continue
            label = tn_label if method == "tn" else label
            tag = label if len(scans) == 1 else f"{label} ({name})"
            tau_ax.plot([float(r["T"]) for r in rows], [float(r["tau"]) for r in rows],
                        color=color, marker=marker, label=tag)
            target = next((r for r in rows if float(r["beta"]) == args.beta), None)
            if target is None:
                parser.error(f"incomplete scan: {name}, {method}, beta={args.beta}")
            cost_ax.scatter(float(target["free_energy_cost_s"]), float(target["abs_f_error"]),
                            color=color, marker=marker, label=tag)
    tau_ax.axhline(0.5, ls=":", color="0.4", label="Independent draws")
    tau_ax.set(xlabel="Temperature (J / kB)", ylabel="Energy autocorrelation time (draws or sweeps)")
    cost_ax.set(xlabel="Total compute time (s)", ylabel="Absolute free-energy error per spin",
                title=f"Inverse temperature = {args.beta:g}")
    args.out.mkdir(parents=True, exist_ok=True)
    for fig, ax, filename in [(tau_fig, tau_ax, "sampling-tau.pdf"),
                              (cost_fig, cost_ax, "sampling-cost.pdf")]:
        ax.legend()
        fig.savefig(args.out/filename)
        plt.close(fig)


if __name__ == "__main__":
    main()
