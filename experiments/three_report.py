"""汇总 Ising 三个问题的实验数据并绘图。
Summaries and figures for the three-question Ising report.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def save(root, name, columns, rows):
    with (root/(name+'.csv')).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def finish(fig, root, name):
    for ext in ('pdf', 'png'):
        fig.savefig(root/(name+'.'+ext), dpi=200)
    plt.close(fig)


def architectures(root):
    traces = defaultdict(list)
    for r in read(root/'architecture/curves.csv'):
        traces[r['network'], float(r['beta']), int(r['seed'])].append(
            [float(r[k]) for k in ('step', 'train_s', 'gap', 'tv')])
    assert len(traces) == 36
    groups = defaultdict(list)
    for (m, b, seed), trace in traces.items():
        a = np.array(trace)
        assert np.array_equal(a[:, 0], np.arange(601)) and np.all(np.diff(a[:, 1]) > 0)
        groups[m, b].append(a)
    summary = []
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.55), layout='constrained')
    for ax, b in zip(axes, (.2, .4, .6)):
        for m, label, color in [('linear', 'Single', '#14647e'), ('hidden', 'Dense-3', '#bc512b'),
                                ('conv', 'Conv-3', '#71519b')]:
            a = np.stack(groups[m, b])
            assert len(a) == 4
            final = a[:, -1, :]
            at = np.array([v[np.searchsorted(v[:, 1], .1, side='right')-1] for v in a])
            summary.append([m, b, final[:, 1].mean(), final[:, 2].mean(), final[:, 2].std(ddof=1),
                            final[:, 3].mean(), at[:, 0].mean(), at[:, 2].mean(), at[:, 2].std(ddof=1)])
            for v in a:
                ax.plot(v[1:, 1], np.maximum(v[1:, 2], 1e-14), lw=.45, alpha=.22, c=color)
            ax.plot(a[:, 1:, 1].mean(0), np.maximum(a[:, 1:, 2].mean(0), 1e-14),
                    lw=1.35, c=color, label=label)
        ax.axvline(.1, ls=':', lw=.8, color='.35')
        ax.set(xscale='log', yscale='log', xlabel='Training time (s)', title=f'β = {b}')
    axes[0].set_ylabel('Free energy gap per spin')
    axes[0].legend(frameon=False, fontsize=7)
    finish(fig, root, 'architecture-cost')
    save(root, 'architecture-summary', 'network beta seconds gap gap_sd tv steps_at_100ms gap_at_100ms sd_at_100ms', summary)


def paths(root):
    grouped, times = defaultdict(list), defaultdict(list)
    for r in read(root/'paths/paths.csv'):
        grouped[r['predictor'], r['method'], r['mode'], int(r['steps'])].append(
            [float(r[k]) for k in ('tv', 'energy_error', 'abs_mag_error', 'train_s')])
    for r in read(root/'paths/timings.csv'):
        times[r['method'], r['mode'], int(r['steps'])].append(1000*float(r['seconds']))
    assert len(grouped) == 66 and len(times) == 60
    summary = []
    for (p, m, a, k), obs in grouped.items():
        assert len(obs) == (1 if p == 'exact' else 4)
        ms = times.get((m, a, k)) if p == 'exact' else None
        assert p == 'mlp' or len(ms) == 4
        summary.append([p, m, a, k, *np.mean(obs, axis=0),
                        np.std(obs, axis=0, ddof=1)[0] if len(obs)>1 else '',
                        np.median(ms) if ms else ''])
    save(root, 'denoise-summary', 'predictor method mode steps tv energy_error abs_mag_error train_s tv_sd median_ms', summary)
    colors = ['#15607b', '#9a6721', '#047857', '#a54171']
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.65), layout='constrained')
    for ax, m, title in zip(axes, ('flow','diffusion'), ('Discrete flow matching','Reverse diffusion')):
        for i, (p, a, label) in enumerate([('exact','independent','Single'), ('exact','random','Random pair'),
                                          ('exact','maxcov','Max covariance'), ('mlp','independent','MLP, single')]):
            data = [row for row in summary if row[:3] == [p,m,a]]
            ax.plot([v[3] for v in data], [v[4] for v in data], marker='os^D'[i],
                    lw=1.15, ms=3, color=colors[i], label=label, ls='--' if i==3 else '-')
        ax.set(xscale='log', yscale='log', xlabel='Denoising steps', title=title)
        ax.set_xticks([1, 4, 16, 64], labels=['1','4','16','64'])
    axes[0].set_ylabel('Total variation distance')
    axes[1].legend(frameon=False, fontsize=6.5)
    finish(fig, root, 'denoising')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    root = parser.parse_args().out
    plt.rcParams.update({'font.size': 8, 'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.grid':True, 'grid.alpha':.17})
    assert len(read(root/'study/per-run.csv')) == 176
    architectures(root)
    paths(root)
