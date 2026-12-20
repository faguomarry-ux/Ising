"""核对扩展实验并从逐次结果生成图表。 / Validate raw runs and regenerate figures."""
import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean, stdev, median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('benchmarks/extended')
SEEDS = [101, 1009, 2027, 4099]
MODELS = ['linear', 'hidden', 'conv']
SIZES = [64, 512, 4096]
CHECKS = [0, 10, 25, 50, 100, 200, 400, 600]
STEPS = [4, 16, 32, 64]
CASES = [('exact', 'independent'), ('exact', 'maxcov'), ('learned', 'independent'),
         ('learned', 'maxcov'), ('hybrid', 'maxcov')]
LABELS = ['Exact / single', 'Exact / pair', 'MLP / single', 'MLP / pair', 'Hybrid / pair']
COLORS = ['#1b608b', '#10927e', '#92609f', '#d35524', '#825c25']


def read(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (ROOT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def values(rows, key):
    a = [float(x[key]) for x in rows]
    assert np.isfinite(a).all()
    return a


def export(fig, name):
    for ext in ['pdf', 'png']:
        fig.savefig(ROOT/(name+'.'+ext), dpi=180, bbox_inches='tight')
    plt.close(fig)


def generalization():
    raw = read('heldout.csv')
    assert len(raw) == 864
    groups = {}
    for b, n, m, k in product([.2, .4, .6], SIZES, MODELS, CHECKS):
        part = [r for r in raw if (float(r['beta']), int(r['n']), r['network'], int(r['step'])) == (b,n,m,k)]
        assert sorted(int(r['seed']) for r in part) == SEEDS
        row = dict(beta=b, n=n, network=m, step=k)
        for field in ['train_nll','test_nll','population_nll','forward_kl_per_site','gap','tv']:
            v = values(part, field)
            row[field] = mean(v)
            row[field+'_sd'] = stdev(v)
        groups[b,n,m,k] = row
    save('generalization-summary.csv', list(groups.values()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), layout='constrained')
    for m, label, color in zip(MODELS, ['Linear', 'Dense (3)', 'Conv (3)'], COLORS):
        for field, ls in [('train_nll','--'), ('test_nll','-')]:
            axes[0].plot(CHECKS, [groups[.4,64,m,k][field] for k in CHECKS],
                         ls, color=color, marker='.', ms=5)
        axes[1].plot([str(n) for n in SIZES], [groups[.4,n,m,600]['forward_kl_per_site'] for n in SIZES],
                     'o-', color=color, label=label, ms=4)
    axes[0].set(title='64 draws   /   train (dashed) and test (solid)', xlabel='Adam updates',
                ylabel='NLL per spin (nats)')
    axes[1].set(title='Population error after 600 updates', xlabel='Training draws',
                ylabel='KL(p || q) per spin', yscale='log')
    axes[1].legend(frameon=False)
    export(fig, 'generalization')


def edges():
    q, c, train = [read(f) for f in ['quality.csv', 'cost.csv', 'training.csv']]
    assert (len(q), len(c), len(train)) == (112, 800, 120)
    assert sorted((int(r['seed']),int(r['step'])) for r in train) == list(product(SEEDS,range(100,3001,100)))
    with Path('benchmarks/three-questions/denoise-summary.csv').open() as f:
        old = list(csv.DictReader(f))
    groups = {}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.45), sharey=True)
    for ax, method in zip(axes, ['flow','diffusion']):
        for j, (p, mode) in enumerate(CASES):
            points = []
            for k in STEPS:
                def match(r):
                    return (r['method'], r['predictor'], r['mode'], int(r['steps'])) == (method,p,mode,k)
                a, t = list(filter(match,q)), list(filter(match,c))
                assert sorted(int(x['seed']) for x in a) == ([0] if p == 'exact' else SEEDS)
                assert sorted((int(x['seed']),int(x['repeat'])) for x in t) == list(product(SEEDS,range(5)))
                if p == 'exact':
                    ref, = filter(match, old)
                    for key in ['tv', 'energy_error', 'abs_mag_error']:
                        assert abs(float(ref[key])-float(a[0][key])) < 1e-11
                row = dict(method=method, predictor=p, mode=mode, steps=k)
                for field in ['tv','energy_error','abs_mag_error','cov_mae']:
                    v = values(a,field)
                    row[field] = mean(v)
                    row[field+'_sd'] = stdev(v) if len(v)>1 else ''
                ms = values(t,'ms')
                row.update(ms=median(ms), q25_ms=np.percentile(ms,25), q75_ms=np.percentile(ms,75))
                groups[method,p,mode,k] = row
                points.append((row['ms'],row['tv']))
            ax.plot(*zip(*points), marker='os^Dv'[j], color=COLORS[j], ms=4, label=LABELS[j])
        ax.set(xscale='log', yscale='log', xlabel='Median ms per 512 draws',
               title='Discrete flow matching' if method=='flow' else 'Reverse diffusion')
    axes[0].set_ylabel('Total variation')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=5, loc='upper center', frameon=False)
    fig.subplots_adjust(top=.77, bottom=.17, wspace=.10)
    save('edge-summary.csv', list(groups.values()))
    export(fig, 'edge-cost')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    ROOT = parser.parse_args().root
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .18, 'font.size': 9})
    generalization()
    edges()
