"""测量生成一批样本的实际耗时，计时循环不枚举构型。
Measure actual wall time to generate a batch; no enumeration in the timed loop.
"""
from pathlib import Path
import argparse
import csv
from time import perf_counter

import numpy as np

from .denoise_study import contract, rates, I, J, SEEDS


def sample(method, mode, steps, rng, size=512):
    y = rng.choice([-1., 1.], size=(size, 9))
    rows = np.arange(size)
    for j in range(steps):
        t, u = j/steps, (j+1)/steps
        means, cov = contract(y, t, mode != 'independent')
        offset, slope = rates(method, t, u)
        prob = (1+offset*y+slope*means)/2
        uniforms = rng.random(prob.shape)
        if mode != 'independent':
            edge = (rng.integers(len(I), size=size) if mode == 'random'
                    else np.argmax(np.abs(cov).round(12), axis=1))
            i, k = I[edge], J[edge]
            pi = prob[rows, i]
            # 自旋取正负一时，用协方差计算给定 A 为正时 B 为正的条件概率。
            # P(B+ | A+) = P(B+) + Cov(A,B)/(4 P(A+)), for spins +/-1.
            denominator = np.where(uniforms[rows, i] < pi, pi, pi-1)
            prob[rows, k] += slope**2*cov[rows, edge]/(4*denominator)
        assert prob.min() >= -1e-12 and prob.max() <= 1+1e-12
        y = np.where(uniforms < prob, 1., -1.)
    return y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    cases = [(m, a, k) for m in ('flow', 'diffusion')
             for a in ('independent', 'random', 'maxcov')
             for k in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)]
    for mode in ('independent', 'random', 'maxcov'):
        sample('flow', mode, 3, np.random.default_rng(0))
    with (out/'timings.csv').open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow('method mode steps seed seconds batch mean_abs_m'.split())
        for seed in SEEDS:
            for n in np.random.default_rng(seed).permutation(len(cases)):
                m, a, k = cases[n]
                rng = np.random.default_rng(seed)
                start = perf_counter()
                y = sample(m, a, k, rng)
                w.writerow([m, a, k, seed, perf_counter()-start, len(y), abs(y.mean(1)).mean()])
            f.flush()


if __name__ == '__main__':
    main()
