"""问题三：精确行收缩、双自旋联合去噪与学习得到的单点预测器。
Question 3. Exact row contraction, pair denoising and a learned one-site predictor.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .flow_study import channel, parallel_kernel, compare

BITS = ((np.arange(512)[:, None] >> np.arange(9)) & 1).astype(float)
X = 2*BITS-1
EDGES = [(i, i+d) for d in (1, 3) for i in range(9)
         if (d == 1 and i % 3 != 2) or (d == 3 and i < 6)]
I, J = np.array(EDGES).T
H = -(X[:, I]*X[:, J]).sum(1)
D = ((9-X@X.T)/2).astype(int)
BETA = .4
P = np.exp(-BETA*H)
P /= P.sum()
SEEDS = (101, 1009, 2027, 4099)


def contract(y, t, pairs=True):
    """精确收缩三行转移矩阵，返回单点均值与邻边协方差。
    Exact 3-row transfer matrices. Return single-site means and edge covariances.
    """
    r = X[:8, :3]
    w = np.exp(BETA*(r[:, :-1]*r[:, 1:]).sum(1) +
               np.arctanh(t)*(y.reshape(-1, 3, 3)@r.T))
    transfer = np.exp(BETA*(r@r.T))
    left = w[:, 0]@transfer
    right = w[:, 2]@transfer
    middle = w[:, 1]*left*right
    z = middle.sum(1)
    marginal = np.stack((w[:, 0]*((w[:, 1]*right)@transfer), middle,
                         w[:, 2]*((w[:, 1]*left)@transfer)), axis=1)/z[:, None, None]
    means = (marginal@r).reshape(-1, 9)
    if not pairs:
        return means, None
    horizontal = (marginal@(r[:, :-1]*r[:, 1:])).reshape(-1, 6)
    vertical = []
    for a, b in [(w[:, 0], w[:, 1]*right), (w[:, 1]*left, w[:, 2])]:
        pair = a[:, :, None]*transfer*b[:, None, :]/z[:, None, None]
        vertical.append(np.einsum('nab,ai,bi->ni', pair, r, r))
    return means, np.hstack([horizontal]+vertical)-means[:, I]*means[:, J]


def rates(method, t, u):
    # 给定 X 和 y，新自旋的条件均值是 offset*y + slope*X，因此二位协方差是原后验协方差的 slope² 倍。
    # Given X and y, the new mean is offset*y + slope*X, so the pair covariance scales by slope².
    if method == 'flow':
        slope = (u-t)/(1-t)
        return 1-slope, slope
    c = (1-t/u)/(1-t*t)
    return 1-c*(1+u*t), c*(u+t)


def propagate(q, method, t, u, means, cov, mode):
    offset, slope = rates(method, t, u)
    mean = offset*X+slope*means
    base = parallel_kernel((1-X*mean)/2, X, BITS)
    if mode == 'independent':
        return q@base
    # 二元联合概率等于边缘概率之积加上 sign_i sign_j Cov/4。
    # For a binary pair, add sign_i sign_j Cov/4 to the product of marginals.
    # 均匀随机选边时，对 12 条边的结果精确求平均。
    # Uniform random selection is integrated over all 12 edges exactly.
    best = np.argmax(np.abs(cov).round(12), axis=1)
    result = np.zeros_like(q)
    for k, (i, j) in enumerate(EDGES):
        rows = np.arange(512) if mode == 'random' else np.flatnonzero(best == k)
        if not len(rows):
            continue
        product = ((1+mean[rows, i, None]*X[:, i]) *
                   (1+mean[rows, j, None]*X[:, j]))
        corrected = base[rows]*(1+slope**2*cov[rows, k, None]*(X[:, i]*X[:, j])/product)
        assert corrected.min() > -1e-12
        np.testing.assert_allclose(corrected.sum(1), 1, atol=2e-12, rtol=0)
        result += q[rows]@corrected
    return result/len(EDGES) if mode == 'random' else result


def errors(q):
    np.testing.assert_allclose(q.sum(), 1, atol=2e-12, rtol=0)
    assert q.min() >= -1e-12
    return np.abs(q-P).sum()/2, abs((q-P)@H)/9, abs((q-P)@np.abs(X.sum(1)))/9


def learned(seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(10, 64), nn.SiLU(), nn.Linear(64, 64),
                          nn.SiLU(), nn.Linear(64, 9), nn.Tanh())
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    states = torch.tensor(X, dtype=torch.float32)
    weights = torch.tensor(P)
    start = perf_counter()
    for _ in range(3000):
        x = states[torch.multinomial(weights, 512, replacement=True)]
        t = torch.rand(512, 1)
        y = x*torch.where(torch.rand_like(x) < (1+t)/2, 1., -1.)
        prediction = model(torch.cat((y, t), 1))
        loss = (prediction-x).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    elapsed = perf_counter()-start

    @torch.no_grad()
    def predict(t):
        time = torch.full((512, 1), t)
        # 利用零场下整体翻转自旋的对称性。 / Enforce zero-field spin inversion symmetry.
        return ((model(torch.cat((states, time), 1)) -
                 model(torch.cat((-states, time), 1)))/2).double().numpy()
    return predict, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    baseline = {(k, m): tv for k, m, tv, _, _ in compare()}
    with (out/'paths.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('predictor seed steps method mode tv energy_error abs_mag_error train_s'.split())
        for seed in (0, *SEEDS):
            if seed:
                predict, train_s = learned(seed)
            else:
                train_s = 0.
            for steps in ((4, 16, 64) if seed else (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)):
                modes = ['independent'] if seed else ['independent', 'random', 'maxcov']
                paths = {(m, a): np.full(512, 1/512) for m in ('flow', 'diffusion') for a in modes}
                for j in range(steps):
                    t, u = j/steps, (j+1)/steps
                    if seed:
                        means, cov = predict(t), None
                    else:
                        means, cov = contract(X, t)
                        post = channel(t, D)*P
                        post /= post.sum(1, keepdims=True)
                        np.testing.assert_allclose(means, post@X, atol=1e-12, rtol=0)
                        np.testing.assert_allclose(cov+means[:, I]*means[:, J],
                                                   post@(X[:, I]*X[:, J]), atol=1e-12, rtol=0)
                    for m, a in paths:
                        paths[m, a] = propagate(paths[m, a], m, t, u, means, cov, a)
                for (m, a), q in paths.items():
                    stats = errors(q)
                    if not seed and a == 'independent' and (steps, m) in baseline:
                        assert abs(stats[0]-baseline[steps, m]) < 1e-12
                    writer.writerow(['mlp' if seed else 'exact', seed, steps, m, a, *stats, train_s])
                print(seed, steps, flush=True)
                f.flush()


if __name__ == '__main__':
    main()
