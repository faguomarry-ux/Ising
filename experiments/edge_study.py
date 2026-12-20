"""预测单点和边矩，精确传播与独立计时。 / Predict moments, propagate exactly and time sampling."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .denoise_study import X, I, J, P, SEEDS, rates, contract, propagate, errors

STEPS = (4, 16, 32, 64)
MODES = ('independent', 'maxcov')
METHODS = ('flow', 'diffusion')


def train(seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(10, 64), nn.SiLU(), nn.Linear(64, 64),
                        nn.SiLU(), nn.Linear(64, 21), nn.Tanh())
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    states = torch.tensor(X, dtype=torch.float32)
    targets = torch.cat([states, states[:, I]*states[:, J]], 1)
    weights = torch.tensor(P)
    start = perf_counter()
    curve = []
    for step in range(1, 3001):
        ids = torch.multinomial(weights, 512, replacement=True)
        x = states[ids]
        t = torch.rand(512, 1)
        y = x*torch.where(torch.rand_like(x) < (1+t)/2, 1., -1.)
        pred = net(torch.cat([y, t], 1))
        loss = (pred-targets[ids]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            curve.append((seed, step, loss.item(), perf_counter()-start))
    return net.eval(), curve


def project(m, second):
    # Fréchet bounds for each pair, not a global distribution. / 逐边保证四格概率非负。
    a, b = m[:, I], m[:, J]
    return np.clip(second, abs(a+b)-1, 1-abs(a-b))-a*b


@torch.no_grad()
def moments(net, y, t, pairs, hybrid=False):
    if net is None:
        return contract(y, t, pairs)
    # Odd magnetizations, even products. / 翻转对称化。
    inp = np.empty((2*len(y), 10), np.float32)
    inp[:len(y), :9], inp[len(y):, :9], inp[:, 9] = y, -y, t
    a, b = net(torch.from_numpy(inp)).double().numpy().reshape(2, len(y), 21)
    m = np.clip((a[:, :9]-b[:, :9])/2, -1+1e-7, 1-1e-7)
    c = project(m, (a[:, 9:]+b[:, 9:])/2) if pairs else None
    if hybrid:
        # 保留预测协方差，按精确单点边缘重新投影。 / Reproject with exact means.
        m = contract(y, t, False)[0]
        if pairs:
            c = project(m, c+m[:, I]*m[:, J])
    return m, c


def evaluate(net, k, hybrid=False):
    paths = {(method, mode): np.full(512, 1/512) for method in METHODS for mode in (('maxcov',) if hybrid else MODES)}
    mae = 0.
    for j in range(k):
        t, u = j/k, (j+1)/k
        m, c = moments(net, X, t, True, hybrid)
        if net is not None:
            ref = contract(X, t)[1]
            mae += np.abs(c-ref).mean()/k
        for key, q in paths.items():
            paths[key] = propagate(q, key[0], t, u, m, c, key[1])
    for key, q in paths.items():
        yield (*key, k, *errors(q), mae)


def draw(net, method, mode, k, rng, hybrid=False):
    rows = np.arange(512)
    y = rng.choice([-1., 1.], size=(512, 9))
    for j in range(k):
        m, c = moments(net, y, j/k, mode == 'maxcov', hybrid)
        a, b = rates(method, j/k, (j+1)/k)
        prob = (1+a*y+b*m)/2
        uniforms = rng.random(prob.shape)
        if c is not None:
            edge = np.argmax(np.abs(c).round(12), axis=1)
            i, h = I[edge], J[edge]
            p = prob[rows, i]
            den = np.where(uniforms[rows, i] < p, p, p-1)
            prob[rows, h] += b*b*c[rows, edge]/(4*den)
        assert prob.min() >= -1e-10 and prob.max() <= 1+1e-10
        y = np.where(uniforms < prob, 1., -1.)
    return y


def main(out):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    with (out/'quality.csv').open('x', newline='') as q, (out/'cost.csv').open('x', newline='') as c, (out/'training.csv').open('x', newline='') as f:
        quality, cost, training = map(csv.writer, (q, c, f))
        quality.writerow('seed predictor method mode steps tv energy_error abs_mag_error cov_mae'.split())
        cost.writerow('seed predictor method mode steps repeat ms'.split())
        training.writerow('seed step batch_mse cumulative_s'.split())
        for seed in SEEDS:
            model, curve = train(seed)
            training.writerows(curve)
            f.flush()
            choices = {'exact': None, 'learned': model, 'hybrid': model}
            cases = [(p, m, a, k) for p in choices for m in METHODS for a in MODES for k in STEPS
                     if p != 'hybrid' or a == 'maxcov']
            for p, net in choices.items():
                for k in STEPS:
                    if p != 'exact' or seed == SEEDS[0]:
                        for row in evaluate(net, k, p == 'hybrid'):
                            quality.writerow([seed if net is not None else 0, p, *row])
                for a in MODES:
                    draw(net, 'flow', a, 4, np.random.default_rng(0), p == 'hybrid')
            q.flush()
            for repeat in range(5):
                order = np.random.default_rng([seed, repeat])
                for idx in order.permutation(len(cases)):
                    p, m, a, k = cases[idx]
                    rng = np.random.default_rng([seed, repeat])
                    start = perf_counter()
                    draw(choices[p], m, a, k, rng, p == 'hybrid')
                    cost.writerow([seed, p, m, a, k, repeat, 1000*(perf_counter()-start)])
                c.flush()
            print('finished', seed, curve[-1], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    main(parser.parse_args().out)
