"""有限训练集的最大似然拟合，测试集只用于评估。 / Fixed-data MLE and held-out evaluation."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .architecture_study import build, NETWORKS, SEEDS
from .denoise_study import X, H

SIZES = (64, 512, 4096)
BETAS = (.2, .4, .6)
CHECKS = (0, 10, 25, 50, 100, 200, 400, 600)


def samples(beta, seed):
    # 独立测试流，训练集按前缀嵌套。 / Independent test stream, nested training sets.
    train, test = [np.random.default_rng(s) for s in
                   np.random.SeedSequence([seed, round(beta*10)]).spawn(2)]
    p = torch.softmax(-beta*torch.tensor(H), 0)
    ids = train.choice(512, max(SIZES), p=p.numpy())
    held = test.choice(512, 8192, p=p.numpy())

    def freq(a):
        return torch.tensor(np.bincount(a, minlength=512), dtype=torch.double)/len(a)
    for n in SIZES:
        yield n, p, freq(ids[:n]), freq(held)


def log_density(model, x):
    # log sigmoid avoids saturation on rare, unseen states. / 在对数域计算稀有构型概率。
    return torch.nn.functional.logsigmoid(x * model(x)).flatten(1).sum(1)


def fit(name, seed, beta, p, train, test):
    torch.manual_seed(seed)
    model = build(name)
    assert isinstance(model.net[-1], torch.nn.Sigmoid)
    model.net[-1] = torch.nn.Identity()
    # The first conditional is fixed at 1/2, i.e. logit zero. / 首位概率固定为一半。
    model.x_hat_bias.zero_()
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    x = torch.tensor(X).reshape(-1, 1, 3, 3)
    # 同一构型的重复样本合并计数。 / Counts exactly implement the empirical loss.
    seen = train > 0
    for step in range(601):
        if step in CHECKS:
            with torch.no_grad():
                logq = log_density(model, x)
                q = logq.exp()
                assert torch.isfinite(logq).all() and abs(q.sum()-1) < 1e-9
                yield (step, int(seen.sum()), float(-train@logq/9),
                       float(-test@logq/9), float(-p@logq/9),
                       float(p@(p.log()-logq)/9), float(q@(logq-p.log())/(9*beta)),
                       float((p-q).abs().sum()/2))
        if step < 600:
            loss = -train[seen]@log_density(model, x[seen])/9
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


def main(out):
    torch.set_num_threads(1)
    with out.open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow('beta seed n network step unique train_nll test_nll population_nll forward_kl_per_site gap tv'.split())
        for seed in SEEDS:
            for beta in BETAS:
                for n, p, train, test in samples(beta, seed):
                    for name in NETWORKS:
                        rows = list(fit(name, seed, beta, p, train, test))
                        w.writerows((beta, seed, n, name, *row) for row in rows)
                        f.flush()
                        print(seed, beta, n, name, rows[-1], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
