"""问题二：在 3×3 开边界方格上通过精确求和训练变分模型。
Question 2. Exact variational training on the open 3 x 3 square.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import torch

from .ising import energy
from .wu_models.made import MADE
from .wu_models.pixelcnn import PixelCNN


NETWORKS = {'linear': (MADE, 1, 1), 'hidden': (MADE, 3, 4), 'conv': (PixelCNN, 3, 8)}
SEEDS = (101, 1009, 2027, 4099)


def build(name):
    cls, depth, width = NETWORKS[name]
    return cls(L=3, net_depth=depth, net_width=width, half_kernel_size=1,
               res_block=False, bias=True, z2=False, x_hat_clip=0,
               epsilon=0, final_conv=False).double()


def train(name, seed, beta, steps=600):
    torch.manual_seed(seed)
    model = build(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    bits = ((torch.arange(512)[:, None] >> torch.arange(9)) & 1).double()
    x = (2*bits-1).reshape(-1, 1, 3, 3)
    target = (-beta*energy(x, (3, 3))).reshape(-1).log_softmax(0)
    assert target.shape == (512,)
    count = sum(p.numel() for p in model.parameters())
    elapsed = 0.
    for step in range(steps+1):
        start = perf_counter()
        logq = model.log_prob(x)
        q = logq.exp()
        gap = (q*(logq-target)).sum()/(9*beta)
        if step < steps:
            optimizer.zero_grad(set_to_none=True)
            gap.backward()
            optimizer.step()
        dt = perf_counter()-start
        with torch.no_grad():
            assert abs(q.sum().item()-1) < 1e-10 and gap.item() > -1e-12
            yield (name, beta, seed, count, step, elapsed, gap.item(),
                   .5*(q-target.exp()).abs().sum().item())
        elapsed += dt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    for name in NETWORKS:
        list(train(name, 42, .4, 5))
    with (out/'curves.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('network beta seed parameters step train_s gap tv'.split())
        for k, seed in enumerate(SEEDS):
            for j, beta in enumerate((.2, .4, .6)):
                order = list(NETWORKS)
                shift = (k+j) % 3
                for name in order[shift:]+order[:shift]:
                    rows = list(train(name, seed, beta))
                    writer.writerows(rows)
                    f.flush()
                    print(*rows[-1], flush=True)


if __name__ == '__main__':
    main()
