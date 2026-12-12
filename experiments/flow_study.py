"""枚举 3×3 开边界 Ising 模型的有限步二元去噪过程。
Enumerate finite-step binary denoising on the open 3x3 Ising model.
"""
import csv
from pathlib import Path
import numpy as np


def channel(rho, distance):
    return ((1-rho)/2)**distance * ((1+rho)/2)**(9-distance)


def parallel_kernel(flip, signs, bits):
    """第 y 行是下一步九个自旋的乘积分布。
    Row y gives a product distribution on the next nine spins.
    """
    plus = np.where(signs == 1, 1-flip, flip)
    assert np.all((plus > 0) & (plus < 1))
    logp = np.log(plus) @ bits.T + np.log1p(-plus) @ (1-bits).T
    kernel = np.exp(logp)
    np.testing.assert_allclose(kernel.sum(1), 1, atol=2e-13, rtol=0)
    return kernel


def compare(beta=0.4):
    bits = ((np.arange(512)[:, None] >> np.arange(9)) & 1).astype(float)
    x = 2*bits-1
    grid = x.reshape(-1, 3, 3)
    energy = -sum((grid.take([0,1], axis=a)*grid.take([1,2], axis=a)).sum((1,2))
                  for a in (1,2))
    target = np.exp(-beta*energy)
    target /= target.sum()
    distance = ((9-x @ x.T)/2).astype(int)
    uniform = np.full(512, 1/512)
    for steps in (1, 2, 4, 8, 16, 32, 64):
        q = {name: uniform.copy() for name in ('flow', 'diffusion')}
        for j in range(steps):
            t, s = j/steps, (j+1)/steps
            joint = channel(t, distance)*target[None, :]
            p = joint.sum(1)
            alignment = x*(joint @ x)/p[:, None]
            flip = {'flow': (s-t)*(1-alignment)/(2*(1-t)),
                    'diffusion': (1-t/s)*(1+s*t-(s+t)*alignment)/(2*(1-t*t))}
            # 用完整构型的精确反向转移核独立核对结果。
            # Independent check via exact reverse transition on whole configurations.
            ps = channel(s, distance) @ target
            reverse = channel(t/s, distance)*ps[None, :]/p[:, None]
            np.testing.assert_allclose(p @ reverse, ps, atol=1e-13, rtol=0)
            np.testing.assert_allclose((1-x*(reverse @ x))/2, flip['diffusion'], atol=2e-12, rtol=0)
            for name in q:
                q[name] = q[name] @ parallel_kernel(flip[name], x, bits)
        for name, prob in q.items():
            if steps == 1 or beta == 0:
                np.testing.assert_allclose(prob, uniform, atol=1e-13, rtol=0)
            np.testing.assert_allclose(prob.sum(), 1, atol=1e-12, rtol=0)
            yield (steps, name, np.abs(prob-target).sum()/2, prob@energy/9,
                   abs((prob-target)@energy)/9)


if __name__ == '__main__':
    out = Path('results/flow-study')
    out.mkdir(parents=True, exist_ok=True)
    rows = list(compare())
    with (out/'errors.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['steps','method','tv','energy_per_spin','abs_energy_error'])
        w.writerows(rows)
    for row in rows:
        print(*row)
