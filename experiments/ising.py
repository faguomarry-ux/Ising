"""零外场铁磁模型，耦合 J=1，各方向均为开边界。
Zero-field ferromagnet with J=1 and open boundaries in every direction.
"""
import torch


def configurations(ids, sites):
    bits = (ids[:, None] >> torch.arange(sites, device=ids.device)) & 1
    return (2 * bits - 1).float()


def energy(spins, shape, boundary="open"):
    grid = spins.reshape(-1, *shape)
    total = spins.new_zeros(len(grid))
    for axis, length in enumerate(shape, start=1):
        pairs = grid.narrow(axis, 0, length - 1) * grid.narrow(axis, 1, length - 1)
        total -= pairs.flatten(1).sum(1)
        if boundary == "periodic":
            total -= (grid.select(axis, 0) * grid.select(axis, length-1)).reshape(len(grid), -1).sum(1)
    return total


def exact_reference(shape, betas, boundary="open"):
    """在 CPU 上分块枚举一次，仅对小系统计算精确参考值。
    Enumerate once on CPU in chunks. Limit reference work to small systems.
    """
    sites = shape.numel()
    if sites > 16:
        return {}
    energies = []
    for start in range(0, 1 << sites, 4096):
        ids = torch.arange(start, min(start + 4096, 1 << sites))
        energies.append(energy(configurations(ids, sites), shape, boundary))
    levels, counts = torch.cat(energies).unique(return_counts=True)
    levels = levels.double()
    reference = {}
    for beta in betas:
        log_weights = counts.double().log() - beta * levels
        reference[beta] = {
            "f": -log_weights.logsumexp(0).item() / (sites * beta),
            "e": (log_weights.softmax(0) @ levels).item() / sites,
        }
    return reference


def torus_free_energy(size, beta):
    """用 Kaufman 的四个扇区计算有限周期方格的每自旋自由能，取 J=1。
    Finite periodic square lattice, four Kaufman sectors, per spin, J=1.
    """
    import mpmath as mp
    with mp.workdps(60):
        k = mp.mpf(str(beta))
        s = mp.sinh(2*k)
        gammas = [2*k + mp.log(mp.tanh(k))]
        for r in range(1, 2*size):
            gammas.append(mp.acosh(s + 1/s - mp.cos(mp.pi*r/size)))
        sectors = [mp.fprod(2*fn(size*g/2) for g in gammas[parity::2])
                   for parity in (0, 1) for fn in (mp.cosh, mp.sinh)]
        sites = size**2
        logz = sites/2 * mp.log(2*s) + mp.log(sum(sectors)/2)
        return float(-logz/(sites*k))
