"""使用边界 MPS 和单层 TNMCMC 构造 Ising 切片的条件提议。
Conditional Ising-plane proposals using boundary MPS and single-layer TNMCMC.
张量轴依次为链、左键、物理自旋、右键。收缩在输入设备上完成，局部缩放因子与自旋取值无关。
Axes: chain, left bond, physical spin, right bond. Contract on the input device.
Each local rescaling is independent of the spin value."""
import torch


def rescale(t):
    axes = tuple(range(1, t.ndim))
    return t / t.abs().amax(axes, keepdim=True).clamp_min(torch.finfo(t.dtype).tiny)


def compress(cores, chi):
    # 先做右规范化，使后续 SVD 对应施密特截断。 / Right canonicalization makes the subsequent SVD a Schmidt truncation.
    for i in range(len(cores)-1, 0, -1):
        a = cores[i]
        batch, left, _, right = a.shape
        q, r = torch.linalg.qr(a.reshape(batch, left, 2*right).transpose(1, 2))
        cores[i] = q.transpose(1, 2).reshape(batch, -1, 2, right)
        cores[i-1] = torch.einsum("blsr,bkr->blsk", cores[i-1], r)
    for i in range(len(cores)-1):
        a = cores[i]
        batch, left, _, right = a.shape
        mat = a.reshape(batch, 2*left, right)
        if min(2*left, right) > chi:
            # CUDA 的 QR 型 SVD 算法对近简并情形也能保持精度。 / CUDA's QR-based SVD driver is also accurate for near-degenerate factors.
            kwargs = {"driver": "gesvd"} if mat.is_cuda else {}
            u, s, vh = torch.linalg.svd(mat, full_matrices=False, **kwargs)
            q = u[:, :, :chi]
            r = s[:, :chi, None]*vh[:, :chi]
        else:
            q, r = torch.linalg.qr(mat)
        cores[i] = q.reshape(batch, left, 2, -1)
        cores[i+1] = torch.einsum("bkr,brst->bkst", r, cores[i+1])
    cores[-1] = rescale(cores[-1])
    return cores


class PlaneProposal:
    def __init__(self, field, horizontal, vertical, beta, chi):
        # 存储正方向上的键耦合，末行或末列的无效位置也保留。 / Couplings at positive-direction bonds, including unused last row/column.
        self.signs = field.new_tensor([-1, 1], dtype=torch.float64)
        self.vertical = vertical.double()*beta
        self.beta = beta
        signs = self.signs
        batch, height, width = field.shape
        self.rows = [None]*height
        for row in reversed(range(height)):
            cores = []
            for col in range(width):
                if row == height-1:
                    a = signs.new_ones(batch, 1, 2, 1)
                else:
                    interaction = self.vertical[row, col]*signs[:, None]*signs[None, :]
                    a = torch.einsum("xy,blyr->blxr", (interaction-interaction.max()).exp(), self.rows[row+1][col])
                left = ((beta*(horizontal[row, col-1]*signs[:, None]*signs-horizontal[row, col-1].abs())).exp()
                        if col else signs.new_ones(1, 2))
                right = (torch.eye(2, device=signs.device, dtype=signs.dtype)
                         if col+1 < width else signs.new_ones(2, 1))
                local = field[:, row, col, None].double()
                onsite = (beta*(local*signs-local.abs())).exp()
                a = torch.einsum("blsr,ps,sq,bs->blpsrq", a, left, right, onsite)
                cores.append(rescale(a.flatten(1, 2).flatten(-2)))
            self.rows[row] = compress(cores, chi)

    def visit(self, fixed=None):
        """用相同的归一化条件概率序列抽样或重放给定构型。 / Draw or replay exactly the same sequence of normalized conditionals."""
        batch = self.rows[0][0].size(0)
        logq = self.signs.new_zeros(batch)
        indices = torch.arange(batch, device=logq.device)
        plane = []
        for row, cores in enumerate(self.rows):
            if row:
                factors = (self.vertical[row-1]*plane[-1])[:, :, None]*self.signs
                factors = (factors-factors.amax(2, keepdim=True)).exp()
                weighted = [a*factors[:, j, None, :, None] for j, a in enumerate(cores)]
            else:
                weighted = cores
            right = [None]*(len(cores)+1)
            right[-1] = logq.new_ones(batch, 1)
            for col in reversed(range(len(cores))):
                right[col] = rescale(torch.einsum("blsr,br->bl", weighted[col], right[col+1]))
            left = logq.new_ones(batch, 1)
            spins = []
            for col, a in enumerate(weighted):
                weights = torch.einsum("bl,blsr,br->bs", left, a, right[col+1]).abs()
                # 即使截断很强，也要让两种自旋取值都有正概率。 / Keep both spins in the support even after severe truncation.
                norm = weights.sum(1)
                p = torch.where(norm > 0, weights[:, 1]/norm, 0.5).clamp(1e-12, 1-1e-12)
                up = torch.rand_like(p) < p if fixed is None else fixed[:, row, col] > 0
                logq += torch.where(up, p.log(), torch.log1p(-p))
                left = rescale(torch.einsum("bl,blr->br", left, a[indices, :, up.long(), :]))
                spins.append(self.signs[up.long()])
            plane.append(torch.stack(spins, 1))
        return torch.stack(plane, 1), logq


def plane_energy(s, field, horizontal, vertical):
    return (-(s*field).sum((1, 2))
            -(horizontal[:, :-1]*s[:, :, :-1]*s[:, :, 1:]).sum((1, 2))
            -(vertical[:-1]*s[:, :-1]*s[:, 1:]).sum((1, 2)))


class BoundarySampler:
    def __init__(self, bonds, chi):
        self.bonds = bonds
        self.chi = chi

    def update(self, plane, field, horizontal, vertical, beta):
        proposal = PlaneProposal(field, horizontal, vertical, beta, self.chi)
        return self.accept_proposal(proposal, plane, field, horizontal, vertical, beta)

    @staticmethod
    def accept_proposal(proposal, plane, field, horizontal, vertical, beta):
        candidate, log_new = proposal.visit()
        _, log_old = proposal.visit(plane)
        delta = plane_energy(candidate, field, horizontal, vertical) - plane_energy(plane, field, horizontal, vertical)
        log_accept = -beta*delta + log_old-log_new
        accept = torch.rand_like(log_accept).log() < log_accept
        plane.copy_(torch.where(accept[:, None, None], candidate, plane))
        return accept.float()

    def fixed_plane_sweep(self, grid, beta):
        """二维格点的外场固定，每轮可复用同一组 MPS。 / In 2D the exterior field is fixed, so every sweep uses the same MPS."""
        field = torch.zeros_like(grid)
        h, v = self.bonds[1], self.bonds[0]
        proposal = PlaneProposal(field, h, v, beta, self.chi)

        def sweep(plane, index):
            return self.accept_proposal(proposal, plane, field, h, v, beta)
        return sweep

    @torch.no_grad()
    def sweep(self, grid, beta, index):
        if grid.ndim == 3:
            return self.update(grid, torch.zeros_like(grid), self.bonds[1], self.bonds[0], beta)
        axis = index % 3
        planes = grid.movedim(axis+1, 1)
        across = self.bonds[axis].movedim(axis, 0)
        vertical, horizontal = [self.bonds[k].movedim(axis, 0) for k in range(3) if k != axis]
        accepted = grid.new_zeros(len(grid))
        for i in range(planes.size(1)):
            plane = planes[:, i]
            field = torch.zeros_like(plane)
            if i:
                field += planes[:, i-1]*across[i-1]
            if i+1 < planes.size(1):
                field += planes[:, i+1]*across[i]
            accepted += self.update(plane, field, horizontal[i], vertical[i], beta)
        return accepted/planes.size(1)
