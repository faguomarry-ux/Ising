"""对较窄的格点，用对数域行转移矩阵构造集体提议。
Small-width collective proposals via log-space row transfer matrices.
"""
import torch

from .ising import configurations


class SliceSampler:
    def __init__(self, width, device):
        if width > 8:
            raise ValueError("Dense row transfers are limited to width <= 8.")
        self.rows = configurations(torch.arange(1 << width, device=device), width).double()
        self.horizontal = (self.rows[:, :-1] * self.rows[:, 1:]).sum(1)
        self.vertical = self.rows @ self.rows.T

    def messages(self, field, proposal_beta):
        # 场项为切片外紧邻的固定自旋之和。
        # field is the sum of the fixed neighbours just outside the plane.
        onsite = proposal_beta * (field.double() @ self.rows.T + self.horizontal)
        transfer = proposal_beta * self.vertical
        forward = [onsite[:, 0]]
        for i in range(1, field.shape[1]):
            weights = forward[-1][:, :, None] + transfer
            forward.append(onsite[:, i] + torch.logsumexp(weights, dim=1))
        return forward, transfer

    def propose(self, field, proposal_beta):
        forward, transfer = self.messages(field, proposal_beta)
        sampled = []
        logits = forward[-1]
        for i in reversed(range(len(forward))):
            index = torch.multinomial(logits.softmax(1), 1).squeeze(1)
            sampled.append(self.rows[index])
            if i:
                logits = forward[i-1] + transfer[index]
        return torch.stack(sampled[::-1], dim=1).to(field.dtype)

    @staticmethod
    def plane_energy(plane, field):
        horizontal = (plane[:, :, 1:] * plane[:, :, :-1]).sum((1, 2))
        vertical = (plane[:, 1:] * plane[:, :-1]).sum((1, 2))
        return -horizontal - vertical - (plane * field).sum((1, 2))

    def update(self, plane, field, beta, proposal_scale):
        proposal_beta = proposal_scale * beta
        candidate = self.propose(field, proposal_beta)
        delta = self.plane_energy(candidate, field) - self.plane_energy(plane, field)
        # 固定边界对应的归一化因子在新旧提议概率比中抵消。
        # The fixed-boundary normalizer cancels from q(old)/q(new).
        log_ratio = -(beta - proposal_beta) * delta.double()
        accept = torch.rand_like(log_ratio).log() < log_ratio
        plane.copy_(torch.where(accept[:, None, None], candidate, plane))
        return accept

    def sweep(self, grid, beta, scale, sweep_index):
        if grid.ndim == 3:  # 二维更新覆盖整个格点系统。 / In 2D the update covers the entire lattice.
            return self.update(grid, torch.zeros_like(grid), beta, scale).float()
        # 三维每轮沿一个轴遍历所有切片，并在轮次之间轮换轴向。
        # In 3D one sweep visits every plane along one axis; rotate axes by sweep.
        planes = grid.movedim(1 + sweep_index % 3, 1)
        accepted = grid.new_zeros(len(grid))
        for i in range(planes.size(1)):
            plane = planes[:, i]
            field = torch.zeros_like(plane)
            if i:
                field += planes[:, i-1]
            if i + 1 < planes.size(1):
                field += planes[:, i+1]
            accepted += self.update(plane, field, beta, scale)
        return accepted / planes.size(1)
