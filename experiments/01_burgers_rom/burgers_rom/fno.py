"""
Fourier neural operator (FNO, Li et al. 2021) as a learned time stepper u(t) -> u(t + stride * dt).

Each layer is v <- gelu(W v + F^-1[R_k F v]), where R_k is a learned complex matrix on the lowest `modes` Fourier
modes and W a pointwise linear map; the pointwise path plus the nonlinearity generate the high wavenumbers of a shock
that the truncated spectral path cannot. The input is u alone (no x coordinate), so the network is translation
equivariant like Burgers itself. The step predicts the increment, and training unrolls `unroll` steps so the loss sees
the network's own errors, as in an autoregressive rollout. Trained on the FOM trajectories at the training
parameters, sampled on every `subsample`-th grid point: the network works on that coarser grid, and its predictions are
compared with the FOM sampled there.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


class SpectralConv(nn.Module):
    def __init__(self, width: int, modes: int):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(width, width, modes, dtype=torch.cfloat) / (width * width))

    def forward(self, v):  # v: (batch, width, n)
        vk = torch.fft.rfft(v)
        out = torch.zeros_like(vk)
        out[..., : self.modes] = torch.einsum("bik,iok->bok", vk[..., : self.modes], self.weight)
        return torch.fft.irfft(out, n=v.shape[-1])


class FNO1d(nn.Module):
    def __init__(self, width: int = 64, modes: int = 32, n_layers: int = 4):
        super().__init__()
        self.lift = nn.Conv1d(1, width, 1)
        self.spectral = nn.ModuleList([SpectralConv(width, modes) for _ in range(n_layers)])
        self.pointwise = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(n_layers)])
        self.project = nn.Sequential(nn.Conv1d(width, 128, 1), nn.GELU(), nn.Conv1d(128, 1, 1))

    def forward(self, u):  # u: (batch, n) -> u at the next step
        v = self.lift(u[:, None])
        for spectral, pointwise in zip(self.spectral, self.pointwise):
            v = nn.functional.gelu(spectral(v) + pointwise(v))
        return u + self.project(v)[:, 0]


@dataclass
class FNOStepper:
    width: int = 32
    modes: int = 32
    n_layers: int = 4
    stride: int = 5  # snapshots per step
    subsample: int = 4  # grid points per network grid point
    unroll: int = 2  # steps per training window
    epochs: int = 8
    batch_size: int = 32
    lr: float = 2e-3
    seed: int = 0

    def __post_init__(self):
        torch.manual_seed(self.seed)
        self.net = FNO1d(self.width, self.modes, self.n_layers)
        self.losses: list[float] = []

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def fit(self, u: np.ndarray) -> "FNOStepper":
        """Train on trajectories u (batch, n_time, n): windows of unroll + 1 states, stride snapshots apart."""
        span = self.stride * self.unroll
        starts = [(b, t) for b in range(u.shape[0]) for t in range(u.shape[1] - span)]
        data = torch.tensor(u[..., :: self.subsample], dtype=torch.float32)
        rng = np.random.default_rng(self.seed)
        n_batches = len(starts) // self.batch_size
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs * n_batches)
        self.net.train()
        for _ in range(self.epochs):
            order = rng.permutation(len(starts))
            total = 0.0
            for i in range(n_batches):
                idx = [starts[j] for j in order[i * self.batch_size : (i + 1) * self.batch_size]]
                window = torch.stack([data[b, t : t + span + 1 : self.stride] for b, t in idx])
                v, loss = window[:, 0], 0.0
                for step in range(1, self.unroll + 1):
                    v = self.net(v)
                    target = window[:, step]
                    loss = loss + ((v - target).norm(dim=-1) / target.norm(dim=-1)).mean()
                loss = loss / self.unroll
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                total += loss.item()
            self.losses.append(total / n_batches)
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, u0: np.ndarray, n_time: int) -> np.ndarray:
        """Autoregressive rollout from u0 (batch, n): states (batch, n_steps + 1, n / subsample) at every stride-th
        snapshot, n_steps = (n_time - 1) // stride, on the network grid."""
        v = torch.tensor(u0[..., :: self.subsample], dtype=torch.float32)
        out = [v]
        for _ in range((n_time - 1) // self.stride):
            v = self.net(v)
            out.append(v)
        return torch.stack(out, dim=1).numpy().astype(float)
