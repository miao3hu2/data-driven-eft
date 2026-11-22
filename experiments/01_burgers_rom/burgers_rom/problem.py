"""
The test problem: viscous Burgers u_t + (u^2/2)_x = nu u_xx on [0, 2 pi), periodic, at low viscosity, started from a
three-parameter family of smooth initial states that steepen into shocks.

    u0(x; a, b, c) = c + a sin(x) + b cos(2x)

a sets the steepening (a shock forms near t = 1/max(-u0')), b adds a second wave (two shocks that may merge), and the
mean c moves the shocks at speed c: the shock position depends on the parameters, which is the hard case for a fixed
linear basis. The full-order model (FOM) is the pseudo-spectral RK4 solver core.data.burgers.Burgers from src.
"""

import time
from dataclasses import dataclass

import numpy as np
from core.data.burgers import Burgers

PARAMETER_RANGES = {"a": (0.8, 1.2), "b": (0.0, 0.5), "c": (-0.5, 0.5)}


@dataclass(frozen=True)
class Problem:
    n: int = 1024  # grid points: resolves the shock width ~ nu / jump (checked against n = 2048 to 3e-5)
    nu: float = 0.01
    t_end: float = 2.0
    dt: float = 0.01  # time between snapshots
    h: float = 1e-3  # RK4 step of the FOM

    @property
    def fom(self) -> Burgers:
        return Burgers(n=self.n, nu=self.nu, dt=self.dt, n_time=self.n_time, h=self.h)

    @property
    def n_time(self) -> int:
        return round(self.t_end / self.dt) + 1

    @property
    def x(self) -> np.ndarray:
        return 2 * np.pi * np.arange(self.n) / self.n

    @property
    def times(self) -> np.ndarray:
        return np.arange(self.n_time) * self.dt

    @property
    def k(self) -> np.ndarray:
        return self.fom.k

    def initial_states(self, mu: np.ndarray) -> np.ndarray:
        """u0 for parameters mu = (a, b, c) of shape (batch, 3): (batch, n)."""
        a, b, c = (mu[:, i : i + 1] for i in range(3))
        return c + a * np.sin(self.x) + b * np.cos(2 * self.x)

    def solve(self, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """FOM states and exact time derivatives at the snapshots: (batch, n_time, n) each."""
        return self.fom.solve(self.initial_states(mu))

    @property
    def advection_symbol(self) -> np.ndarray:
        """Fourier symbol of advection on the rfft modes."""
        k = np.abs(self.k[: self.n // 2 + 1])
        return -0.5j * k * (k < (2 / 3) * np.abs(self.k).max())

    @property
    def diffusion_symbol(self) -> np.ndarray:
        return -self.nu * np.abs(self.k[: self.n // 2 + 1]) ** 2

    def advection(self, w: np.ndarray, axis: int = -1) -> np.ndarray:
        """-(w/2)_x with the solver's 2/3 dealiasing, for a product w = u u (or u_i u_j) along axis."""
        return self._apply_symbol(self.advection_symbol, w, axis)

    def diffusion(self, u: np.ndarray, axis: int = -1) -> np.ndarray:
        """nu u_xx along axis."""
        return self._apply_symbol(self.diffusion_symbol, u, axis)

    def rhs(self, u: np.ndarray) -> np.ndarray:
        """du/dt = advection(u u) + diffusion(u) for states u (..., n): the operator the FOM integrates."""
        return self.advection(u * u) + self.diffusion(u)

    @staticmethod
    def _apply_symbol(symbol: np.ndarray, f: np.ndarray, axis: int) -> np.ndarray:
        shape = [1] * f.ndim
        shape[axis] = len(symbol)
        return np.fft.irfft(symbol.reshape(shape) * np.fft.rfft(f, axis=axis), n=f.shape[axis], axis=axis)


def sample_parameters(seed: int, n_samples: int) -> np.ndarray:
    """Uniform draws from PARAMETER_RANGES: (n_samples, 3) columns (a, b, c)."""
    rng = np.random.default_rng(seed)
    low, high = np.array(list(PARAMETER_RANGES.values())).T
    return low + (high - low) * rng.random((n_samples, 3))


def relative_error(u_approx: np.ndarray, u_true: np.ndarray, axis=(-2, -1)) -> np.ndarray:
    """||u_approx - u_true|| / ||u_true|| over the given axes (default: space-time of each trajectory)."""
    return np.linalg.norm(u_approx - u_true, axis=axis) / np.linalg.norm(u_true, axis=axis)


def relative_error_in_time(u_approx: np.ndarray, u_true: np.ndarray) -> np.ndarray:
    """Relative L2 error in space at each snapshot, averaged over the trajectories: (n_time,)."""
    return relative_error(u_approx, u_true, axis=-1).mean(axis=0)


def timed(fn, *args, **kwargs):
    """(fn(*args, **kwargs), wall-clock seconds)."""
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - start
