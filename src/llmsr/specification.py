"""
The problem LLM-SR is given: data of a coarse-grained field, and the fixed skeleton of its evolution law, the
Mori-Zwanzig equation of the Koopman observables the LLM writes.

LLM-SR's specification holds the function the LLM evolves, equation(x, v, params), and the evaluation that fits its
params to the data (BFGS) and scores it (minus the MSE). Here the LLM evolves observables(u, dx) -> [O_1(u), ...], and
the equation they enter is always the Mori-Zwanzig equation of g = (u, O_1(u), ..., O_p(u)),

    g_k(t+1) = sum_{l < n_lags} Omega^(l)(k) g_k(t-l),

per Fourier mode k of the coarse grid, with the kernels Omega fitted from the two-time correlations of g
(core.inference.mori_kernels: the role of BFGS).

The score is how nearly invariant span(g) is: the kernels of an exactly invariant subspace are the same whatever the
trajectories they are fitted on. The data come from several distributions of initial states (amplitude and spectral
peak); per distribution, two independent samples a and b are fitted and a third, the probe, is only used as input. Two
kernels are compared by their action on the same states, the probe states g(t-l) of every distribution pooled, row by
row: in the row of observable i, relative to the step of that observable there,

    d_i(A, B) = |sum_l (Omega_A^(l) - Omega_B^(l)) g(t-l)|_i / |g_i(t+1) - g_i(t)|

Directions of the observables the data never visit weigh nothing, so redundant observables cannot hide anything. Two
fits always differ by their fitting noise; the noise of one distribution is d_i between its samples a and b. What is
left after the noise in row i is

    D_i = sqrt( mean over pairs A != B of d_i(A_a, B_a)^2  -  mean over A of d_i(A_a, A_b)^2 ),

and the score is minus the worst row, -max_i D_i: the span is as invariant as its least invariant observable. It is 0
when the kernels are the same on every distribution up to the noise. Unlike a ratio, D_i does not depend on the number
of trajectories. Each observable is scaled by one factor shared by every set, so units do not matter.

Row by row, and the worst row, because observables the data cannot predict (sin(1000 u), say) would otherwise game the
score: pooled over the rows, their large steps swamp the denominator and their poorly determined fits swamp the
difference with noise, and the score of u, sin(a u) for five values of a reached 0. Row by row, such a row is
indistinguishable between distributions (D_i near 0) and the u row, always among the rows, still sets the score.
"""

import itertools
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from core.data.polynomial_pde import PolynomialPDE
from core.evaluation.environment import coarse
from core.inference.mori_kernels import memory_kernels, two_time_correlations

MAX_OBSERVABLES = 10  # observables besides u, as LLM-SR's MAX_NPARAMS bounds the parameters

# The code above the evolved function in the prompt, executed before it: LLM-SR's specification starts with its imports.
# `np` is given to the function; nothing else can be imported (sandbox.py).
PREAMBLE = '''\
import numpy as np


def derivative(f: np.ndarray, dx: float, order: int = 1) -> np.ndarray:
    """The order-th x-derivative of f, periodic in x (the last axis) with grid spacing dx, computed spectrally."""
    k = 2 * np.pi * np.fft.fftfreq(f.shape[-1], d=dx)
    return np.real(np.fft.ifft((1j * k) ** order * np.fft.fft(f, axis=-1), axis=-1))'''

NAME = "observables"  # the evolved function
SIGNATURE = "(u: np.ndarray, dx: float) -> list[np.ndarray]"
DOCSTRING = f'''"""Koopman observables O_1(u), ..., O_p(u) of the field, besides u itself, which is always included.

    The evolution law is the Mori-Zwanzig equation of g = (u, O_1(u), ..., O_p(u)): every Fourier mode follows
        g_k(t+1) = sum_l Omega^(l)(k) g_k(t-l),
    a linear map of the observables at the last few times, whose kernels Omega are fitted to the data. The span of g
    should be nearly invariant: then the kernels are the same whatever trajectories they are fitted on.

    Args:
        u: snapshots of the field, (n, n_x): one snapshot per row, on a periodic grid of n_x points.
        dx: the grid spacing.

    Return:
        At most {MAX_OBSERVABLES} arrays of the shape of u, each computed from each snapshot alone.
    """'''
TEMPLATE_BODY = "    return []"  # u alone, the linear equation: the program every island starts from

SAMPLES = ("a", "b", "probe")  # per distribution: two fits, whose difference is the noise, and the probe states


@dataclass(frozen=True)
class Data:
    u: dict[tuple[int, str], np.ndarray]  # (distribution, sample) -> trajectories (batch, time, n_x) on the coarse grid
    distributions: tuple[int, ...]  # those whose simulations stayed finite
    dx: float
    dt: float


@dataclass(frozen=True)
class Problem:
    rhs: str  # du/dt on the fine grid, in the language of core.operators.symbolic: makes the data, never shown to the LLM
    description: str = "a real scalar field u(x, t) on a periodic domain, from an unknown deterministic evolution law"
    # distributions of the initial states, (rms amplitude, peak wavenumber of the spectrum k^2 / (1 + (k/k0)^2)^2)
    distributions: tuple[tuple[float, float], ...] = ((1.2, 3.0), (0.7, 3.0), (1.7, 3.0), (1.2, 2.0), (1.2, 4.5))
    n: int = 128  # fine grid points
    n_time: int = 21  # snapshots per trajectory
    level: int = 3  # the coarse grid keeps |k| < pi / (2^level dx_fine): 15 points for n = 128
    n_fit: int = 100  # trajectories of each of the two fitted samples of a distribution
    n_probe: int = 50  # trajectories of the probe of a distribution
    n_lags: int = 4  # memory of the equation: Omega^(0..n_lags-1)
    seed: int = 0

    @cached_property
    def data(self) -> Data:
        """The coarse-grained samples of every distribution whose simulations stay finite (a strong one may blow up)."""
        u, kept, dx, dt = {}, [], 0.0, 0.0  # dx, dt: those of the kept distributions
        for i, (amplitude, k0) in enumerate(self.distributions):
            pde = PolynomialPDE(self.rhs, n=self.n, n_time=self.n_time, amplitude=amplitude, k0=k0)
            samples = {name: pde.ensemble(self.seed + len(SAMPLES) * i + j, self.n_probe if name == "probe" else self.n_fit)[0]
                       for j, name in enumerate(SAMPLES)}
            if all(np.all(np.isfinite(f.values)) for f in samples.values()):
                kept.append(i)
                dt = pde.dt
                for name, f in samples.items():
                    c = coarse(f, self.level)
                    u[i, name], dx = c.values, float(c.scale[0])
        if len(kept) < 2:
            raise ValueError(f"the simulations stay finite on {len(kept)} distribution(s), the score needs 2")
        return Data(u, tuple(kept), dx, dt)

    def docstring(self) -> str:
        """The problem as LLM-SR's specification describes it, the top of every prompt."""
        d = self.data
        n_x = next(iter(d.u.values())).shape[-1]
        return (f"Find the Koopman observables of {self.description}, observed every {d.dt:g} in time and "
                f"coarse-grained onto {n_x} grid points.\nThe evolution law is always the Mori-Zwanzig equation of the "
                f"observables, with {self.n_lags} kernels fitted to the data.\nThe span of the observables should be "
                f"nearly invariant: its kernels should be the same for trajectories from different initial states.")


def modes(u: np.ndarray, observables: np.ndarray) -> np.ndarray:
    """The Fourier modes of g = (u, O_1, ..., O_p): (batch, time, n_x, 1 + p) from u (batch, time, n_x) and the
    observables (batch, time, n_x, p)."""
    g = np.concatenate([u[..., None], observables], axis=-1)
    return np.fft.fft(g, axis=-2) / u.shape[-1]


def fit(g: np.ndarray, n_lags: int) -> np.ndarray:
    """Omega^(0..n_lags-1) (n_lags, n_x, M, M) from the correlations of the modes g (batch, time, n_x, M)."""
    return memory_kernels(two_time_correlations(g, n_lags, origins="all"))


def action(kernels: np.ndarray, g: np.ndarray) -> np.ndarray:
    """sum_l Omega^(l) g(t-l) on trajectories g (batch, time, n_x, M), for t from n_lags - 1 on: (batch, time - n_lags, n_x, M)."""
    windows = sliding_window_view(g[:, :-1], len(kernels), axis=1)  # windows[b, s, k, j, w] = g_j(s + w)
    return np.einsum("lkij,bskjl->bski", kernels[::-1], windows, optimize=True)


@dataclass(frozen=True)
class Stability:
    """Every value but rows is that of the worst row, the one that sets the score."""

    across: float  # root mean square of d between the fits of different distributions
    noise: float  # root mean square of d between the two fits of one distribution
    u_row: float  # the difference left after the noise in the row of u
    d: dict[tuple[int, int], float] = field(default_factory=dict)  # d(A_a, B_a) per pair of distributions
    rows: tuple[float, ...] = ()  # the difference left after the noise in each row: u, O_1, ..., O_p
    worst: int = 0  # the row that sets the score: 0 for u, j for O_j

    @property
    def difference(self) -> float:
        """The difference between the kernels of different distributions left after the noise, in the worst row."""
        return float(np.sqrt(max(self.across**2 - self.noise**2, 0.0)))


def stability(problem: Problem, observables: dict[tuple[int, str], np.ndarray]) -> Stability:
    """How the kernels of g = (u, observables) differ between distributions, row by row, from the observables
    (batch, time, n_x, p) on every sample of problem.data."""
    d = problem.data
    # one scale per observable, shared by every sample: a fixed change of basis, so that units do not matter
    scale = np.sqrt(np.mean([np.mean(np.concatenate([d.u[key][..., None], o], axis=-1) ** 2, axis=(0, 1, 2))
                             for key, o in observables.items()], axis=0))
    scale = np.where(scale > 0, scale, 1.0)
    g = {key: modes(d.u[key] / scale[0], o / scale[1:]) for key, o in observables.items()}
    kernels = {(i, s): fit(g[i, s], problem.n_lags) for i in d.distributions for s in ("a", "b")}
    probe = np.concatenate([g[i, "probe"] for i in d.distributions])
    h = problem.n_lags
    step = probe[:, h:] - probe[:, h - 1:-1]
    acted = {key: action(k, probe) for key, k in kernels.items()}
    norm = lambda x: np.sqrt(np.sum(np.abs(x) ** 2, axis=(0, 1, 2)))  # per row: (M,)
    step_norm = norm(step)
    # a row that never moves (a constant observable, say) is predicted exactly by any fit: d = 0 there, not 0 / 0
    moving = step_norm > 1e-10 * norm(probe)

    def distance(x, y) -> np.ndarray:
        """d per row, (M,): the difference of the actions in that row relative to the step of that row."""
        return np.where(moving, norm(acted[x] - acted[y]) / np.where(moving, step_norm, 1.0), 0.0)

    pairs = list(itertools.combinations(d.distributions, 2))
    across = {(i, j): distance((i, "a"), (j, "a")) for i, j in pairs}
    across_rows = np.sqrt(np.mean(np.square(list(across.values())), axis=0))
    noise_rows = np.sqrt(np.mean(np.square([distance((i, "a"), (i, "b")) for i in d.distributions]), axis=0))
    rows = np.sqrt(np.maximum(across_rows**2 - noise_rows**2, 0.0))  # nan stays nan, and argmax then picks it
    w = int(np.argmax(rows))
    return Stability(float(across_rows[w]), float(noise_rows[w]), float(rows[0]),
                     {pair: float(v[w]) for pair, v in across.items()}, tuple(float(r) for r in rows), w)


def score(problem: Problem, observables: dict[tuple[int, str], np.ndarray]) -> tuple[float | None, Stability | None]:
    """Minus the difference of the kernels across distributions; None if it is not finite, as LLM-SR drops such programs."""
    with np.errstate(all="ignore"):
        s = stability(problem, observables)
    return (-s.difference, s) if np.isfinite(s.across) and np.isfinite(s.noise) else (None, None)
