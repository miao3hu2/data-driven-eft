"""
Mori-Zwanzig (MZ) closure on the resolved Fourier modes, with the observables g = (u, u^2, u^3).

The model resolves the Fourier modes |k| <= K of u, 2K + 1 real degrees of freedom on a coarse grid of 2K + 1 points.
Per resolved wavevector k the observables are the modes of u, u^2 and u^3 computed from the resolved u (src's
SymbolicOperator, dealiased), g_k = (u_k, (u^2)_k, (u^3)_k), and they follow the discrete generalized Langevin equation
of Mori's projection

    g_k(t + 1) = sum_{l=0}^{L-1} Omega_k^(l) g_k(t - l) + W_k(t),

with 3 x 3 kernels Omega_k^(l) per wavevector: homogeneous, as Burgers is translation invariant. The kernels come from
two-time correlations of the training trajectories (src's MoriKernels: C(n + 1) = sum_l Omega^(l) C(n - l)). The
rollout drops the noise W, keeps the u row, and recomputes u^2 and u^3 from the predicted u: the closure is a map of u
alone. It starts from u0 only, the initial time of the GLE, with the memory growing to L lags over the first steps.

The basis (u, u^2, u^3) is the one whose kernels stayed most stable across initial data in the transfer-gap test of
the posttrain project. The online cost depends on K only, not on the grid of the full-order model.
"""

from dataclasses import dataclass, field

import numpy as np
from core.data.base import Field
from core.inference.mori_kernels import MemoryKernels, MoriKernels, observables
from core.operators.base import Identity, OperatorBasis
from core.operators.symbolic import SymbolicOperator

from .problem import Problem, relative_error

BASES = {"u": (), "u, u^2": ("u**2",), "u, u^2, u^3": ("u**2", "u**3")}  # the bases basis_study compares


def modes_for_rank(r: int) -> int:
    """The cutoff K of a model with about r real degrees of freedom: 2K + 1 = r or r + 1."""
    return max(r // 2, 1)


@dataclass
class MZClosure:
    problem: Problem
    K: int  # the resolved modes |k| <= K
    operators: tuple[str, ...] = ("u**2", "u**3")  # the observables besides u
    n_lags: int = 4  # memory: Omega^(0..n_lags-1) at time steps of problem.dt
    kernels: MemoryKernels | None = field(default=None, repr=False)

    @property
    def m(self) -> int:
        """Points of the coarse grid = real degrees of freedom."""
        return 2 * self.K + 1

    @property
    def basis(self) -> OperatorBasis:
        return OperatorBasis([Identity(), *[SymbolicOperator(op) for op in self.operators]])

    def resolve(self, u: np.ndarray) -> np.ndarray:
        """The modes |k| <= K of u (..., n) on the coarse grid: (..., 2K + 1)."""
        uk = np.fft.fft(u, axis=-1, norm="forward")
        kept = np.concatenate([uk[..., : self.K + 1], uk[..., -self.K :]], axis=-1)
        return np.real(np.fft.ifft(kept, axis=-1, norm="forward"))

    def lift(self, v: np.ndarray) -> np.ndarray:
        """Coarse states (..., 2K + 1) back on the grid of the full-order model, zero above K: (..., n)."""
        vk = np.fft.fft(v, axis=-1, norm="forward")
        full = np.zeros((*v.shape[:-1], self.problem.n), dtype=complex)
        full[..., : self.K + 1], full[..., -self.K :] = vk[..., : self.K + 1], vk[..., -self.K :]
        return np.real(np.fft.ifft(full, axis=-1, norm="forward"))

    def _field(self, v: np.ndarray, time: np.ndarray) -> Field:
        return Field(v, scale=2 * np.pi / self.m, batched=True, time=time)

    def _observables(self, v: np.ndarray) -> np.ndarray:
        """g of coarse states v (batch, 2K + 1): (batch, 2K + 1, M), the modes in FFT order."""
        return observables(self._field(v[:, None], np.zeros(1)), self.basis)[:, 0]

    def fit(self, u: np.ndarray) -> "MZClosure":
        """Kernels from training trajectories u (batch, n_time, n) at the snapshots of the problem."""
        v = self.resolve(u)
        self.kernels = MoriKernels(homogeneous=True, n_lags=self.n_lags, origins="all").fit_kernels(
            self._field(v, self.problem.times[: v.shape[1]]), self.basis)
        return self

    def predict_resolved(self, u0: np.ndarray, n_time: int) -> np.ndarray:
        """Coarse trajectories (batch, n_time, 2K + 1) from initial states u0 (batch, n), the noise dropped."""
        assert self.kernels is not None, "fit first"
        states = [self.resolve(u0)]
        g = [self._observables(states[0])]
        with np.errstate(all="ignore"):  # a model that blows up gives inf / NaN, scored as such
            for _ in range(n_time - 1):
                uk = self.kernels.predict(np.stack(g[-self.n_lags :], axis=1))[..., 0]  # (batch, 2K + 1) u row
                states.append(np.real(np.fft.ifft(uk, axis=-1, norm="forward")))
                g.append(self._observables(states[-1]))
        return np.stack(states, axis=1)

    def predict(self, u0: np.ndarray, n_time: int) -> np.ndarray:
        """Trajectories on the full grid (batch, n_time, n) from initial states u0 (batch, n)."""
        return self.lift(self.predict_resolved(u0, n_time))


def fourier_projection(problem: Problem, u: np.ndarray, K: int) -> np.ndarray:
    """u (..., n) truncated to the modes |k| <= K: the error floor of any model resolving those modes."""
    closure = MZClosure(problem, K)
    return closure.lift(closure.resolve(u))


def basis_study(problem: Problem, u_train: np.ndarray, u_test: np.ndarray, Ks=(8, 16, 32, 64, 128),
                bases: dict[str, tuple[str, ...]] = BASES, n_lags: int = 4) -> list[dict]:
    """For every basis and cutoff K: the mean relative space-time error of the closure on the resolved modes (against
    the test trajectories truncated to |k| <= K, the closure's own error) and on the full grid (against the FOM)."""
    rows = []
    for K in Ks:
        for name, ops in bases.items():
            closure = MZClosure(problem, K, ops, n_lags).fit(u_train)
            v = closure.predict_resolved(u_test[:, 0], u_test.shape[1])
            with np.errstate(all="ignore"):
                resolved = relative_error(v, closure.resolve(u_test))
                full = relative_error(closure.lift(v), u_test)
            rows.append({"basis": name, "K": K, "dof": closure.m,
                         "resolved error": float(resolved.mean()), "full error": float(full.mean()),
                         "blown up": int((~np.isfinite(resolved)).sum())})
    return rows
