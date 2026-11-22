"""
Quadratic reduced models dq/dt = A q + H (q kron q) on r coordinates q = V^T u: the form that both the POD-Galerkin
projection of Burgers and Operator Inference produce.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class QuadraticROM:
    basis: np.ndarray  # V: (n, r), orthonormal columns
    A: np.ndarray  # (r, r)
    H: np.ndarray  # (r, r*r), acting on q kron q

    @property
    def r(self) -> int:
        return self.basis.shape[1]

    def encode(self, u: np.ndarray) -> np.ndarray:
        return u @ self.basis

    def decode(self, q: np.ndarray) -> np.ndarray:
        return q @ self.basis.T

    def rhs(self, q: np.ndarray) -> np.ndarray:
        """dq/dt for a batch q (batch, r)."""
        qq = (q[:, :, None] * q[:, None, :]).reshape(len(q), -1)
        return q @ self.A.T + qq @ self.H.T

    def integrate(self, q0: np.ndarray, times: np.ndarray, rtol: float = 1e-6, atol: float = 1e-8) -> np.ndarray:
        """Reduced trajectories (batch, n_time, r) from q0 (batch, r) by adaptive RK45. A model that blows up (|q|
        beyond 100 max|q0|) gets NaN from the first time it did not reach on."""
        batch, r = q0.shape
        blowup = lambda t, y: 100 * np.abs(q0).max() - np.abs(y).max()
        blowup.terminal = True
        sol = solve_ivp(lambda t, y: self.rhs(y.reshape(batch, r)).ravel(), (times[0], times[-1]), q0.ravel(),
                        method="RK45", t_eval=times, rtol=rtol, atol=atol, events=blowup)
        q = np.full((len(times), batch * r), np.nan)
        q[: sol.y.shape[1]] = sol.y.T
        return q.reshape(len(times), batch, r).transpose(1, 0, 2)

    def predict(self, u0: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Full states (batch, n_time, n) from initial states u0 (batch, n)."""
        return self.decode(self.integrate(self.encode(u0), times))


def symmetric_kron(H_unique: np.ndarray, r: int) -> np.ndarray:
    """H on the r(r+1)/2 products q_i q_j (i <= j) to the equivalent H on q kron q: (r, r*r)."""
    i, j = np.triu_indices(r)
    H = np.zeros((H_unique.shape[0], r, r))
    H[:, i, j] = H_unique
    return H.reshape(H_unique.shape[0], r * r)


def unique_products(q: np.ndarray) -> np.ndarray:
    """q_i q_j for i <= j: (batch, r(r+1)/2)."""
    i, j = np.triu_indices(q.shape[-1])
    return q[..., i] * q[..., j]
