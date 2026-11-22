"""
Operator Inference (OpInf, Peherstorfer & Willcox 2016): learn the reduced operators from data instead of projecting
the FOM's.

On the POD basis V, the reduced snapshots q = V^T u and their time derivatives qdot = V^T du/dt are fitted by the
same quadratic form as POD-Galerkin,

    min_{A, H} sum_k |A q_k + H (q_k x q_k) - qdot_k|^2 + lam (|A|^2 + |H|^2),

a linear least-squares problem (x: the r(r+1)/2 unique products). Only snapshots are needed, not the FOM code: the
model is non-intrusive. The Tikhonov weight lam is chosen by the error of rollouts on training trajectories, the
usual practice since the least-squares residual says nothing about the stability of the learned dynamics.
"""

import numpy as np

from .problem import relative_error
from .quadratic import QuadraticROM, symmetric_kron, unique_products

LAMS = np.logspace(-10, 0, 11)  # the Tikhonov weights tried by fit_selected


def fit(basis: np.ndarray, u: np.ndarray, dudt: np.ndarray, lam: float) -> QuadraticROM:
    """OpInf operators from states u and derivatives dudt (..., n) on the orthonormal basis (n, r)."""
    r = basis.shape[1]
    q = u.reshape(-1, u.shape[-1]) @ basis
    qdot = dudt.reshape(-1, dudt.shape[-1]) @ basis
    D = np.hstack([q, unique_products(q)])
    # Tikhonov through the normal equations, scaled by the data so lam is comparable across ranks
    G = D.T @ D
    O = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), D.T @ qdot).T
    return QuadraticROM(basis=basis, A=O[:, :r], H=symmetric_kron(O[:, r:], r))


def fit_selected(basis: np.ndarray, u: np.ndarray, dudt: np.ndarray, times: np.ndarray,
                 lams=LAMS, n_check: int = 10) -> tuple[QuadraticROM, float, dict]:
    """fit() with lam from the grid lams that minimises the rollout error on the first n_check training trajectories
    u (batch, n_time, n). Returns the model, the chosen lam, and the rollout error of each lam."""
    errors = {}
    for lam in lams:
        rom = fit(basis, u, dudt, lam)
        with np.errstate(all="ignore"):
            err = relative_error(rom.predict(u[:n_check, 0], times), u[:n_check]).mean()
        errors[float(lam)] = float(err) if np.isfinite(err) else np.inf
    best = min(errors, key=errors.get)
    return fit(basis, u, dudt, best), best, errors
