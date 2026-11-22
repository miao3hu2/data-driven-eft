"""
SVD reduced model: proper orthogonal decomposition (POD) of the training snapshots plus Galerkin projection.

The basis V holds the r leading left singular vectors of the snapshot matrix [u(t_k; mu_j)]. Projecting Burgers onto
span(V) gives a quadratic system dq/dt = A q + H (q kron q) with

    A = V^T (nu d_xx) V,     H[l, (i, j)] = V_l^T (-(V_i V_j / 2)_x),

operators computed once offline, so the online cost depends on r only and not on the grid.
"""

import numpy as np

from .problem import Problem
from .quadratic import QuadraticROM


def pod_basis(snapshots: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """The r leading left singular vectors of snapshots (..., n) stacked as columns, and all singular values."""
    U, s, _ = np.linalg.svd(snapshots.reshape(-1, snapshots.shape[-1]).T, full_matrices=False)
    return U[:, :r], s


def projection(u: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """The best approximation of u (..., n) in span(basis): the error floor of any model on this basis."""
    return (u @ basis) @ basis.T


def galerkin_rom(problem: Problem, basis: np.ndarray) -> QuadraticROM:
    """Galerkin projection of the FOM operator onto the orthonormal basis (n, r)."""
    n, r = basis.shape
    A = basis.T @ problem.diffusion(basis, axis=0)
    products = (basis[:, :, None] * basis[:, None, :]).reshape(n, r * r)
    H = basis.T @ problem.advection(products, axis=0)
    return QuadraticROM(basis=basis, A=A, H=H)
