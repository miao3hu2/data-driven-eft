"""
Dynamical low-rank approximation (DLRA, Koch & Lubich 2007) of a Burgers ensemble.

The ensemble of m trajectories forms the matrix Y(t) = [u(t; mu_1), ..., u(t; mu_m)] (n x m), approximated by
Y ~ X S V^T of rank r. Unlike POD the basis X(t) of space and V(t) of parameters move with the solution, so a moving
shock does not need a large fixed basis; no training data is used either: the model is the FOM's equation restricted
to the rank-r manifold, integrated from the initial ensemble.

Time stepping is the augmented basis-update & Galerkin integrator (BUG, Ceruti, Kusch & Lubich 2022), truncated back
to rank r after each step:
  K = X S:   dK/dt = F(K V0^T) V0      L = V S^T: dL/dt = F(X0 L^T)^T X0     (from X0 S0, V0 S0^T)
  Xh = orth[X0, K(t1)],  Vh = orth[V0, L(t1)]                                   (rank 2r)
  S:  dS/dt = Xh^T F(Xh S Vh^T) Vh  from Xh^T X0 S0 V0^T Vh, then the best rank-r truncation.
F(Y) = -(Y o Y / 2)_x + nu Y_xx. Its quadratic part is evaluated without forming Y where that is cheaper: with
C[i,j,l] = sum_m V_mi V_mj V_ml and E[i,j,l] = X_l^T (-(X_i X_j / 2)_x) the L- and S-steps cost O(m r^3) and O(r^4)
per evaluation, the K-step O(n min(r^3, m r)).
"""

from dataclasses import dataclass

import numpy as np

from .problem import Problem


@dataclass(frozen=True)
class DLRA:
    problem: Problem
    rank: int

    def solve(self, u0: np.ndarray) -> np.ndarray:
        """Rank-r trajectories of the ensemble u0 (m, n): (m, n_time, n)."""
        p, r = self.problem, self.rank
        X, s, Vt = np.linalg.svd(u0.T, full_matrices=False)
        X, S, V = X[:, :r], np.diag(s[:r]), Vt[:r].T
        n_sub = round(p.dt / p.h)
        out = [X @ S @ V.T]
        for _ in range(p.n_time - 1):
            X, S, V = self._step(X, S, V, p.h, n_sub)
            out.append(X @ S @ V.T)
        return np.stack(out).transpose(2, 0, 1)

    # --- one BUG step over n_sub RK4 substeps of size h ---

    def _step(self, X0, S0, V0, h, n_sub):
        p, r = self.problem, self.rank
        C0, E0 = triple(V0), self._advection_tensor(X0)
        DX0 = X0.T @ p.diffusion(X0, axis=0)

        adv, diff, n = p.advection_symbol[:, None], p.diffusion_symbol[:, None], p.n

        def K_rhs(K):
            # (Y o Y) V0 with Y = K V0^T; advection commutes with the right factor V0, so only r columns are transformed
            if V0.shape[0] < K.shape[1] ** 2:  # forming the ensemble is cheaper than the r^3 contraction
                Y = K @ V0.T
                products = (Y * Y) @ V0
            else:
                products = ((K[:, :, None] * K[:, None, :]).reshape(n, -1)) @ C0.reshape(-1, C0.shape[-1])
            return np.fft.irfft(adv * np.fft.rfft(products, axis=0) + diff * np.fft.rfft(K, axis=0), n=n, axis=0)

        def L_rhs(L):
            return ((L[:, :, None] * L[:, None, :]).reshape(len(L), -1)) @ E0.reshape(-1, r) + L @ DX0.T

        K = rk4(K_rhs, X0 @ S0, h, n_sub)
        L = rk4(L_rhs, V0 @ S0.T, h, n_sub)

        Xh = np.linalg.qr(np.hstack([X0, K]))[0]
        Vh = np.linalg.qr(np.hstack([V0, L]))[0]
        Ch, Eh = triple(Vh), self._advection_tensor(Xh)
        DXh = Xh.T @ p.diffusion(Xh, axis=0)

        Rx, Rv = Xh.shape[1], Vh.shape[1]  # 2r, or less when the grid or the ensemble is smaller

        def S_rhs(S):
            # sum_{abcd} E[a,c,i] S[a,b] S[c,d] C[b,d,j], as two O(R^4) matrix products
            W = (S.T @ Eh.reshape(Rx, Rx * Rx)).reshape(Rv, Rx, Rx)  # W[b,c,i] = sum_a S[a,b] E[a,c,i]
            W = np.tensordot(W, S, axes=([1], [0])).transpose(0, 2, 1).reshape(Rv * Rv, Rx)  # W[(b,d),i]
            return W.T @ Ch.reshape(Rv * Rv, Rv) + DXh @ S

        S = rk4(S_rhs, (Xh.T @ X0) @ S0 @ (V0.T @ Vh), h, n_sub)
        P, s, Qt = np.linalg.svd(S)
        return Xh @ P[:, :r], np.diag(s[:r]), Vh @ Qt[:r].T

    def _advection_tensor(self, X):
        """E[i,j,l] = X_l^T advection(X_i X_j) = -sum_x X_i X_j advection(X_l), advection being skew-adjoint."""
        return -triple(X, self.problem.advection(X, axis=0))


def triple(A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
    """T[i,j,l] = sum_x A_xi A_xj B_xl (B = A by default), as one matrix product."""
    B = A if B is None else B
    r = A.shape[1]
    return ((A[:, :, None] * A[:, None, :]).reshape(len(A), r * r).T @ B).reshape(r, r, B.shape[1])


def rk4(f, y, h, n_steps):
    for _ in range(n_steps):
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y
