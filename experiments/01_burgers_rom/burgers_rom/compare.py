"""
Run every reduced model on the same training and test parameters and record its error and cost.

Error: the relative L2 error in space-time of each test trajectory, averaged over the test set, measured on a common
evaluation set: every `eval_stride`-th snapshot on every `eval_subsample`-th grid point, the snapshots and grid of the
FNO (the other models output every snapshot on the full grid; restricting them changes their error little).
Cost: wall-clock seconds, offline (everything done once, before any test parameter is known: FOM training runs
excluded, they are listed separately) and online (all test trajectories from their initial states).
"""

from dataclasses import dataclass, field

import numpy as np

from . import mz, opinf, pod
from .dlra import DLRA
from .fno import FNOStepper
from .problem import Problem, relative_error, relative_error_in_time, sample_parameters, timed


# The highest rank each model is run at; the projections and MZ run at every rank. Beyond these: OpInf's least squares
# has more unknowns than snapshots from r ~ 128 on and is already biased at r = 32, DLRA's rank is bounded by the 100
# test trajectories and costs 143 s at r = 64, POD-Galerkin's O(r^3) quadratic term makes it slower than the FOM
# from r = 128 on (23 s at r = 128, against 14 s for the FOM).
MAX_RANK = {"OpInf": 32, "DLRA": 64, "POD-Galerkin": 128}


@dataclass
class Result:
    method: str
    rank: int | None  # None for the FNO
    error: float  # mean relative space-time error over the test set
    error_in_time: np.ndarray  # mean relative error in space at each evaluation time
    offline_s: float
    online_s: float
    info: dict = field(default_factory=dict)


@dataclass
class Comparison:
    problem: Problem
    mu_train: np.ndarray
    mu_test: np.ndarray
    u_train: np.ndarray
    u_test: np.ndarray
    fom_train_s: float
    fom_test_s: float
    singular_values: np.ndarray
    eval_stride: int
    eval_subsample: int
    results: list[Result] = field(default_factory=list)
    predictions: dict = field(default_factory=dict)  # method -> test prediction at the showcase rank, eval set

    @property
    def eval_times(self) -> np.ndarray:
        return self.problem.times[:: self.eval_stride]

    @property
    def eval_x(self) -> np.ndarray:
        return self.problem.x[:: self.eval_subsample]

    def restrict(self, u: np.ndarray) -> np.ndarray:
        """Trajectories (batch, n_time, n) on the evaluation set."""
        return u[:, :: self.eval_stride, :: self.eval_subsample]

    def select(self, method: str) -> list[Result]:
        return [r for r in self.results if r.method == method]


def run(problem: Problem | None = None, n_train: int = 40, n_test: int = 100, ranks=(4, 8, 16, 24, 32, 64, 128, 256),
        showcase_rank: int = 16, fno: FNOStepper | None = None, verbose: bool = True) -> Comparison:
    problem = Problem() if problem is None else problem
    log = print if verbose else (lambda *a, **k: None)
    fno = FNOStepper() if fno is None else fno

    mu_train, mu_test = sample_parameters(0, n_train), sample_parameters(1, n_test)
    (u_train, dudt_train), fom_train_s = timed(problem.solve, mu_train)
    (u_test, _), fom_test_s = timed(problem.solve, mu_test)
    log(f"FOM: {n_train} training runs {fom_train_s:.1f}s, {n_test} test runs {fom_test_s:.1f}s")

    (V_all, s), svd_s = timed(pod.pod_basis, u_train, max(ranks))
    c = Comparison(problem, mu_train, mu_test, u_train, u_test, fom_train_s, fom_test_s, s,
                   eval_stride=fno.stride, eval_subsample=fno.subsample)
    truth = c.restrict(u_test)

    def record(method, rank, prediction, offline_s, online_s, **info):
        p = c.restrict(prediction) if prediction.shape[-1] == problem.n else prediction
        with np.errstate(all="ignore"):
            res = Result(method, rank, float(relative_error(p, truth).mean()), relative_error_in_time(p, truth),
                         offline_s, online_s, info)
        c.results.append(res)
        if rank in (showcase_rank, None):
            c.predictions[method] = p
        log(f"{method:>12} r={rank}: error {res.error:.3e}, offline {offline_s:.2f}s, online {online_s:.2f}s")

    u0 = u_test[:, 0]
    runs = lambda method, r: r <= MAX_RANK.get(method, r)
    for r in ranks:
        V = V_all[:, :r]
        record("POD proj.", r, pod.projection(u_test, V), svd_s, 0.0)

        if runs("POD-Galerkin", r):
            rom, op_s = timed(pod.galerkin_rom, problem, V)
            with np.errstate(all="ignore"):
                pred, online = timed(rom.predict, u0, problem.times)
            record("POD-Galerkin", r, pred, svd_s + op_s, online)

        if runs("OpInf", r):
            (rom, lam, lam_errors), fit_s = timed(opinf.fit_selected, V, u_train, dudt_train, problem.times)
            pred, online = timed(rom.predict, u0, problem.times)
            record("OpInf", r, pred, svd_s + fit_s, online, lam=lam, lam_errors=lam_errors)

        if runs("DLRA", r):
            pred, online = timed(DLRA(problem, r).solve, u0)
            record("DLRA", r, pred, 0.0, online)

        K = mz.modes_for_rank(r)  # 2K + 1 real degrees of freedom
        record("Fourier proj.", r, mz.fourier_projection(problem, u_test, K), 0.0, 0.0, dof=2 * K + 1)
        closure, fit_s = timed(mz.MZClosure(problem, K).fit, u_train)
        pred, online = timed(closure.predict, u0, problem.n_time)
        record("MZ", r, pred, fit_s, online, dof=closure.m)

    _, train_s = timed(fno.fit, u_train)
    pred, online = timed(fno.predict, u0, problem.n_time)
    record("FNO", None, pred, train_s, online, n_parameters=fno.n_parameters, losses=fno.losses)
    return c


def ensemble_scaling(problem: Problem, rank: int, sizes=(50, 200, 800), seed: int = 2) -> dict:
    """Wall-clock seconds of the FOM and of rank-r DLRA for ensembles of m trajectories, and the DLRA error:
    the FOM cost grows like m n log n, the DLRA cost like m r^3 (its parameter-side L-step) plus terms free of m."""
    out = {"m": list(sizes), "fom_s": [], "dlra_s": [], "dlra_error": []}
    for m in sizes:
        mu = sample_parameters(seed, m)
        u0 = problem.initial_states(mu)
        (u, _), fom_s = timed(problem.fom.solve, u0)
        y, dlra_s = timed(DLRA(problem, rank).solve, u0)
        out["fom_s"].append(fom_s)
        out["dlra_s"].append(dlra_s)
        out["dlra_error"].append(float(relative_error(y, u).mean()))
    return out
