"""
From a sample of the LLM to a score, as LLM-SR's sampler and evaluator: the body of the function is cut out of the
sample, trimmed to what parses, run in a child process with a timeout (sandbox.py), and scored by how much the
Mori-Zwanzig kernels of its observables differ across distributions of initial states (specification.score). A
program that fails anywhere has no score and is not registered.
"""

import ast
import io
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from llmsr.specification import MAX_OBSERVABLES, NAME, PREAMBLE, Problem, Stability, fit, modes, score

_SRC = str(Path(__file__).resolve().parents[1])
# -I: the child ignores the environment and the working directory, then finds this package alone
_CHILD = f"import sys; sys.path.insert(0, {_SRC!r}); from llmsr.sandbox import main; main()"


def extract_body(sample: str) -> str:
    """The body of the function in a sample, indented by 4, as LLM-SR's _extract_body and _trim_function_body: what
    follows the first `def observables...` line, else the first `def` line, else the whole sample; markdown fences
    dropped; cut at the end of the function, and line by line from the end until it parses. "" if nothing parses."""
    lines = [line for line in sample.splitlines() if not line.strip().startswith("```")]
    defs = [i for i, line in enumerate(lines) if line.lstrip().startswith("def ")]
    named = [i for i in defs if lines[i].lstrip().startswith(f"def {NAME}")]
    start = (named or defs or [-1])[0] + 1
    lines = lines[start:]
    if lines and not any(line.startswith((" ", "\t")) for line in lines if line.strip()):
        lines = ["    " + line for line in lines]  # a body written without its indentation
    while lines:
        code = "def f(u, dx):\n" + "\n".join(lines)
        try:
            function = ast.parse(code).body[0]
        except SyntaxError:
            lines = lines[:-1]
            continue
        body = code.splitlines()[1:function.end_lineno]  # the function only, not what follows it
        return textwrap.indent(textwrap.dedent("\n".join(body)), "    ").strip("\n")
    return ""


@dataclass(frozen=True)
class Evaluation:
    body: str
    score: float | None  # None: the program failed, the reason in error
    n_observables: int = 0
    error: str = ""
    stability: Stability | None = None  # what the score is made of


def run_observables(body: str, problem: Problem, timeout: float = 30.0) -> dict[tuple[int, str], np.ndarray]:
    """The observables of a body on every sample of problem.data, (batch, time, n_x, p) each, computed in a child
    process. Raises RuntimeError with the reason if the program fails or runs out of time."""
    d = problem.data
    keys = list(d.u)
    request = io.BytesIO()
    arrays: dict[str, Any] = {f"u_{i}": d.u[key] for i, key in enumerate(keys)}
    np.savez(request, body=body, preamble=PREAMBLE, name=NAME, max_observables=MAX_OBSERVABLES, dx=d.dx, **arrays)
    try:
        out = subprocess.run([sys.executable, "-I", "-c", _CHILD], input=request.getvalue(), capture_output=True,
                             timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"timed out after {timeout:g} s")
    if out.returncode != 0:
        raise RuntimeError(out.stderr.decode(errors="replace").strip().splitlines()[-1] if out.stderr else
                           f"exit status {out.returncode}")
    result = np.load(io.BytesIO(out.stdout), allow_pickle=False)
    return {key: result[f"o_{i}"] for i, key in enumerate(keys)}


def evaluate(body: str, problem: Problem, timeout: float = 30.0) -> Evaluation:
    if not body.strip():
        return Evaluation(body, None, error="no function body")
    try:
        observables = run_observables(body, problem, timeout)
    except RuntimeError as e:
        return Evaluation(body, None, error=str(e))
    s, details = score(problem, observables)
    p = next(iter(observables.values())).shape[-1]
    return Evaluation(body, s, p, "" if s is not None else "the score is not finite", details)


def fitted_kernels(body: str, problem: Problem, timeout: float = 30.0) -> np.ndarray:
    """The kernels of the equation of motion of a body, fitted on the fitted samples of every distribution pooled:
    (n_lags, n_x, M, M), M = 1 + its observables, in the units of the data (unscaled)."""
    d = problem.data
    observables = run_observables(body, problem, timeout)
    g = np.concatenate([modes(d.u[i, s], observables[i, s]) for i in d.distributions for s in ("a", "b")])
    return fit(g, problem.n_lags)
