"""
Runs the observables an LLM wrote, in a child process (evaluator.py starts it): LLM-SR runs each program in its own
process with a timeout. Only numpy is imported here, so that the child starts fast.

The program is a function body. Before it runs, its syntax tree is checked: no imports, no names or attributes starting
with "_" (no way out through __globals__, __class__, ...), none of the builtins that reach files or code, and none of the
numpy functions that read or write files. It sees `np`, `derivative` and a few builtins. This keeps honest mistakes and
casual misuse out; it is not a security boundary, run it where LLM-written code may run.

The function is given the snapshots in a random order, one per row, and must compute each row from that row alone
(checked on a subset): it cannot reach the next snapshot of a trajectory, which the equation is scored on.

Protocol: stdin carries an .npz with body, preamble, name, max_observables, dx and the trajectories u_0, u_1, ...
(batch, time, n_x); stdout gets an .npz with the observables o_0, o_1, ... (batch, time, n_x, p) on each; on failure
the child exits with status 1 and the reason on stderr. Both sides load with allow_pickle=False: nothing the program writes can run code in the parent.
"""

import ast
import builtins
import io
import sys
from typing import Any

import numpy as np

FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "input", "breakpoint", "globals", "locals", "vars", "dir",
                   "getattr", "setattr", "delattr", "help", "exit", "quit", "memoryview", "type", "object"}
FORBIDDEN_ATTRIBUTES = {"load", "loads", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt",
                        "fromfile", "tofile", "dump", "dumps", "memmap", "ctypeslib", "lib", "f2py", "testing",
                        "distutils", "DataSource", "os", "sys", "frombuffer", "fromregex"}
SAFE_BUILTINS = {name: getattr(builtins, name) for name in (
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "map", "max", "min", "pow",
    "range", "reversed", "round", "sorted", "sum", "tuple", "zip", "isinstance", "ValueError", "ZeroDivisionError",
    "__import__")}  # numpy's C code imports through the builtins of the calling frame; the program cannot name it
CONSISTENCY_ROWS = 7  # rows recomputed alone, to check that each row depends on itself only


class Rejected(ValueError):
    pass


def check(body: str) -> None:
    """Raises Rejected if the body is not a function body this sandbox runs."""
    try:
        tree = ast.parse("def f(u, dx):\n" + body)
    except SyntaxError as e:
        raise Rejected(f"syntax error: {e.msg}") from e
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise Rejected("imports are not allowed: np and derivative are given")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise Rejected("global and nonlocal are not allowed")
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in FORBIDDEN_NAMES):
            raise Rejected(f"the name {node.id!r} is not allowed")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRIBUTES):
            raise Rejected(f"the attribute {node.attr!r} is not allowed")


def compile_function(preamble: str, name: str, body: str):
    check(body)
    trusted: dict = {}
    exec(preamble, trusted)  # the specification's own code, with every builtin
    namespace = {"np": np, "derivative": trusted["derivative"], "__builtins__": SAFE_BUILTINS}
    exec(compile(f"def {name}(u, dx):\n{body}", "<llm>", "exec"), namespace)
    return namespace[name]


def apply(f, u: np.ndarray, dx: float, max_observables: int, rng: np.random.Generator) -> np.ndarray:
    """f on the snapshots of u (batch, time, n_x), in a random order: (batch, time, n_x, p)."""
    rows = u.reshape(-1, u.shape[-1]) # Clearly it only supports 1D fields. Need to improve later.
    order = rng.permutation(len(rows))
    out = _observables(f, rows[order].copy(), dx, max_observables)
    some = rng.choice(len(rows), size=min(CONSISTENCY_ROWS, len(rows)), replace=False)
    alone = _observables(f, rows[order][some].copy(), dx, max_observables)
    if alone.shape[-1] != out.shape[-1] or not np.allclose(alone, out[some], rtol=1e-6, atol=1e-9):
        raise Rejected("an observable of a snapshot depends on the other snapshots")
    unshuffled = np.empty_like(out)
    unshuffled[order] = out
    return unshuffled.reshape(*u.shape, out.shape[-1])


def _observables(f, rows: np.ndarray, dx: float, max_observables: int) -> np.ndarray:
    result = f(rows, dx)
    if not isinstance(result, (list, tuple)):
        raise Rejected(f"the function must return a list of arrays, not {type(result).__name__}")
    if len(result) > max_observables:
        raise Rejected(f"{len(result)} observables, at most {max_observables}")
    out = []
    for i, o in enumerate(result):
        o = np.asarray(o)
        if np.iscomplexobj(o) or o.dtype == object:
            raise Rejected(f"observable {i + 1} is not real")
        o = np.broadcast_to(o.astype(float), rows.shape) if o.ndim == 0 else o.astype(float)
        if o.shape != rows.shape:
            raise Rejected(f"observable {i + 1} has the shape {o.shape}, u has {rows.shape}")
        if not np.all(np.isfinite(o)):
            raise Rejected(f"observable {i + 1} is not finite")
        out.append(o)
    return np.stack(out, axis=-1) if out else np.zeros((*rows.shape, 0))


def main() -> None:
    inputs = np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False)
    rng = np.random.default_rng(0)
    try:
        f = compile_function(str(inputs["preamble"]), str(inputs["name"]), str(inputs["body"]))
        dx, max_observables = float(inputs["dx"]), int(inputs["max_observables"])
        n = sum(1 for key in inputs.files if key.startswith("u_"))
        with np.errstate(all="ignore"):
            out: dict[str, Any] = {f"o_{i}": apply(f, inputs[f"u_{i}"], dx, max_observables, rng) for i in range(n)}
        if len({o.shape[-1] for o in out.values()}) > 1:
            raise Rejected("the number of observables depends on the data")
    except Exception as e:  # anything the program does wrong is a rejection
        sys.stderr.write(f"{type(e).__name__}: {e}" if not isinstance(e, Rejected) else str(e))
        sys.exit(1)
    buffer = io.BytesIO()
    np.savez(buffer, **out)
    sys.stdout.buffer.write(buffer.getvalue())
