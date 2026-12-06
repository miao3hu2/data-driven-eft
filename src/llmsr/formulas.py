"""
The observables of a program as formulas, to read what the LLM proposed: the body runs once on a symbol instead of
data, with sympy in place of numpy, so that `[u**p for p in range(2, 4)]` reads u^2, u^3 and `derivative(u**2, dx)`
reads 2 u u_x. A numpy function without a sympy counterpart stays a named function of its arguments, e.g. roll(u, 1).

Like the observables themselves, the body runs in a child process with a timeout (formulas(), below), after the same
check of its syntax tree (sandbox.check). Protocol: stdin carries a JSON {"body": ...}; stdout gets a JSON list of
[text, latex] per observable; on failure the child exits with status 1 and the reason on stderr.
"""

import json
import subprocess
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1])
_CHILD = f"import sys; sys.path.insert(0, {_SRC!r}); from llmsr.formulas import main; main()"


def formulas(body: str, latex: bool = False, timeout: float = 10.0) -> list[str] | None:
    """The observables O_1, O_2, ... of a body as formulas in u, its x-derivatives u_x, u_xx, ... and dx: plain text,
    or LaTeX if latex. None if the body cannot run on a symbol (it indexes the array, calls a method of it, ...)."""
    try:
        out = subprocess.run([sys.executable, "-I", "-c", _CHILD], input=json.dumps({"body": body}).encode(),
                             capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    if out.returncode != 0:
        return None
    return [pair[1 if latex else 0] for pair in json.loads(out.stdout)]


def _symbolic(body: str):
    import sympy as sp

    from llmsr.sandbox import SAFE_BUILTINS, check

    x, dx = sp.Symbol("x"), sp.Symbol("dx", positive=True)
    u = sp.Function("u")(x)
    same = lambda f, *args, **kwargs: f  # asarray(u, dtype=float), real(u), ... change nothing in a formula
    known = {
        "tanh": sp.tanh, "sinh": sp.sinh, "cosh": sp.cosh, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs, "absolute": sp.Abs, "fabs": sp.Abs,
        "sign": sp.sign, "arctan": sp.atan, "arcsin": sp.asin, "arccos": sp.acos, "arctanh": sp.atanh,
        "arcsinh": sp.asinh, "log1p": lambda f: sp.log(1 + f), "expm1": lambda f: sp.Add(sp.exp(f), -1),
        "square": lambda f: f**2, "power": lambda f, p: f**p, "cbrt": sp.cbrt, "reciprocal": lambda f: 1 / f,
        "maximum": sp.Max, "minimum": sp.Min, "multiply": lambda f, g: f * g, "add": lambda f, g: f + g,
        "subtract": lambda f, g: f - g, "divide": lambda f, g: f / g, "negative": lambda f: -f,
        "zeros_like": lambda f, *a, **k: sp.Integer(0), "ones_like": lambda f, *a, **k: sp.Integer(1),
        "asarray": same, "array": same, "real": same, "copy": same, "float64": same,
        "pi": sp.pi, "e": sp.E,
    }

    class Numpy:  # np in the body: sympy where it has the function, else a function named after numpy's
        def __getattr__(self, name):
            if name in known:
                return known[name]
            return lambda *args, **kwargs: sp.Function(name)(
                *args, *(sp.Symbol(f"{k}={v}") for k, v in kwargs.items()))

    def derivative(f, dx, order: int = 1):
        return sp.diff(f, x, order)

    check(body)
    namespace = {"np": Numpy(), "derivative": derivative, "__builtins__": SAFE_BUILTINS}
    exec(compile(f"def observables(u, dx):\n{body}", "<llm>", "exec"), namespace)
    result = namespace["observables"](u, dx)
    if not isinstance(result, (list, tuple)):
        raise ValueError("not a list")
    exprs = [sp.sympify(o) for o in result]

    # u(x) reads u, its n-th derivative u_xx...x
    names = {sp.Derivative(u, (x, n)): sp.Symbol("u_" + "x" * n) for n in range(8, 0, -1)}
    readable = [e.subs(names).subs(u, sp.Symbol("u")) for e in exprs]
    return [(str(e).replace("**", "^"), sp.latex(e)) for e in readable]


def main() -> None:
    try:
        pairs = _symbolic(json.loads(sys.stdin.read())["body"])
    except Exception as e:  # anything the body does that a symbol cannot follow
        sys.stderr.write(f"{type(e).__name__}: {e}")
        sys.exit(1)
    sys.stdout.write(json.dumps(pairs))
