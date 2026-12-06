import json
from typing import Any

import numpy as np
import pytest

from llmsr.buffer import ExperienceBuffer, Program, prompt_code
from llmsr.evaluator import evaluate, extract_body
from llmsr.pipeline import Config, run
from llmsr.specification import Problem, fit, modes, stability

TINY = Problem("-0.5*D(u**2) + 0.08*D(u,2)", n=64, n_time=9, level=2, n_fit=20, n_probe=10)


def test_an_exactly_invariant_span_has_the_same_kernels_on_every_distribution():
    """The heat equation is linear and the coarse-graining a sharp cutoff: span(u) is invariant, its kernel is
    exp(-nu k^2 dt) per mode whatever the initial states, so u alone scores 0 up to rounding."""
    heat = Problem("0.1*D(u,2)", n=64, n_time=9, level=2, n_fit=20, n_probe=10)
    e = evaluate("    return []", heat)
    assert e.stability is not None
    assert e.score == pytest.approx(0, abs=1e-10) and e.stability.across < 1e-10


def test_the_score_is_the_difference_of_the_kernels_across_distributions_left_after_the_noise():
    d = TINY.data
    assert d.distributions == (0, 1, 2, 3, 4) and d.u[0, "a"].shape == (20, 9, 15) and d.u[0, "probe"].shape == (10, 9, 15)
    e = evaluate("    return [u**2]", TINY)
    s = e.stability
    assert s is not None and e.n_observables == 1 and s.across > s.noise > 0
    assert e.score == pytest.approx(-np.sqrt(s.across**2 - s.noise**2))
    assert set(s.d) == {(i, j) for i in range(5) for j in range(i + 1, 5)}
    # the kernels are those of g = (u, u^2), fitted on one sample of one distribution
    g = modes(d.u[0, "a"], (d.u[0, "a"] ** 2)[..., None])
    assert fit(g, TINY.n_lags).shape == (TINY.n_lags, 15, 2, 2)


def test_the_score_is_set_by_the_worst_row():
    e = evaluate("    return [u**2, u**3]", TINY)
    s = e.stability
    assert s is not None and len(s.rows) == 3 and s.u_row == s.rows[0]
    assert e.score == pytest.approx(-max(s.rows)) and s.rows[s.worst] == max(s.rows)


def test_observables_the_data_cannot_predict_do_not_game_the_score():
    """Noise-like observables used to bring the score to 0: pooled over the rows, their large steps and poorly
    determined fits swamped the difference in the u row. Row by row, the u row still sets the score."""
    template = evaluate("    return []", TINY).score
    assert template is not None and template < -0.05
    junk = evaluate("    return [np.sin(a * u) for a in (300.0, 700.0, 1000.0, 1300.0, 1700.0)]", TINY)
    assert junk.score is not None and junk.stability is not None
    assert junk.score <= -junk.stability.u_row and junk.score < 0.5 * template
    constant = evaluate("    return [np.ones_like(u)]", TINY)  # a row that never moves: d = 0, not 0 / 0
    assert constant.stability is not None and constant.stability.rows[1] == 0
    assert constant.score == pytest.approx(template)


def test_the_score_does_not_depend_on_the_units_of_the_observables():
    a, b = evaluate("    return [u**2]", TINY), evaluate("    return [1000 * u**2]", TINY)
    assert a.score == pytest.approx(b.score, rel=1e-6)


def test_distributions_whose_simulations_blow_up_are_left_out():
    observables = {key: np.zeros((*u.shape, 0)) for key, u in TINY.data.u.items()}
    assert stability(TINY, observables).u_row >= 0  # every sample has its observables
    small: dict[str, Any] = dict(n=64, n_time=9, level=2, n_fit=4, n_probe=2)
    kpz = Problem("-D(u)**2 + 0.08*D(u,2)", distributions=((1.2, 3.0), (40.0, 3.0), (0.7, 3.0)), **small)
    assert kpz.data.distributions == (0, 2) and (1, "a") not in kpz.data.u
    with pytest.raises(ValueError, match="needs 2"):
        Problem("-D(u)**2 + 0.08*D(u,2)", distributions=((1.2, 3.0), (40.0, 3.0)), **small).data


@pytest.mark.parametrize("body, reason", [
    ("    return [np.roll(u, -1, axis=0)]", "depends on the other snapshots"),  # the next snapshot: a leak of the data
    ("    import os\n    return []", "imports are not allowed"),
    ("    return [u.__class__]", "'__class__' is not allowed"),
    ("    return [np.save]", "'save' is not allowed"),
    ("    return [open('x')]", "'open' is not allowed"),
    ("    return u**2", "must return a list"),
    ("    return [u**2] * 11", "at most 10"),
    ("    return [1 / (u - u)]", "not finite"),
    ("    while True:\n        pass", "timed out"),
])
def test_a_program_that_cheats_escapes_or_fails_has_no_score(body, reason):
    e = evaluate(body, TINY, timeout=3)
    assert e.score is None and reason in e.error


def test_any_numpy_function_of_a_snapshot_is_an_observable():
    e = evaluate("    m = u.mean(axis=-1, keepdims=True)\n    return [np.tanh(u - m), derivative(u, dx, 2)**2]", TINY)
    assert e.score is not None and e.n_observables == 2


def test_the_body_is_cut_out_of_a_sample_as_llm_sr_does():
    chat = ("Here it is:\n```python\ndef observables_v2(u, dx):\n    \"\"\"doc\"\"\"\n    u_x = derivative(u, dx)\n"
            "    return [u**2, u_x**2]\n```\nThis adds u_x^2.")
    assert extract_body(chat) == '    """doc"""\n    u_x = derivative(u, dx)\n    return [u**2, u_x**2]'
    assert extract_body("u_x = derivative(u, dx)\nreturn [u_x**2]") == "    u_x = derivative(u, dx)\n    return [u_x**2]"
    helper = "def observables_v2(u, dx):\n    return [u**2]\n\ndef helper():\n    pass"
    assert extract_body(helper) == "    return [u**2]"  # the function only
    assert extract_body("    return [u**2]\n    return [u**3") == "    return [u**2]"  # trimmed until it parses
    assert extract_body("no code at all") == ""


def test_the_prompt_lists_the_programs_from_worse_to_better_and_asks_for_the_next_version():
    code = prompt_code(TINY, [Program("    return []", -0.5), Program("    return [u**2]", -0.1)])
    assert code.index("def observables_v0") < code.index("return []") < code.index("def observables_v1") \
        < code.index("return [u**2]") < code.index("def observables_v2")
    assert code.rstrip().endswith('"""Improved version of `observables_v1`."""')
    assert "def derivative" in code and "Mori-Zwanzig" in code and TINY.rhs not in code
    assert "Koopman observables O_1(u)" in prompt_code(TINY, [])  # the docstring of the first version
    # the buffer draws the programs of a prompt from one island, from worse to better
    buffer = ExperienceBuffer(TINY, num_islands=1, temperature_init=1e6)  # all clusters equally likely
    for body, s in [("    return []", -0.5), ("    return [u**2]", -0.1)]:
        buffer.register_program(Program(body, s), None)
    for _ in range(10):
        shown = buffer.islands[0].get_programs(buffer.rng)
        assert len(shown) == 2 and shown[0].score <= shown[1].score
    prompt = buffer.get_prompt()
    assert prompt.version_generated == 2 and prompt.island_id == 0 and "def observables_v2" in prompt.code


def test_islands_are_reset_to_the_best_programs_of_the_others():
    buffer = ExperienceBuffer(TINY, num_islands=4)
    buffer.register_program(Program("    return []", -0.5), None)
    buffer.register_program(Program("    return [u**2]", -0.1), 2)
    reset = buffer.reset_islands()
    assert len(reset) == 2 and 2 not in reset
    assert all(buffer.islands[i].best.score in (-0.5, -0.1) for i in reset)
    assert buffer.best.score == -0.1


class _Scripted:
    def __init__(self, samples):
        self.samples, self.prompts = list(samples), []

    def draw_samples(self, prompt, n):
        self.prompts.append(prompt)
        return [self.samples.pop(0) for _ in range(n)]


def test_the_search_registers_scored_samples_and_finds_the_best(tmp_path):
    sampler = _Scripted(["    return [u**2]", "    import os", "```python\n    return [u**2, u**3]\n```", "nonsense"])
    result = run(sampler, TINY, Config(max_samples=4, samples_per_prompt=2, num_islands=2), log_dir=tmp_path, log=lambda *_: None)
    assert [s["score"] is not None for s in result.samples] == [True, False, True, False]
    scores = [s["score"] for s in result.samples if s["score"] is not None] + [evaluate("    return []", TINY).score]
    assert result.best.score == max(scores)
    assert len(sampler.prompts) == 2 and "def observables_v1" in sampler.prompts[0]  # u alone is shown first
    lines = (tmp_path / "samples.jsonl").read_text().splitlines()
    assert len(lines) == 4 and json.loads(lines[1])["error"].startswith("imports")
    assert json.loads(lines[-1])["best"] == pytest.approx(result.best.score)
    # programs go back to the island of their prompt
    on_islands = [sum(len(c.programs) for c in island.clusters.values()) for island in result.buffer.islands]
    assert sum(on_islands) == 2 + 2  # the template on both islands, two scored samples


def test_the_environment_file_sets_only_real_values_that_are_not_set_already(tmp_path, monkeypatch):
    from llmsr.pipeline import PLACEHOLDER, load_env

    for key in ("LLMSR_TEST_A", "LLMSR_TEST_B", "LLMSR_TEST_C", "LLMSR_TEST_D"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LLMSR_TEST_D", "kept")
    env = tmp_path / ".env"
    env.write_text(f"# a comment\nLLMSR_TEST_A = 'x'\nLLMSR_TEST_B={PLACEHOLDER}\nLLMSR_TEST_C=\nLLMSR_TEST_D=new\nno equals sign\n")
    assert load_env(env) == ["LLMSR_TEST_A"]
    import os
    assert os.environ["LLMSR_TEST_A"] == "x" and "LLMSR_TEST_B" not in os.environ and os.environ["LLMSR_TEST_D"] == "kept"


def test_the_api_sampler_speaks_the_openai_chat_api_and_retries_server_errors(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from llmsr.pipeline import INSTRUCTION, OpenAISampler

    requests = []

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), body))
            if len(requests) == 1:  # one server error first: retried
                self.send_response(500)
                self.end_headers()
                return
            reply = {"choices": [{"message": {"content": "<think>def other(): pass</think>\n    return [u**2]"}}]}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for key in ("LLMSR_TEMPERATURE", "LLMSR_MAX_TOKENS", "LLMSR_API_KEY"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("LLMSR_MODEL", "some-model")
        monkeypatch.setenv("LLMSR_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1/")
        monkeypatch.setenv("LLMSR_API_KEY", "secret")
        sampler = OpenAISampler.from_env(workers=1)
        monkeypatch.setattr("time.sleep", lambda s: None)
        samples = sampler.draw_samples("def observables_v1(...):", 2)
    finally:
        server.shutdown()
    assert [extract_body(s) for s in samples] == ["    return [u**2]"] * 2  # the reasoning is dropped
    assert len(requests) == 3  # the failed request was sent again
    path, auth, body = requests[-1]
    assert path == "/v1/chat/completions" and auth == "Bearer secret"
    assert body["model"] == "some-model" and body["temperature"] == 0.8 and "max_tokens" not in body
    assert body["messages"] == [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": "def observables_v1(...):"}]


def test_the_api_sampler_settings_come_from_the_environment(monkeypatch):
    from llmsr.pipeline import OpenAISampler

    for key in ("LLMSR_BASE_URL", "LLMSR_API_KEY", "LLMSR_MAX_TOKENS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LLMSR_MODEL", "m")
    monkeypatch.setenv("LLMSR_TEMPERATURE", "none")
    s = OpenAISampler.from_env()
    assert (s.model, s.base_url, s.api_key, s.temperature) == ("m", "https://api.openai.com/v1", None, None)
    monkeypatch.delenv("LLMSR_MODEL")
    with pytest.raises(ValueError, match="LLMSR_MODEL"):
        OpenAISampler.from_env()


def test_the_kernels_of_the_picked_equation_are_fitted_on_every_distribution():
    from llmsr.evaluator import fitted_kernels

    kernels = fitted_kernels("    return [u**2]", TINY)
    assert kernels.shape == (TINY.n_lags, 15, 2, 2) and np.all(np.isfinite(kernels))


def test_the_observables_read_as_formulas():
    from llmsr.formulas import formulas

    body = "    u_x = derivative(u, dx)\n    return [u**p for p in range(2, 4)] + [np.tanh(u), derivative(u**2, dx), u_x**2]"
    assert formulas(body) == ["u^2", "u^3", "tanh(u)", "2*u*u_x", "u_x^2"]
    assert (formulas(body, latex=True) or [])[-1:] == ["u_{x}^{2}"]
    assert formulas("    return [u[:, 0]]") is None  # indexing has no formula
    assert formulas("    import os\n    return []") is None  # the sandbox's check applies
