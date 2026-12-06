"""
LLM-SR's experience buffer (its buffer.py, from FunSearch) and its prompt.

Programs live on islands. A prompt comes from an island drawn at random: its programs are grouped into clusters by their
signature (the score, one test here), clusters are drawn by a softmax of their scores whose temperature decays linearly
over temperature_period registrations, one program per drawn cluster, the shorter ones more likely. The prompt lists them
from worse to better as observables_v0, observables_v1, ... and ends with the empty header of the next version. A
scored sample goes back to the island of its prompt. Every reset_period seconds the weaker half of the islands is
emptied and seeded with the best program of one of the others.
"""

import time
from dataclasses import dataclass

import numpy as np

from llmsr.specification import DOCSTRING, NAME, PREAMBLE, SIGNATURE, Problem


@dataclass(frozen=True)
class Program:
    body: str  # the function body, indented by 4
    score: float


@dataclass(frozen=True)
class Prompt:
    code: str
    version_generated: int
    island_id: int


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = np.exp((logits - logits.max()) / temperature)
    return z / z.sum()


def function(version: int, body: str, docstring: str | None = None) -> str:
    docstring = docstring or f'"""Improved version of `{NAME}_v{version - 1}`."""'
    return f"def {NAME}_v{version}{SIGNATURE}:\n    {docstring}\n{body}".rstrip()


def prompt_code(problem: Problem, programs: list[Program]) -> str:
    """LLM-SR's prompt: the problem, the code above the function, the programs as versions from worse to better, then
    the header and docstring of the next version for the LLM to complete."""
    k = len(programs)
    versions = [function(v, p.body, DOCSTRING if v == 0 else None) for v, p in enumerate(programs)]
    header = function(k, "", DOCSTRING if k == 0 else None)
    return "\n\n\n".join([f'"""\n{problem.docstring()}\n"""', PREAMBLE, *versions, header]) + "\n"


class Cluster:
    def __init__(self, score: float, program: Program):
        self.score, self.programs, self.lengths = score, [program], [len(program.body)]

    def register(self, program: Program) -> None:
        self.programs.append(program)
        self.lengths.append(len(program.body))

    def sample_program(self, rng: np.random.Generator) -> Program:
        lengths = np.array(self.lengths, dtype=float)
        normalized = (lengths - lengths.min()) / (lengths.max() + 1e-6)
        return self.programs[rng.choice(len(self.programs), p=_softmax(-normalized, 1.0))]


class Island:
    def __init__(self, functions_per_prompt: int, temperature_init: float, temperature_period: int):
        self.functions_per_prompt = functions_per_prompt
        self.temperature_init, self.temperature_period = temperature_init, temperature_period
        self.clusters: dict[tuple[float, ...], Cluster] = {}
        self.num_programs = 0

    def register_program(self, program: Program, signature: tuple[float, ...]) -> None:
        if signature in self.clusters:
            self.clusters[signature].register(program)
        else:
            self.clusters[signature] = Cluster(program.score, program)
        self.num_programs += 1

    @property
    def best(self) -> Program:
        return max((p for c in self.clusters.values() for p in c.programs), key=lambda p: p.score)

    def get_programs(self, rng: np.random.Generator) -> list[Program]:
        """The programs of a prompt, from worse to better; as LLM-SR, clusters are drawn with replacement."""
        signatures = list(self.clusters)
        scores = np.array([self.clusters[s].score for s in signatures])
        period = self.temperature_period
        temperature = self.temperature_init * (1 - (self.num_programs % period) / period)
        k = min(len(signatures), self.functions_per_prompt)
        idx = rng.choice(len(signatures), size=k, p=_softmax(scores, temperature))
        chosen = [self.clusters[signatures[i]] for i in idx]
        return [c.sample_program(rng) for c in sorted(chosen, key=lambda c: c.score)]


class ExperienceBuffer:
    def __init__(self, problem: Problem, num_islands: int = 10, functions_per_prompt: int = 2,
                 temperature_init: float = 0.1, temperature_period: int = 30_000, reset_period: float = 4 * 60 * 60,
                 seed: int = 0):
        self.problem = problem
        self._island_args = (functions_per_prompt, temperature_init, temperature_period)
        self.islands = [Island(*self._island_args) for _ in range(num_islands)]
        self.best_score_per_island = np.full(num_islands, -np.inf)
        self.best_program_per_island: list[Program | None] = [None] * num_islands
        self.reset_period, self.last_reset = reset_period, time.time()
        self.rng = np.random.default_rng(seed)

    @property
    def best(self) -> Program:
        program = self.best_program_per_island[int(np.argmax(self.best_score_per_island))]
        assert program is not None, "no program is registered yet"
        return program

    def _register_in_island(self, program: Program, island_id: int) -> None:
        self.islands[island_id].register_program(program, (program.score,))
        if program.score > self.best_score_per_island[island_id]:
            self.best_score_per_island[island_id] = program.score
            self.best_program_per_island[island_id] = program

    def register_program(self, program: Program, island_id: int | None) -> None:
        """Into the island of its prompt; None (the template) into every island."""
        if island_id is None:
            for i in range(len(self.islands)):
                self._register_in_island(program, i)
        else:
            self._register_in_island(program, island_id)
        if time.time() - self.last_reset > self.reset_period:
            self.last_reset = time.time()
            self.reset_islands()

    def reset_islands(self) -> list[int]:
        """Empties the weaker half of the islands and seeds each with the best program of one of the others."""
        n = len(self.islands)
        order = np.argsort(self.best_score_per_island + 1e-6 * self.rng.standard_normal(n))  # ties broken at random
        reset, kept = order[:n // 2], order[n // 2:]
        for i in reset:
            self.islands[i] = Island(*self._island_args)
            self.best_score_per_island[i] = -np.inf
            founder = self.best_program_per_island[int(self.rng.choice(kept))]
            assert founder is not None  # a kept island scores above -inf, so it holds a program
            self._register_in_island(founder, int(i))
        return [int(i) for i in reset]

    def get_prompt(self) -> Prompt:
        island_id = int(self.rng.integers(len(self.islands)))
        programs = self.islands[island_id].get_programs(self.rng)
        return Prompt(prompt_code(self.problem, programs), len(programs), island_id)
