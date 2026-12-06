"""
LLM-SR's search loop (its pipeline.py and sampler.py) for the Koopman observables of a coarse-grained field.

    buffer <- the template (u alone), scored, on every island
    until max_samples: prompt <- buffer.get_prompt(); the LLM completes it samples_per_prompt times; each sample is
    cut to its function body, run, scored by the stability of the Mori-Zwanzig kernels of its observables, and
    registered on the island of its prompt if it has a score

The LLM is frozen, as in LLM-SR: it learns nothing but what the prompts show it. Defaults are those of LLM-SR's
config.py.
"""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from llmsr.buffer import ExperienceBuffer, Program
from llmsr.evaluator import evaluate, extract_body
from llmsr.specification import NAME, TEMPLATE_BODY, Problem

# LLM-SR's instruction to its local LLM, for this function
INSTRUCTION = ("You are a helpful assistant tasked with discovering mathematical function structures for scientific "
               f"systems. Complete the last '{NAME}' function below, considering the physical meaning and relationships "
               "of inputs.")


class Sampler(Protocol):
    def draw_samples(self, prompt: str, n: int) -> list[str]: ...


@dataclass
class HFSampler:
    """A causal LM with a chat template, as LLM-SR's local LLM: the instruction, then the code to complete."""

    model: Any
    tokenizer: Any
    temperature: float = 0.8
    max_new_tokens: int = 512

    @classmethod
    def from_pretrained(cls, name: str, device: str | None = None, **kwargs) -> "HFSampler":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        model: Any = AutoModelForCausalLM.from_pretrained(name)
        return cls(model.to(device), AutoTokenizer.from_pretrained(name), **kwargs)

    def draw_samples(self, prompt: str, n: int) -> list[str]:
        import torch

        messages = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": prompt}]
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        ids = torch.tensor([list(ids["input_ids"] if hasattr(ids, "keys") else ids)], device=self.model.device)
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
                                      temperature=self.temperature, max_new_tokens=self.max_new_tokens,
                                      num_return_sequences=n, pad_token_id=pad)
        return [self.tokenizer.decode(row[ids.shape[1]:], skip_special_tokens=True) for row in out]


PLACEHOLDER = "your-api-key-here"  # the value of LLMSR_API_KEY in a fresh .env


def load_env(path: str | Path = ".env") -> list[str]:
    """Sets the variables of an environment file (KEY=VALUE lines, # comments) that are not set already, and returns
    their names. An empty value or the placeholder is skipped."""
    names = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        value = value.strip("'\"")
        if value and value != PLACEHOLDER and key not in os.environ:
            os.environ[key] = value
            names.append(key)
    return names


@dataclass
class OpenAISampler:
    """LLM-SR's API LLM, on any server of the OpenAI chat completions API (OpenAI, DeepSeek, Qwen, OpenRouter, a local
    vLLM or Ollama server, ...): the instruction as the system message, the code as the user message, one request per
    sample (in parallel). Standard library only. Reasoning a model writes inside <think> ... </think> is dropped."""

    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = None  # None or "": no Authorization header, e.g. for a local server
    temperature: float | None = 0.8  # None: the server's default, for models that accept no temperature
    max_tokens: int | None = None  # None: the server's default
    workers: int = 4  # requests at a time
    timeout: float = 600.0  # seconds per request
    retries: int = 4  # on a rate limit, a server error or a broken connection, with exponential backoff

    @classmethod
    def from_env(cls, **kwargs) -> "OpenAISampler":
        """From LLMSR_MODEL, LLMSR_BASE_URL, LLMSR_API_KEY, LLMSR_TEMPERATURE ("none" to send no temperature) and
        LLMSR_MAX_TOKENS (see load_env); an unset variable keeps the default."""
        get = lambda name: os.environ.get(name) or None
        env: dict[str, Any] = {"model": get("LLMSR_MODEL"), "base_url": get("LLMSR_BASE_URL"),
                               "api_key": get("LLMSR_API_KEY")}
        if max_tokens := get("LLMSR_MAX_TOKENS"):
            env["max_tokens"] = int(max_tokens)
        if t := get("LLMSR_TEMPERATURE"):
            env["temperature"] = None if t.lower() == "none" else float(t)
        env = {k: v for k, v in env.items() if v is not None or k == "temperature"} | kwargs
        if "model" not in env:
            raise ValueError("set LLMSR_MODEL in .env")
        return cls(**env)

    def _request(self, prompt: str) -> dict:
        import urllib.error
        import urllib.request

        body = {"model": self.model,
                "messages": [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": prompt}]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions",
                                         data=json.dumps(body).encode(), headers=headers, method="POST")
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if (e.code != 429 and e.code < 500) or attempt == self.retries:
                    raise RuntimeError(f"{self.base_url}: HTTP {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.retries:
                    raise RuntimeError(f"{self.base_url}: {e}") from None
            time.sleep(min(2 ** attempt, 30))
        raise AssertionError("unreachable")

    def _sample(self, prompt: str) -> str:
        choices = self._request(prompt).get("choices") or [{}]
        text = (choices[0].get("message") or {}).get("content") or ""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    def draw_samples(self, prompt: str, n: int) -> list[str]:
        with ThreadPoolExecutor(min(n, self.workers)) as pool:
            return list(pool.map(self._sample, [prompt] * n))


def load_samples(log_dir: str | Path) -> list[dict]:
    """The samples of a run, from its samples.jsonl."""
    return [json.loads(line) for line in (Path(log_dir) / "samples.jsonl").read_text().splitlines() if line]


@dataclass(frozen=True)
class Config:
    max_samples: int = 200
    samples_per_prompt: int = 4
    functions_per_prompt: int = 2
    num_islands: int = 10
    reset_period: float = 4 * 60 * 60  # seconds
    cluster_sampling_temperature_init: float = 0.1
    cluster_sampling_temperature_period: int = 30_000
    evaluate_timeout_seconds: float = 30.0
    seed: int = 0  # of the choice of islands, clusters and programs


@dataclass
class Result:
    best: Program
    buffer: ExperienceBuffer
    samples: list[dict] = field(default_factory=list)  # per sample: order, island, body, score, error, best so far


def run(sampler: Sampler, problem: Problem, config: Config = Config(), log_dir: str | Path | None = None,
        log=print) -> Result:
    """LLM-SR on a problem; log_dir: every sample written to samples.jsonl there (replacing an earlier run), with the
    config in config.json."""
    template = evaluate(TEMPLATE_BODY, problem, config.evaluate_timeout_seconds)
    if template.score is None:
        raise RuntimeError(f"the template does not score: {template.error}")
    buffer = ExperienceBuffer(problem, config.num_islands, config.functions_per_prompt,
                              config.cluster_sampling_temperature_init, config.cluster_sampling_temperature_period,
                              config.reset_period, config.seed)
    buffer.register_program(Program(TEMPLATE_BODY, template.score), None)
    result = Result(buffer.best, buffer)
    log(f"template (u alone): score {template.score:+.4f} (distributions {list(problem.data.distributions)})")
    path = None
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        (Path(log_dir) / "config.json").write_text(json.dumps({"config": asdict(config), "problem": asdict(problem)}, indent=2))
        path = Path(log_dir) / "samples.jsonl"
        path.write_text("")  # a new run
    while len(result.samples) < config.max_samples:
        prompt = buffer.get_prompt()
        start = time.time()
        samples = sampler.draw_samples(prompt.code, config.samples_per_prompt)
        sample_time = (time.time() - start) / max(len(samples), 1)
        for sample in samples:
            start = time.time()
            e = evaluate(extract_body(sample), problem, config.evaluate_timeout_seconds)
            if e.score is not None:
                buffer.register_program(Program(e.body, e.score), prompt.island_id)
                if e.score > result.best.score:
                    result.best = buffer.best
                    log(f"sample {len(result.samples) + 1}: best score {e.score:+.4f} with {e.n_observables} "
                        f"observables\n{e.body}")
            record = dict(order=len(result.samples) + 1, island=prompt.island_id, sample=sample, body=e.body,
                          score=e.score, n_observables=e.n_observables, error=e.error, best=result.best.score,
                          across=e.stability.across if e.stability else None,
                          noise=e.stability.noise if e.stability else None,
                          u_row=e.stability.u_row if e.stability else None,
                          sample_time=sample_time, evaluate_time=time.time() - start)
            result.samples.append(record)
            if path is not None:
                with path.open("a") as f:
                    f.write(json.dumps(record) + "\n")
    return result
