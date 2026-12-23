"""Prompt-variant evaluation harness with deterministic MOCK models.

Components: a prompt variant registry, mock model adapters (clearly
labelled mocks — rule-based simulators, NOT real LLMs), scorers
(exact-match, regex, rubric), and bootstrap confidence intervals.
The point is the evaluation methodology: paired comparison of prompt
variants on identical tasks with uncertainty quantification.  Any
accuracy differences reflect the mock's programmed sensitivities to
prompt features (examples, format reminders, step-by-step cues), not
measured LLM behaviour.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
import string
from dataclasses import dataclass, field

# ------------------------------------------------------------ registry
@dataclass
class PromptVariant:
    name: str
    template: str          # must contain {instruction}
    description: str = ""

    def render(self, instruction: str) -> str:
        validate_template(self.template)
        return self.template.format(instruction=instruction)


def validate_template(template: str) -> None:
    """Allow only plain {instruction}; reject attribute/index access.

    str.format field access like {instruction.__class__} or
    {instruction[0]} can leak object internals, so any other field,
    conversion, or format spec is refused.
    """
    fields = list(string.Formatter().parse(template))
    names = [name for _lit, name, _spec, _conv in fields if name is not None]
    if "instruction" not in names:
        raise ValueError("template must contain {instruction}")
    for _lit, name, spec, conversion in fields:
        if name is None:
            continue
        if name != "instruction" or conversion is not None or spec:
            raise ValueError(
                "template may only use plain {instruction}; "
                f"got field {name!r}")


class PromptRegistry:
    def __init__(self):
        self._variants: dict[str, PromptVariant] = {}

    def register(self, variant: PromptVariant) -> None:
        validate_template(variant.template)
        self._variants[variant.name] = variant

    def get(self, name: str) -> PromptVariant:
        return self._variants[name]

    def names(self) -> list[str]:
        return list(self._variants)


def default_registry() -> PromptRegistry:
    registry = PromptRegistry()
    registry.register(PromptVariant(
        "zero_shot", "{instruction}", "Instruction only."))
    registry.register(PromptVariant(
        "few_shot",
        "Examples:\nQ: What is 2 + 3? Answer with the number only.\nA: 5\n"
        "Q: Classify the sentiment as positive or negative: 'The film was "
        "great.' Answer with one word.\nA: positive\n"
        "Q: Extract the city from: 'Ana moved to Oslo in 2010.' Answer "
        "with the city only.\nA: Oslo\n"
        "Q: Reply with exactly this format: RESULT: BETA\nA: RESULT: BETA\n"
        "Now answer:\n{instruction}",
        "Four worked examples before the instruction."))
    registry.register(PromptVariant(
        "step_by_step",
        "{instruction}\nThink step by step, then give the final answer "
        "on its own line.",
        "Chain-of-thought style cue."))
    registry.register(PromptVariant(
        "format_reminder",
        "{instruction}\nFollow the requested format exactly. Do not add "
        "explanations or extra words.",
        "Explicit format constraint."))
    registry.register(PromptVariant(
        "few_shot_plus_format",
        "Examples:\nQ: What is 2 + 3? Answer with the number only.\nA: 5\n"
        "Q: Classify the sentiment as positive or negative: 'The film was "
        "great.' Answer with one word.\nA: positive\n"
        "Now answer:\n{instruction}\nFollow the requested format exactly. "
        "Do not add explanations or extra words.",
        "Examples plus format reminder."))
    return registry


# ------------------------------------------------------------ mock model
class MockModel:
    """Deterministic rule-based MOCK — not an LLM.

    It 'solves' tasks with programmed success probabilities that depend
    on prompt features, using a hash of (variant, task) as a stable
    random draw, so runs are exactly reproducible.  Failures produce
    plausible wrong outputs (off-by-one arithmetic, flipped label,
    verbose wrappers that break exact-match, wrong extracted field).
    """

    label = "MOCK (rule-based simulator, not an LLM)"

    # base success probability per family, and additive prompt effects
    _BASE = {"arithmetic": 0.62, "sentiment": 0.78,
             "extraction": 0.70, "format": 0.55}
    _EFFECTS = {  # feature -> {family: delta}
        "examples": {"arithmetic": 0.10, "sentiment": 0.10,
                     "extraction": 0.15, "format": 0.25},
        "step_by_step": {"arithmetic": 0.22, "sentiment": 0.0,
                         "extraction": 0.0, "format": -0.20},
        "format_reminder": {"arithmetic": 0.05, "sentiment": 0.05,
                            "extraction": 0.05, "format": 0.30},
    }

    def __init__(self, name: str = "mock-v1"):
        self.name = name

    def _draw(self, variant: str, task_id: str) -> float:
        digest = hashlib.md5(f"{self.name}|{variant}|{task_id}".encode(), usedforsecurity=False).digest()
        return int.from_bytes(digest[:8], "little") / 2 ** 64

    def _features(self, prompt: str) -> set[str]:
        features = set()
        if "Examples:" in prompt:
            features.add("examples")
        if "step by step" in prompt.lower():
            features.add("step_by_step")
        if "format exactly" in prompt.lower():
            features.add("format_reminder")
        return features

    def generate(self, prompt: str, task, variant_name: str) -> str:
        prob = self._BASE[task.family]
        for feature in self._features(prompt):
            prob += self._EFFECTS[feature][task.family]
        prob = min(max(prob, 0.02), 0.98)
        correct = self._draw(variant_name, task.task_id) < prob
        verbose = "step_by_step" in self._features(prompt)
        if correct:
            answer = task.expected
            return f"Working through it carefully.\n{answer}" if verbose else answer
        # Plausible failure modes per family.
        if task.family == "arithmetic":
            wrong = str(int(task.expected) + 1)
        elif task.family == "sentiment":
            wrong = "negative" if task.expected == "positive" else "positive"
        elif task.family == "extraction":
            wrong = task.meta["name"]  # extracted the wrong field
        else:
            wrong = task.expected.lower()  # broke the exact format
        if verbose:
            return f"Working through it carefully.\n{wrong}"
        if "examples" not in self._features(prompt) and self._draw(
                variant_name + ":verbose", task.task_id) < 0.3:
            return f"The answer is {wrong}."
        return wrong


# ------------------------------------------------------------ scorers
def _normalise(text: str) -> str:
    return " ".join(text.strip().lower().split()).rstrip(".")


def exact_match(output: str, expected: str) -> float:
    return float(_normalise(output) == _normalise(expected))


MAX_REGEX_PATTERN_CHARS = 500
MAX_REGEX_OUTPUT_CHARS = 10_000
# Nested quantifiers such as (a+)+ / (a*)* / (\w+\s?)* are the classic
# catastrophic-backtracking (ReDoS) shape; also reject quantified groups
# containing alternation with a quantifier, e.g. (a|aa)+.
_NESTED_QUANTIFIER = re.compile(
    r"\((?:[^()\\]|\\.)*(?:[+*]|\{\d+,?\d*\})"
    r"(?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\d+,?\d*\})")
_ALT_QUANTIFIER = re.compile(
    r"\((?:[^()\\]|\\.)*\|(?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\d+,?\d*\})")


def regex_score(output: str, pattern: str) -> float:
    """Regex scorer with ReDoS guards (length caps + nested quantifiers)."""
    if len(pattern) > MAX_REGEX_PATTERN_CHARS:
        raise ValueError(
            f"regex pattern too long ({len(pattern)} > {MAX_REGEX_PATTERN_CHARS})")
    if len(output) > MAX_REGEX_OUTPUT_CHARS:
        raise ValueError(
            f"output too long to score ({len(output)} > {MAX_REGEX_OUTPUT_CHARS})")
    if _NESTED_QUANTIFIER.search(pattern) or _ALT_QUANTIFIER.search(pattern):
        raise ValueError("regex pattern rejected: nested/ambiguous quantifier "
                         "(catastrophic-backtracking risk)")
    return float(re.search(pattern, output, flags=re.IGNORECASE) is not None)


def rubric_score(output: str, expected: str, max_words: int = 12) -> float:
    """Partial credit: contains expected (0.6) + concise (0.2) + no
    hedging phrases (0.2)."""
    score = 0.0
    if _normalise(expected) in _normalise(output):
        score += 0.6
    if len(output.split()) <= max_words:
        score += 0.2
    if not re.search(r"\b(maybe|probably|i think|not sure)\b", output.lower()):
        score += 0.2
    return round(score, 4)


SCORERS = {"exact_match": exact_match, "rubric": rubric_score}


# ------------------------------------------------------------ statistics
def bootstrap_ci(scores: list[float], n_resamples: int = 2000,
                 seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CI for the mean score."""
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) \
            or not 1 <= n_resamples <= 100_000:
        raise ValueError("n_resamples must be an int in [1, 100000]")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be finite and in (0, 1)")
    if len(scores) > 100_000:
        raise ValueError("too many scores (limit 100000)")
    if any(not math.isfinite(x) for x in scores):
        raise ValueError("scores must be finite")
    if not scores:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    rng = random.Random(seed)
    n = len(scores)
    means = []
    for _ in range(n_resamples):
        means.append(sum(scores[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return {"mean": round(sum(scores) / n, 4),
            "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n": n}


def paired_difference_ci(scores_a: list[float], scores_b: list[float],
                         n_resamples: int = 2000, seed: int = 1) -> dict:
    """Bootstrap CI for mean(a - b) on paired tasks."""
    if len(scores_a) != len(scores_b):
        raise ValueError("paired scores must have equal length")
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    result = bootstrap_ci(diffs, n_resamples=n_resamples, seed=seed)
    result["significant"] = bool(result["ci_low"] > 0 or result["ci_high"] < 0)
    return result


@dataclass
class VariantResult:
    name: str
    scores: dict = field(default_factory=dict)       # scorer -> list[float]
    by_family: dict = field(default_factory=dict)    # family -> mean EM


def evaluate_variant(variant: PromptVariant, model: MockModel, tasks) -> VariantResult:
    result = VariantResult(name=variant.name)
    result.scores = {name: [] for name in SCORERS}
    family_scores: dict[str, list[float]] = {}
    for task in tasks:
        output = model.generate(variant.render(task.instruction), task, variant.name)
        for scorer_name, scorer in SCORERS.items():
            result.scores[scorer_name].append(scorer(output, task.expected))
        family_scores.setdefault(task.family, []).append(
            exact_match(output, task.expected))
    result.by_family = {fam: round(sum(v) / len(v), 4)
                        for fam, v in sorted(family_scores.items())}
    return result
