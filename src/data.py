"""Synthetic evaluation tasks for prompt-variant comparison.

Four task families (arithmetic, sentiment classification, field
extraction, format following) with programmatically known answers.
These tasks exist to exercise the evaluation harness — scorers,
bootstrap intervals, variant comparison — with deterministic mock
models.  They say nothing about any real LLM's ability.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Task:
    task_id: str
    family: str
    instruction: str
    expected: str
    meta: dict = field(default_factory=dict)


_POS = ["wonderful", "excellent", "delightful", "superb", "fantastic"]
_NEG = ["terrible", "awful", "dreadful", "horrible", "disappointing"]
_NAMES = ["Amara", "Bruno", "Clara", "Dmitri", "Esme", "Felix", "Greta",
          "Hiro", "Ines", "Jonas"]
_CITIES = ["Lisbon", "Oslo", "Kyoto", "Denver", "Porto", "Riga", "Sydney"]


def generate_tasks(n_per_family: int = 40, seed: int = 5) -> list[Task]:
    rng = random.Random(seed)
    tasks: list[Task] = []
    for i in range(n_per_family):
        a, b = rng.randint(3, 49), rng.randint(3, 49)
        op = rng.choice(["+", "-", "*"])
        value = {"+" : a + b, "-": a - b, "*": a * b}[op]
        tasks.append(Task(f"arith-{i}", "arithmetic",
                          f"What is {a} {op} {b}? Answer with the number only.",
                          str(value), {"a": a, "b": b, "op": op}))

        positive = rng.random() < 0.5
        word = rng.choice(_POS if positive else _NEG)
        label = "positive" if positive else "negative"
        tasks.append(Task(f"sent-{i}", "sentiment",
                          f"Classify the sentiment as positive or negative: "
                          f"'The film was {word}.' Answer with one word.",
                          label, {"word": word, "label": label}))

        name, city, year = rng.choice(_NAMES), rng.choice(_CITIES), rng.randint(1990, 2024)
        tasks.append(Task(f"extract-{i}", "extraction",
                          f"Extract the city from: '{name} moved to {city} in {year}.' "
                          f"Answer with the city only.",
                          city, {"name": name, "city": city, "year": year}))

        word2 = rng.choice(["alpha", "bravo", "cobalt", "delta", "ember"])
        tasks.append(Task(f"format-{i}", "format",
                          f"Reply with exactly this format: RESULT: {word2.upper()}",
                          f"RESULT: {word2.upper()}", {"word": word2}))
    return tasks
