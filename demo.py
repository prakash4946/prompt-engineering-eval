"""Compare prompt variants on synthetic tasks with a MOCK model.

Writes results.json: per-variant exact-match and rubric means with
bootstrap 95% CIs, per-family exact-match, and paired differences
versus the zero-shot baseline.  The model is a deterministic
rule-based mock (labelled as such) — this evaluates the harness and
methodology, not any real LLM.
"""
import json
from pathlib import Path

from src.data import generate_tasks
from src.harness import (MockModel, bootstrap_ci, default_registry,
                         evaluate_variant, paired_difference_ci)


def main() -> None:
    tasks = generate_tasks(n_per_family=40, seed=5)
    registry = default_registry()
    model = MockModel()

    results_by_variant = {}
    raw_scores = {}
    for name in registry.names():
        result = evaluate_variant(registry.get(name), model, tasks)
        raw_scores[name] = result.scores["exact_match"]
        results_by_variant[name] = {
            "exact_match": bootstrap_ci(result.scores["exact_match"]),
            "rubric": bootstrap_ci(result.scores["rubric"], seed=2),
            "exact_match_by_family": result.by_family,
        }

    baseline = raw_scores["zero_shot"]
    paired = {
        name: paired_difference_ci(scores, baseline)
        for name, scores in raw_scores.items() if name != "zero_shot"
    }

    results = {
        "model": model.label,
        "data": "synthetic tasks (arithmetic/sentiment/extraction/format)",
        "n_tasks": len(tasks),
        "variants": results_by_variant,
        "paired_exact_match_difference_vs_zero_shot": paired,
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    print(f"Model: {model.label}; tasks: {len(tasks)}")
    for name, row in results_by_variant.items():
        em = row["exact_match"]
        print(f"{name:22s} EM {em['mean']:.3f} "
              f"[{em['ci_low']:.3f}, {em['ci_high']:.3f}]  "
              f"rubric {row['rubric']['mean']:.3f}  {row['exact_match_by_family']}")
    for name, diff in paired.items():
        print(f"vs zero_shot {name:22s} diff {diff['mean']:+.3f} "
              f"[{diff['ci_low']:+.3f}, {diff['ci_high']:+.3f}] "
              f"significant={diff['significant']}")
    print("Wrote results.json")


if __name__ == "__main__":
    main()
