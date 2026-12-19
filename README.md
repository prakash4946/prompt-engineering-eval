# Prompt Engineering Evaluation Harness

A prompt-variant comparison harness: variant registry, scorers
(exact-match / regex / rubric), bootstrap confidence intervals, and
paired comparisons — run against deterministic **mock** models.

> Honesty note: the "model" is a rule-based mock simulator, clearly
> labelled in code and output. It has programmed sensitivities to
> prompt features (examples, format reminders, step-by-step cues).
> This project evaluates the *methodology*; the numbers say nothing
> about any real LLM.

## Problem

Compare prompt variants on identical tasks and decide whether an
observed difference is real or noise — the part of prompt engineering
that is usually skipped.

## Approach

- **Synthetic tasks** (`src/data.py`): 160 tasks across arithmetic,
  sentiment classification, field extraction, and format following,
  with programmatically known answers.
- **Registry** (`src/harness.py`): five variants — `zero_shot`,
  `few_shot`, `step_by_step`, `format_reminder`,
  `few_shot_plus_format` — as templates with an `{instruction}` slot.
- **Mock model**: deterministic (hash-seeded) rule-based simulator
  whose success probability depends on detected prompt features, with
  plausible failure modes (off-by-one arithmetic, flipped label,
  wrong extracted field, broken format, verbose wrappers).
- **Scorers**: normalised exact-match, regex match, and a rubric
  (contains expected + concise + no hedging) for partial credit.
- **Statistics**: percentile bootstrap 95% CIs per variant, and
  paired bootstrap CIs for the difference versus the zero-shot
  baseline on the same tasks.

## How to run

```bash
pip install -r requirements.txt   # core is stdlib only
python3 demo.py                   # compares variants, writes results.json
python3 -m unittest discover -s tests
```

## Actual results (from `demo.py`, 160 tasks, mock model)

| Variant | Exact-match | 95% CI | Rubric |
|---|---|---|---|
| zero_shot | 0.744 | [0.675, 0.812] | 0.869 |
| few_shot | 0.831 | [0.775, 0.887] | 0.899 |
| step_by_step | 0.000 | [0.000, 0.000] | 0.899 |
| format_reminder | 0.812 | [0.750, 0.875] | 0.891 |
| few_shot_plus_format | **0.906** | [0.863, 0.950] | 0.944 |

Paired vs zero-shot: `few_shot_plus_format` +0.163 [0.087, 0.244]
(significant); `few_shot` +0.087 and `format_reminder` +0.069 are
**not** significant at n=160 — exactly the kind of over-claim the
paired CI exists to prevent. `step_by_step` scores EM 0.000 because
its reasoning preamble breaks exact-match on every task, while its
rubric score (0.899) shows the answers are usually present — a
scorer/prompt mismatch that real evals hit constantly. Per-family
breakdowns are in `results.json`.

## Limitations

- Mock model with invented effect sizes; swapping in a real LLM API
  adapter is required before drawing any prompt conclusions.
- Synthetic tasks are short and unambiguous compared with real
  workloads; no human/LLM-judge scoring is included.
- Bootstrap CIs assume tasks are i.i.d. draws from a task population.
