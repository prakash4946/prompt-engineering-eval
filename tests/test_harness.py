import unittest

from src.data import generate_tasks
from src.harness import (MockModel, PromptRegistry, PromptVariant,
                         bootstrap_ci, default_registry, evaluate_variant,
                         exact_match, paired_difference_ci, regex_score,
                         rubric_score)


class TestRegistry(unittest.TestCase):
    def test_render_and_validation(self):
        registry = PromptRegistry()
        registry.register(PromptVariant("v", "Do: {instruction}"))
        self.assertEqual(registry.get("v").render("x"), "Do: x")
        with self.assertRaises(ValueError):
            registry.register(PromptVariant("bad", "no placeholder"))

    def test_default_registry_variants(self):
        self.assertIn("zero_shot", default_registry().names())
        self.assertGreaterEqual(len(default_registry().names()), 4)


class TestScorers(unittest.TestCase):
    def test_exact_match_normalisation(self):
        self.assertEqual(exact_match(" Oslo. ", "oslo"), 1.0)
        self.assertEqual(exact_match("The answer is Oslo.", "Oslo"), 0.0)

    def test_regex_and_rubric(self):
        self.assertEqual(regex_score("RESULT: ALPHA", r"^RESULT: [A-Z]+$"), 1.0)
        self.assertGreater(rubric_score("Oslo", "Oslo"),
                           rubric_score("maybe Oslo, probably", "Oslo"))


class TestStatistics(unittest.TestCase):
    def test_bootstrap_ci_contains_mean(self):
        ci = bootstrap_ci([1.0] * 50 + [0.0] * 50)
        self.assertLessEqual(ci["ci_low"], ci["mean"])
        self.assertLessEqual(ci["mean"], ci["ci_high"])
        self.assertAlmostEqual(ci["mean"], 0.5)

    def test_paired_difference(self):
        diff = paired_difference_ci([1.0] * 40, [0.0] * 40)
        self.assertEqual(diff["mean"], 1.0)
        self.assertTrue(diff["significant"])


class TestMockModel(unittest.TestCase):
    def test_deterministic_and_labelled(self):
        tasks = generate_tasks(n_per_family=5)
        model = MockModel()
        self.assertIn("MOCK", model.label)
        variant = default_registry().get("zero_shot")
        first = evaluate_variant(variant, model, tasks)
        second = evaluate_variant(variant, model, tasks)
        self.assertEqual(first.scores, second.scores)

    def test_tasks_have_answers(self):
        for task in generate_tasks(n_per_family=3):
            self.assertTrue(task.expected)


if __name__ == "__main__":
    unittest.main()
