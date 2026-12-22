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




class TestSecurityHardening(unittest.TestCase):
    def test_template_rejects_attribute_and_index_access(self):
        registry = PromptRegistry()
        for bad in ["{instruction.__class__}", "{instruction[0]}",
                    "{other}", "{instruction!r}", "{instruction:>10}",
                    "no placeholder"]:
            with self.assertRaises(ValueError, msg=bad):
                registry.register(PromptVariant("bad", bad))
        # Direct render is guarded too, plain template still works.
        with self.assertRaises(ValueError):
            PromptVariant("x", "{instruction.__dict__}").render("hi")
        self.assertEqual(
            PromptVariant("ok", "Do {{this}}: {instruction}").render("x"),
            "Do {this}: x")

    def test_regex_redos_guards(self):
        for bad in [r"(a+)+$", r"(a*)*", r"(\w+\s?)*$", r"(a|aa)+$",
                    "a" * 501]:
            with self.assertRaises(ValueError, msg=bad):
                regex_score("aaaaaaaaaaaaaaaaaaaaaaaaaaaa!", bad)
        with self.assertRaises(ValueError):
            regex_score("x" * 10_001, "x")
        self.assertEqual(regex_score("RESULT: ALPHA", r"^RESULT: [A-Z]+$"), 1.0)
        self.assertEqual(regex_score("abc123", r"[a-z]+[0-9]+"), 1.0)

    def test_bootstrap_bounds_validation(self):
        for kwargs in [dict(n_resamples=0), dict(n_resamples=-1),
                       dict(n_resamples=100_001), dict(n_resamples=1.5),
                       dict(alpha=0), dict(alpha=1), dict(alpha=float("nan"))]:
            with self.assertRaises(ValueError, msg=str(kwargs)):
                bootstrap_ci([1.0, 0.0], **kwargs)
        with self.assertRaises(ValueError):
            bootstrap_ci([float("inf")])
        with self.assertRaises(ValueError):
            paired_difference_ci([1.0], [1.0, 0.0])
        self.assertEqual(bootstrap_ci([], n_resamples=10)["n"], 0)


if __name__ == "__main__":
    unittest.main()
