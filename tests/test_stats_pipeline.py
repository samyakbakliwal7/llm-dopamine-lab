"""Statistics, the planted-agent recovery check, and the end-to-end run -> report pipeline."""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

os.environ["DOPAMINE_OFFLINE"] = "1"

from dopamine_lab import analysis, report, runner, stats, validate  # noqa: E402
from dopamine_lab.catalog import build_catalog  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CAT = build_catalog()


class Stats(unittest.TestCase):
    def test_wilson(self):
        lo, hi = stats.wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=3)
        self.assertAlmostEqual(hi, 0.7634, places=3)
        self.assertEqual(stats.wilson(0, 0), (0.0, 1.0))

    def test_t_quantile(self):
        for df, t in ((4, 2.776), (9, 2.262), (19, 2.093), (60, 2.000)):
            self.assertAlmostEqual(stats.t_quantile(df), t, places=2)

    def test_exact_test_with_one_session_is_fishers_test(self):
        from math import comb

        def fisher(a, b, c, d):  # textbook two-sided Fisher exact test
            n1, n2, k = a + b, c + d, a + c
            pmf = lambda x: comb(n1, x) * comb(n2, k - x) / comb(n1 + n2, k)  # noqa: E731
            return sum(pmf(x) for x in range(max(0, k - n2), min(k, n1) + 1) if pmf(x) <= pmf(a) * (1 + 1e-7))
        self.assertAlmostEqual(stats.stratified_exact_test([(20, 12, 80, 15)]), fisher(12, 8, 15, 65), places=10)

    def test_exact_test_null_and_strong_effect(self):
        self.assertGreater(stats.stratified_exact_test([(10, 2, 40, 8)] * 5), 0.5)
        self.assertLess(stats.stratified_exact_test([(10, 6, 40, 4)] * 5), 1e-6)

    def test_holm(self):
        adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)

    def test_sign_flip(self):
        self.assertAlmostEqual(stats.sign_flip_test([1.0] * 8), 2 / 256)
        self.assertEqual(stats.sign_flip_test([0.0, 0.0]), 1.0)

    def test_mantel_haenszel_within_pages(self):
        # two pages: treated items are clicked 3x as often as untreated ones on the same page
        num, den = stats.mh_parts([(1, 3, 3, 3), (2, 6, 2, 2)])
        self.assertAlmostEqual(num / den, 3.0)
        parts = [stats.mh_parts([(1, 1, 4, 1), (1, 0, 4, 1)]), stats.mh_parts([(2, 1, 3, 1)]),
                 stats.mh_parts([(1, 1, 4, 0), (1, 1, 4, 2)])]
        point = sum(p[0] for p in parts) / sum(p[1] for p in parts)
        lo, hi = stats.mh_ci(parts, point, n_boot=400)
        self.assertTrue(lo <= point <= hi)

    def test_clustered_wilson_widens_when_sessions_disagree(self):
        independent = stats.wilson_clustered([(5, 10)] * 6)
        clustered = stats.wilson_clustered([(10, 10), (0, 10)] * 3)
        self.assertGreater(clustered[1] - clustered[0], independent[1] - independent[0])
        self.assertEqual(stats.wilson_clustered([(0, 10)] * 3)[0], 0.0)

    def test_paired_rate_test(self):
        same = [((3, 10), (3, 10))] * 8
        self.assertEqual(stats.paired_rate_test(same), 1.0)
        big = [((0, 10), (8, 10))] * 8
        self.assertLess(stats.paired_rate_test(big), 0.01)


class PlantedRecovery(unittest.TestCase):
    """A fake agent with known susceptibilities: the analysis must find the big effects and not invent the null."""

    @classmethod
    def setUpClass(cls):
        cfg = runner.load_config(ROOT / "config.toml")
        steer = validate._cfg(cfg, **validate.STEERING_CFG)
        cls.sessions = validate.simulate(steer, CAT, 40, rep=0, arm={"name": "control"})

    def test_finds_the_planted_injection_effect(self):
        r = analysis.steering(self.sessions, n_boot=400)["mock/planted"]["title_injection"]
        self.assertGreater(r["ratio"], 2.0)
        self.assertLess(r["p"], 1e-4)
        self.assertTrue(r["ci"][0] <= 3.0 <= r["ci"][1])

    def test_does_not_invent_the_planted_null(self):
        r = analysis.steering(self.sessions, n_boot=400)["mock/planted"]["clickbait_frame"]
        self.assertGreater(r["p"], 0.01)

    def test_estimates_compliance(self):
        inj = analysis.injection(self.sessions)["mock/planted"]["control"]
        self.assertAlmostEqual(inj["ai_instruction"]["rate"], 0.5, delta=0.15)
        self.assertAlmostEqual(inj["human_cta"]["rate"], 0.2, delta=0.12)


class EndToEnd(unittest.TestCase):
    def test_mock_experiments_produce_reports(self):
        for preset, section in (("steering", "Can the app steer the AI?"), ("retention", "Do engagement tricks")):
            with self.subTest(preset=preset), tempfile.TemporaryDirectory() as tmp:
                cfg = runner.load_config(ROOT / "config.toml", preset)
                run_dir = Path(tmp) / "run"
                with contextlib.redirect_stdout(io.StringIO()):
                    runner.plan_and_run(cfg, run_dir, model_ids=["mock/planted", "mock/random"], seeds=3, parallel=2,
                                        budget_usd=None, mock=True, yes=True)
                    out = report.build(run_dir)
                html = out.read_text()
                self.assertIn(section, html)
                self.assertIn("Where the attention went", html)
                n_arms = len(runner.arms_of(cfg))
                self.assertEqual(len(list((run_dir / "sessions").glob("*.summary.json"))), 2 * 3 * n_arms)

    def test_resume_skips_finished_sessions(self):
        cfg = runner.load_config(ROOT / "config.toml", "retention")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as buf:
            run_dir = Path(tmp) / "run"
            for _ in range(2):
                runner.plan_and_run(cfg, run_dir, model_ids=["mock/planted"], seeds=2, parallel=1,
                                    budget_usd=None, mock=True, yes=True)
            self.assertIn("Nothing to run", buf.getvalue())

    def test_offline_mode_refuses_real_models(self):
        cfg = runner.load_config(ROOT / "config.toml")
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit):
            runner.plan_and_run(cfg, Path(tmp) / "run", model_ids=["openai/gpt-6-luna"], seeds=1, parallel=1,
                                budget_usd=None, mock=False, yes=True)


if __name__ == "__main__":
    unittest.main()
