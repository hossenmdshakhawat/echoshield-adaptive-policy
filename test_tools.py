"""Unit tests for the policy engine, the feedback adapter and the generator.

Run from this directory with::

    python -m unittest -v
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest

import feedback_adapter as fa
import make_synthetic_scores as gen
import policy_engine as pe

HERE = os.path.dirname(os.path.abspath(__file__))


def _rows_from_generator(**kwargs) -> list:
    return [pe.ScoreRow(c, f, s, l) for c, f, s, l in gen.generate_rows(**kwargs)]


def _run_cli(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, os.path.join(HERE, script), *args],
        capture_output=True,
        text=True,
        cwd=HERE,
    )


class CalibrationMathTests(unittest.TestCase):
    def test_sigmoid_known_values(self) -> None:
        self.assertAlmostEqual(pe.sigmoid(0.0), 0.5)
        self.assertAlmostEqual(pe.sigmoid(math.log(3.0)), 0.75)
        self.assertAlmostEqual(pe.sigmoid(2.0) + pe.sigmoid(-2.0), 1.0)

    def test_sigmoid_extremes_do_not_overflow(self) -> None:
        self.assertEqual(pe.sigmoid(-1e6), 0.0)
        self.assertEqual(pe.sigmoid(1e6), 1.0)

    def test_platt_calibration(self) -> None:
        policy = pe.Policy(a=4.0, b=-2.0)
        self.assertAlmostEqual(policy.calibrate(0.5), 0.5)
        self.assertAlmostEqual(policy.calibrate(0.8), 1.0 / (1.0 + math.exp(-1.2)))
        self.assertLess(policy.calibrate(0.2), policy.calibrate(0.3))

    def test_default_policy_values(self) -> None:
        self.assertEqual(
            pe.Policy().to_dict(),
            {"a": 1.0, "b": 0.0, "threshold": 0.5, "ema_alpha": 0.3, "consecutive_hits": 3},
        )


class PolicyStateTests(unittest.TestCase):
    def test_smoothing_matches_hand_computation(self) -> None:
        policy = pe.Policy(a=4.0, b=-2.0, threshold=0.99, ema_alpha=0.25, consecutive_hits=1)
        state = pe.PolicyState(policy)
        scores = [0.1, 0.9, 0.5, 0.7]
        expected = None
        for score in scores:
            p = 1.0 / (1.0 + math.exp(-(4.0 * score - 2.0)))
            expected = p if expected is None else 0.25 * p + 0.75 * expected
            got_p, got_smoothed, _ = state.update(score)
            self.assertAlmostEqual(got_p, p)
            self.assertAlmostEqual(got_smoothed, expected)

    def test_first_frame_is_not_smoothed(self) -> None:
        state = pe.PolicyState(pe.Policy(a=4.0, b=-2.0, ema_alpha=0.1))
        p, smoothed, _ = state.update(0.9)
        self.assertEqual(p, smoothed)

    def test_alpha_one_disables_smoothing(self) -> None:
        state = pe.PolicyState(pe.Policy(a=4.0, b=-2.0, ema_alpha=1.0))
        for score in (0.2, 0.9, 0.4):
            p, smoothed, _ = state.update(score)
            self.assertEqual(p, smoothed)

    def test_consecutive_hits_rule(self) -> None:
        # Steep calibration and no smoothing: score 1 is a hit, score 0 is a miss.
        policy = pe.Policy(a=20.0, b=-10.0, threshold=0.5, ema_alpha=1.0, consecutive_hits=3)
        state = pe.PolicyState(policy)
        warns = [state.update(s)[2] for s in (1, 1, 0, 1, 1, 1, 1, 0, 1)]
        self.assertEqual(warns, [False, False, False, False, False, True, True, False, False])

    def test_single_hit_rule_warns_immediately(self) -> None:
        policy = pe.Policy(a=20.0, b=-10.0, ema_alpha=1.0, consecutive_hits=1)
        state = pe.PolicyState(policy)
        self.assertEqual([state.update(s)[2] for s in (0, 1, 0)], [False, True, False])

    def test_threshold_is_inclusive(self) -> None:
        policy = pe.Policy(a=1.0, b=0.0, threshold=0.5, ema_alpha=1.0, consecutive_hits=1)
        self.assertTrue(pe.PolicyState(policy).update(0.0)[2])  # sigmoid(0) == 0.5

    def test_reset_clears_history(self) -> None:
        policy = pe.Policy(a=20.0, b=-10.0, ema_alpha=1.0, consecutive_hits=2)
        state = pe.PolicyState(policy)
        state.update(1)
        state.reset()
        self.assertEqual(state.frames_seen, 0)
        self.assertIsNone(state.smoothed)
        self.assertFalse(state.update(1)[2])
        self.assertTrue(state.update(1)[2])

    def test_bad_scores_are_rejected(self) -> None:
        state = pe.PolicyState(pe.Policy())
        for bad in (-0.01, 1.01, float("nan"), "0.5", None, True):
            with self.assertRaises(ValueError):
                state.update(bad)  # type: ignore[arg-type]


class PolicyFileTests(unittest.TestCase):
    def test_save_and_load_round_trip(self) -> None:
        policy = pe.Policy(a=3.5, b=-1.25, threshold=0.6, ema_alpha=0.4, consecutive_hits=5)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "policy.json")
            policy.save(path)
            self.assertEqual(pe.Policy.load(path), policy)
            with open(path, "r", encoding="utf-8") as handle:
                self.assertEqual(
                    sorted(json.load(handle)), ["a", "b", "consecutive_hits", "ema_alpha", "threshold"]
                )

    def test_invalid_policies_are_rejected(self) -> None:
        good = pe.Policy().to_dict()
        bad_values = [
            ("threshold", 1.5),
            ("threshold", -0.1),
            ("ema_alpha", 0.0),
            ("ema_alpha", 1.2),
            ("consecutive_hits", 0),
            ("consecutive_hits", 2.5),
            ("a", "one"),
            ("b", float("inf")),
        ]
        for key, value in bad_values:
            data = dict(good)
            data[key] = value
            with self.assertRaises(ValueError, msg="%s=%r" % (key, value)):
                pe.Policy.from_dict(data)

    def test_missing_and_unknown_keys_are_rejected(self) -> None:
        data = pe.Policy().to_dict()
        del data["b"]
        with self.assertRaises(ValueError):
            pe.Policy.from_dict(data)
        data = pe.Policy().to_dict()
        data["extra"] = 1
        with self.assertRaises(ValueError):
            pe.Policy.from_dict(data)

    def test_malformed_json_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "policy.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("{not json")
            with self.assertRaises(ValueError):
                pe.Policy.load(path)


class ScoresFileTests(unittest.TestCase):
    def _write(self, tmp: str, text: str) -> str:
        path = os.path.join(tmp, "scores.csv")
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        return path

    def test_reads_labelled_and_unlabelled_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "call_id,frame,score,label\nc1,0,0.25,genuine\nc2,0,1,\n")
            rows = pe.read_scores(path)
        self.assertEqual(rows, [pe.ScoreRow("c1", 0, 0.25, "genuine"), pe.ScoreRow("c2", 0, 1.0, "")])

    def test_bad_files_are_rejected(self) -> None:
        cases = {
            "wrong header": "call,frame,score,label\nc1,0,0.5,genuine\n",
            "score out of range": "call_id,frame,score,label\nc1,0,1.5,genuine\n",
            "score not numeric": "call_id,frame,score,label\nc1,0,high,genuine\n",
            "frame not integer": "call_id,frame,score,label\nc1,x,0.5,genuine\n",
            "unknown label": "call_id,frame,score,label\nc1,0,0.5,fake\n",
            "missing column": "call_id,frame,score,label\nc1,0,0.5\n",
            "no rows": "call_id,frame,score,label\n",
            "empty file": "",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in cases.items():
                with self.assertRaises(ValueError, msg=name):
                    pe.read_scores(self._write(tmp, text))

    def test_group_calls_sorts_frames_and_rejects_duplicates(self) -> None:
        rows = [pe.ScoreRow("c1", 2, 0.3, ""), pe.ScoreRow("c2", 0, 0.1, ""), pe.ScoreRow("c1", 1, 0.2, "")]
        calls = pe.group_calls(rows)
        self.assertEqual(list(calls), ["c1", "c2"])
        self.assertEqual([r.frame for r in calls["c1"]], [1, 2])
        with self.assertRaises(ValueError):
            pe.group_calls(rows + [pe.ScoreRow("c1", 2, 0.9, "")])

    def test_run_policy_reports_first_warning_frame(self) -> None:
        policy = pe.Policy(a=20.0, b=-10.0, ema_alpha=1.0, consecutive_hits=2)
        rows = [pe.ScoreRow("c1", 10 + i, s, "cloned") for i, s in enumerate((0.0, 1.0, 1.0, 1.0))]
        rows += [pe.ScoreRow("c2", i, 0.0, "genuine") for i in range(4)]
        decisions, summaries = pe.run_policy(policy, pe.group_calls(rows))
        self.assertEqual(len(decisions), 8)
        self.assertEqual(summaries[0], pe.CallSummary("c1", "cloned", 4, True, 12))
        self.assertEqual(summaries[1], pe.CallSummary("c2", "genuine", 4, False, None))


class PlattFitTests(unittest.TestCase):
    def test_recovers_generating_coefficients(self) -> None:
        rng = random.Random(123)
        true_a, true_b = 6.0, -3.0
        scores = [rng.random() for _ in range(6000)]
        targets = [1 if rng.random() < pe.sigmoid(true_a * s + true_b) else 0 for s in scores]
        fit = fa.fit_platt(scores, targets, l2=0.0)
        self.assertTrue(fit.converged)
        self.assertAlmostEqual(fit.a, true_a, delta=0.6)
        self.assertAlmostEqual(fit.b, true_b, delta=0.3)

    def test_gradient_is_zero_at_solution(self) -> None:
        rng = random.Random(5)
        scores = [rng.random() for _ in range(400)]
        targets = [1 if rng.random() < s else 0 for s in scores]
        l2 = 0.01
        fit = fa.fit_platt(scores, targets, l2=l2)
        n = len(scores)
        g_a = sum((pe.sigmoid(fit.a * s + fit.b) - y) * s for s, y in zip(scores, targets)) / n + l2 * fit.a
        g_b = sum((pe.sigmoid(fit.a * s + fit.b) - y) for s, y in zip(scores, targets)) / n + l2 * fit.b
        self.assertTrue(fit.converged)
        self.assertAlmostEqual(g_a, 0.0, places=6)
        self.assertAlmostEqual(g_b, 0.0, places=6)

    def test_fit_does_not_increase_loss_and_is_start_independent(self) -> None:
        rng = random.Random(9)
        scores = [rng.random() for _ in range(300)]
        targets = [1 if rng.random() < s else 0 for s in scores]
        one = fa.fit_platt(scores, targets, a0=1.0, b0=0.0)
        two = fa.fit_platt(scores, targets, a0=-5.0, b0=4.0)
        self.assertAlmostEqual(one.a, two.a, places=5)
        self.assertAlmostEqual(one.b, two.b, places=5)

    def test_regularisation_keeps_separable_data_finite(self) -> None:
        scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        targets = [0, 0, 0, 1, 1, 1]
        fit = fa.fit_platt(scores, targets, l2=0.01)
        self.assertTrue(fit.converged)
        self.assertGreater(fit.a, 0.0)
        self.assertLess(abs(fit.a), 100.0)

    def test_stronger_regularisation_shrinks_slope(self) -> None:
        scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        targets = [0, 0, 0, 1, 1, 1]
        weak = fa.fit_platt(scores, targets, l2=0.001)
        strong = fa.fit_platt(scores, targets, l2=0.1)
        self.assertLess(strong.a, weak.a)

    def test_bad_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            fa.fit_platt([], [])
        with self.assertRaises(ValueError):
            fa.fit_platt([0.1, 0.2], [1, 1])
        with self.assertRaises(ValueError):
            fa.fit_platt([0.1, 0.2], [0])
        with self.assertRaises(ValueError):
            fa.fit_platt([0.1, 0.2], [0, 1], l2=-1.0)


class MetricsTests(unittest.TestCase):
    def test_counts_to_rates(self) -> None:
        m = fa.Metrics(tp=6, fp=2, tn=8, fn=4)
        self.assertAlmostEqual(m.precision, 0.75)
        self.assertAlmostEqual(m.recall, 0.6)
        self.assertAlmostEqual(m.fpr, 0.2)
        self.assertAlmostEqual(m.fbeta(1.0), 2 * 0.75 * 0.6 / (0.75 + 0.6))
        self.assertAlmostEqual(m.fbeta(0.5), 1.25 * 0.75 * 0.6 / (0.25 * 0.75 + 0.6))

    def test_empty_denominators_give_zero(self) -> None:
        m = fa.Metrics(tp=0, fp=0, tn=0, fn=0)
        self.assertEqual((m.precision, m.recall, m.fpr, m.fbeta(0.5)), (0.0, 0.0, 0.0, 0.0))


class AdapterTests(unittest.TestCase):
    def test_does_not_worsen_in_sample_fbeta(self) -> None:
        for seed in range(8):
            rows = _rows_from_generator(seed=seed, genuine_calls=12, cloned_calls=8)
            for beta in (0.5, 1.0, 2.0):
                result = fa.adapt_policy(rows, pe.Policy(), beta=beta)
                self.assertGreaterEqual(
                    result.after.fbeta(beta), result.before.fbeta(beta), msg="seed %d beta %g" % (seed, beta)
                )

    def test_improves_on_the_miscalibrated_default(self) -> None:
        rows = _rows_from_generator(seed=7)
        result = fa.adapt_policy(rows, pe.Policy())
        self.assertGreater(result.after.fbeta(0.5), result.before.fbeta(0.5))
        self.assertFalse(result.kept_current)

    def test_only_a_b_and_threshold_change(self) -> None:
        start = pe.Policy(ema_alpha=0.45, consecutive_hits=4)
        result = fa.adapt_policy(_rows_from_generator(seed=3), start)
        self.assertEqual(result.new_policy.ema_alpha, 0.45)
        self.assertEqual(result.new_policy.consecutive_hits, 4)

    def test_reported_metrics_match_the_engine(self) -> None:
        rows = _rows_from_generator(seed=11)
        result = fa.adapt_policy(rows, pe.Policy())
        calls, labels, _ = fa.labelled_calls(rows)
        self.assertEqual(fa.evaluate_policy(result.new_policy, calls, labels), result.after)
        self.assertEqual(fa.evaluate_policy(pe.Policy(), calls, labels), result.before)

    def test_threshold_search_agrees_with_engine(self) -> None:
        rows = _rows_from_generator(seed=2)
        calls, labels, _ = fa.labelled_calls(rows)
        policy = pe.Policy(a=8.0, b=-5.0)
        scores = fa.call_warning_scores(policy, calls)
        for threshold in fa.candidate_thresholds(scores):
            trial = pe.Policy(a=8.0, b=-5.0, threshold=threshold)
            _, summaries = pe.run_policy(trial, calls)
            for summary in summaries:
                value = scores[summary.call_id]
                self.assertEqual(summary.warned, value is not None and value >= threshold)

    def test_max_fpr_constraint_is_met(self) -> None:
        for seed in range(6):
            rows = _rows_from_generator(seed=seed, genuine_calls=15, cloned_calls=10)
            for limit in (0.0, 0.1, 0.3):
                result = fa.adapt_policy(rows, pe.Policy(), beta=2.0, max_fpr=limit)
                self.assertLessEqual(result.after.fpr, limit + 1e-12, msg="seed %d limit %g" % (seed, limit))

    def test_repeated_adaptation_does_not_worsen(self) -> None:
        # Adapting an already adapted policy on the same data must not lose
        # in-sample F-beta (the current policy is kept if the candidate is worse).
        rows = _rows_from_generator(seed=4)
        first = fa.adapt_policy(rows, pe.Policy())
        second = fa.adapt_policy(rows, first.new_policy)
        self.assertGreaterEqual(second.after.fbeta(0.5), first.after.fbeta(0.5))

    def test_short_calls_can_never_warn(self) -> None:
        policy = pe.Policy(consecutive_hits=3)
        calls = pe.group_calls([pe.ScoreRow("c1", 0, 1.0, "cloned"), pe.ScoreRow("c1", 1, 1.0, "cloned")])
        self.assertEqual(fa.call_warning_scores(policy, calls), {"c1": None})

    def test_feedback_needs_both_classes_and_consistent_labels(self) -> None:
        genuine = [pe.ScoreRow("c1", i, 0.2, "genuine") for i in range(5)]
        cloned = [pe.ScoreRow("c2", i, 0.8, "cloned") for i in range(5)]
        unlabelled = [pe.ScoreRow("c3", i, 0.5, "") for i in range(5)]
        with self.assertRaises(ValueError):
            fa.adapt_policy(genuine, pe.Policy())
        with self.assertRaises(ValueError):
            fa.adapt_policy(unlabelled, pe.Policy())
        with self.assertRaises(ValueError):
            fa.adapt_policy(genuine + cloned + [pe.ScoreRow("c1", 9, 0.9, "cloned")], pe.Policy())
        result = fa.adapt_policy(genuine + cloned + unlabelled, pe.Policy())
        self.assertEqual(result.n_calls, 2)
        self.assertEqual(result.n_unlabelled_calls, 1)


class GeneratorTests(unittest.TestCase):
    def test_same_seed_same_rows(self) -> None:
        self.assertEqual(gen.generate_rows(seed=42), gen.generate_rows(seed=42))
        self.assertNotEqual(gen.generate_rows(seed=42), gen.generate_rows(seed=43))

    def test_rows_are_well_formed(self) -> None:
        rows = gen.generate_rows(seed=1, genuine_calls=4, cloned_calls=3, min_frames=5, max_frames=9)
        calls = {}
        for call_id, frame, score, label in rows:
            self.assertTrue(0.0 <= score <= 1.0)
            self.assertIn(label, ("genuine", "cloned"))
            calls.setdefault(call_id, []).append(frame)
        self.assertEqual(len(calls), 7)
        for frames in calls.values():
            self.assertEqual(frames, list(range(len(frames))))
            self.assertTrue(5 <= len(frames) <= 9)

    def test_bad_options_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            gen.generate_rows(genuine_calls=0, cloned_calls=0)
        with self.assertRaises(ValueError):
            gen.generate_rows(min_frames=10, max_frames=5)

    def test_committed_sample_matches_generator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "regen.csv")
            gen.write_rows(path, gen.generate_rows(seed=7))
            with open(path, "r", encoding="utf-8", newline="") as handle:
                regenerated = list(csv.reader(handle))
        with open(os.path.join(HERE, "sample_scores.csv"), "r", encoding="utf-8", newline="") as handle:
            committed = list(csv.reader(handle))
        self.assertEqual(committed, regenerated)


class CliTests(unittest.TestCase):
    def test_help_works_for_every_tool(self) -> None:
        for script, extra in (
            ("policy_engine.py", []),
            ("policy_engine.py", ["run"]),
            ("policy_engine.py", ["init"]),
            ("feedback_adapter.py", []),
            ("make_synthetic_scores.py", []),
        ):
            done = _run_cli(script, *extra, "--help")
            self.assertEqual(done.returncode, 0, msg=done.stderr)
            self.assertIn("usage:", done.stdout)

    def test_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scores = os.path.join(tmp, "scores.csv")
            policy = os.path.join(tmp, "policy.json")
            adapted = os.path.join(tmp, "adapted.json")
            before_csv = os.path.join(tmp, "before.csv")
            after_csv = os.path.join(tmp, "after.csv")

            done = _run_cli("make_synthetic_scores.py", "--out", scores, "--seed", "21")
            self.assertEqual(done.returncode, 0, msg=done.stderr)

            done = _run_cli("policy_engine.py", "init", "--out", policy)
            self.assertEqual(done.returncode, 0, msg=done.stderr)
            self.assertEqual(pe.Policy.load(policy), pe.Policy())

            done = _run_cli("policy_engine.py", "init", "--out", policy)
            self.assertEqual(done.returncode, 2)
            self.assertIn("already exists", done.stderr)

            done = _run_cli("policy_engine.py", "run", "--scores", scores, "--policy", policy, "--out", before_csv)
            self.assertEqual(done.returncode, 0, msg=done.stderr)
            self.assertIn("first_warning_frame", done.stdout)

            done = _run_cli("feedback_adapter.py", "--feedback", scores, "--policy", policy, "--out", adapted)
            self.assertEqual(done.returncode, 0, msg=done.stderr)
            self.assertIn("in-sample", done.stdout)
            new_policy = pe.Policy.load(adapted)
            self.assertEqual(new_policy.ema_alpha, 0.3)
            self.assertEqual(new_policy.consecutive_hits, 3)

            done = _run_cli("policy_engine.py", "run", "--scores", scores, "--policy", adapted, "--out", after_csv)
            self.assertEqual(done.returncode, 0, msg=done.stderr)

            rows = pe.read_scores(scores)
            with open(after_csv, "r", encoding="utf-8", newline="") as handle:
                decisions = list(csv.DictReader(handle))
            self.assertEqual(len(decisions), len(rows))
            self.assertEqual(list(decisions[0]), pe.DECISIONS_HEADER)

            # The decisions file must agree with running the engine in-process.
            expected, _ = pe.run_policy(new_policy, pe.group_calls(rows))
            self.assertEqual([int(d["warn"]) for d in decisions], [1 if e.warn else 0 for e in expected])

    def test_cli_reports_bad_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, "bad.csv")
            policy = os.path.join(tmp, "policy.json")
            pe.Policy().save(policy)
            with open(bad, "w", encoding="utf-8") as handle:
                handle.write("call_id,frame,score,label\nc1,0,7,genuine\n")
            out = os.path.join(tmp, "out.csv")
            done = _run_cli("policy_engine.py", "run", "--scores", bad, "--policy", policy, "--out", out)
            self.assertEqual(done.returncode, 2)
            self.assertIn("error:", done.stderr)
            self.assertIn("line 2", done.stderr)
            self.assertFalse(os.path.exists(out))

            done = _run_cli("feedback_adapter.py", "--feedback", os.path.join(tmp, "missing.csv"), "--policy", policy, "--out", out)
            self.assertEqual(done.returncode, 2)
            self.assertIn("error:", done.stderr)

            done = _run_cli("feedback_adapter.py", "--feedback", bad, "--policy", policy, "--out", out, "--beta", "0")
            self.assertEqual(done.returncode, 2)


if __name__ == "__main__":
    unittest.main()
