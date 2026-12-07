"""Adapt a warning policy from labelled agent feedback.

Only three numbers are ever changed: the Platt coefficients ``a`` and ``b``
and the warning ``threshold``. The neural detector that produced the scores is
treated as frozen and is never retrained. ``ema_alpha`` and
``consecutive_hits`` are copied from the current policy unchanged.

Steps:

1. Refit ``a`` and ``b`` by L2-regularised logistic regression of the
   frame labels on the raw frame scores (Newton's method with backtracking
   and a convergence check, pure Python).
2. Choose the threshold at call level. A call counts as "warned" if the
   policy engine raises a warning on at least one of its frames. Among the
   candidate thresholds, the one with the highest F-beta is chosen; with
   ``--max-fpr`` only candidates whose call-level false-positive rate is at
   or below the limit are considered.
3. If the adapted policy scores a lower in-sample F-beta than the current
   policy (and the current policy satisfies the ``--max-fpr`` limit, if any),
   the current policy is kept.

All printed metrics are computed on the same data used for fitting. They are
in-sample numbers and say nothing reliable about performance on new calls.

Example::

    python feedback_adapter.py --feedback sample_scores.csv --policy policy.json --out policy_adapted.json
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

from policy_engine import (
    Policy,
    PolicyState,
    ScoreRow,
    group_calls,
    read_scores,
    run_policy,
)

__all__ = [
    "FitResult",
    "Metrics",
    "AdaptResult",
    "fit_platt",
    "labelled_calls",
    "call_warning_scores",
    "candidate_thresholds",
    "evaluate_policy",
    "choose_threshold",
    "adapt_policy",
    "format_report",
    "main",
]


@dataclass(frozen=True)
class FitResult:
    """Outcome of the Platt refit."""

    a: float
    b: float
    iterations: int
    converged: bool
    loss: float


@dataclass(frozen=True)
class Metrics:
    """Call-level confusion counts. 'Positive' means a cloned call / a warned call."""

    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def precision(self) -> float:
        """TP / (TP + FP); 0.0 when no call was warned."""
        warned = self.tp + self.fp
        return self.tp / warned if warned else 0.0

    @property
    def recall(self) -> float:
        """TP / (TP + FN); 0.0 when there are no cloned calls."""
        positives = self.tp + self.fn
        return self.tp / positives if positives else 0.0

    @property
    def fpr(self) -> float:
        """FP / (FP + TN); 0.0 when there are no genuine calls."""
        negatives = self.fp + self.tn
        return self.fp / negatives if negatives else 0.0

    def fbeta(self, beta: float) -> float:
        """F-beta score; beta < 1 weights precision more than recall."""
        b2 = beta * beta
        denominator = (1.0 + b2) * self.tp + b2 * self.fn + self.fp
        return (1.0 + b2) * self.tp / denominator if denominator else 0.0


@dataclass(frozen=True)
class AdaptResult:
    """Everything produced by :func:`adapt_policy`."""

    old_policy: Policy
    new_policy: Policy
    fit: FitResult
    before: Metrics
    after: Metrics
    kept_current: bool
    n_calls: int
    n_genuine_calls: int
    n_cloned_calls: int
    n_frames: int
    n_unlabelled_calls: int


def _softplus(z: float) -> float:
    """Return log(1 + exp(z)) without overflow."""
    if z > 0.0:
        return z + math.log1p(math.exp(-z))
    return math.log1p(math.exp(z))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _objective(scores: Sequence[float], targets: Sequence[int], a: float, b: float, l2: float) -> float:
    """Mean logistic loss plus (l2 / 2) * (a^2 + b^2)."""
    total = 0.0
    for s, y in zip(scores, targets):
        z = a * s + b
        total += _softplus(z) - y * z
    return total / len(scores) + 0.5 * l2 * (a * a + b * b)


def fit_platt(
    scores: Sequence[float],
    targets: Sequence[int],
    a0: float = 1.0,
    b0: float = 0.0,
    l2: float = 1e-3,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> FitResult:
    """Fit p = sigmoid(a * score + b) by regularised logistic regression.

    Minimises ``mean(log-loss) + (l2 / 2) * (a^2 + b^2)`` with Newton's method
    and step halving. Iteration stops when the largest absolute parameter
    change is below ``tol`` (converged) or after ``max_iter`` iterations.

    Args:
        scores: Raw detector scores.
        targets: 1 for cloned, 0 for genuine; same length as ``scores``.
        a0, b0: Starting point (normally the current policy's coefficients).
        l2: L2 penalty strength, >= 0. With 0 and perfectly separable data
            the optimum is at infinity and the fit will not converge.
        max_iter: Maximum number of Newton iterations, >= 1.
        tol: Convergence tolerance on the parameter step, > 0.

    Raises:
        ValueError: on empty or mismatched input, a single class, or bad options.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("cannot fit calibration: no labelled frames")
    if len(targets) != n:
        raise ValueError("scores and targets must have the same length")
    if any(y not in (0, 1) for y in targets):
        raise ValueError("targets must be 0 (genuine) or 1 (cloned)")
    positives = sum(targets)
    if positives == 0 or positives == n:
        raise ValueError("cannot fit calibration: feedback must contain both genuine and cloned frames")
    if l2 < 0.0 or not math.isfinite(l2):
        raise ValueError("l2 must be a finite number >= 0")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if tol <= 0.0:
        raise ValueError("tol must be > 0")

    a, b = float(a0), float(b0)
    loss = _objective(scores, targets, a, b, l2)
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        g_a = g_b = h_aa = h_ab = h_bb = 0.0
        for s, y in zip(scores, targets):
            p = _sigmoid(a * s + b)
            err = p - y
            w = p * (1.0 - p)
            g_a += err * s
            g_b += err
            h_aa += w * s * s
            h_ab += w * s
            h_bb += w
        g_a = g_a / n + l2 * a
        g_b = g_b / n + l2 * b
        h_aa = h_aa / n + l2
        h_ab = h_ab / n
        h_bb = h_bb / n + l2

        det = h_aa * h_bb - h_ab * h_ab
        if det > 1e-18:
            step_a = (h_bb * g_a - h_ab * g_b) / det
            step_b = (h_aa * g_b - h_ab * g_a) / det
        else:
            # Hessian is numerically singular; fall back to a gradient step.
            step_a, step_b = g_a, g_b

        scale = 1.0
        new_a, new_b, new_loss = a, b, loss
        for _ in range(40):
            cand_a = a - scale * step_a
            cand_b = b - scale * step_b
            cand_loss = _objective(scores, targets, cand_a, cand_b, l2)
            if cand_loss <= loss:
                new_a, new_b, new_loss = cand_a, cand_b, cand_loss
                break
            scale *= 0.5
        change = max(abs(new_a - a), abs(new_b - b))
        a, b, loss = new_a, new_b, new_loss
        if change < tol:
            converged = True
            break
    return FitResult(a=a, b=b, iterations=iterations, converged=converged, loss=loss)


def labelled_calls(rows: Sequence[ScoreRow]) -> Tuple[Dict[str, List[ScoreRow]], Dict[str, str], int]:
    """Group rows into calls and keep only calls that carry a label.

    Returns ``(calls, labels, n_unlabelled_calls)`` where ``labels`` maps
    call_id to 'genuine' or 'cloned'.

    Raises:
        ValueError: if a call mixes labels (including labelled and unlabelled
            frames), or if the labelled calls do not include both classes.
    """
    grouped = group_calls(rows)
    calls: Dict[str, List[ScoreRow]] = {}
    labels: Dict[str, str] = {}
    unlabelled = 0
    for call_id, call_rows in grouped.items():
        found = {row.label for row in call_rows}
        if found == {""}:
            unlabelled += 1
            continue
        if len(found) != 1:
            shown = ", ".join(repr(x) if x else "(empty)" for x in sorted(found))
            raise ValueError(
                "call %r has inconsistent labels (%s); every frame of a call must carry the same label"
                % (call_id, shown)
            )
        calls[call_id] = call_rows
        labels[call_id] = next(iter(found))
    present = set(labels.values())
    if "genuine" not in present or "cloned" not in present:
        raise ValueError(
            "feedback must contain at least one labelled genuine call and one labelled cloned call "
            "(found %d labelled call(s), %d unlabelled)" % (len(labels), unlabelled)
        )
    return calls, labels, unlabelled


def call_warning_scores(policy: Policy, calls: Dict[str, List[ScoreRow]]) -> Dict[str, Optional[float]]:
    """For each call, return the largest threshold at which it would be warned.

    The value is the maximum, over all windows of ``consecutive_hits``
    consecutive frames, of the minimum smoothed probability in the window.
    The call is warned exactly when ``threshold <= value``. Calls shorter
    than ``consecutive_hits`` frames can never be warned and map to None.
    The policy's own threshold does not influence the result.
    """
    n = policy.consecutive_hits
    result: Dict[str, Optional[float]] = {}
    for call_id, call_rows in calls.items():
        state = PolicyState(policy)
        smoothed = [state.update(row.score)[1] for row in call_rows]
        best: Optional[float] = None
        for end in range(n, len(smoothed) + 1):
            window_min = min(smoothed[end - n : end])
            if best is None or window_min > best:
                best = window_min
        result[call_id] = best
    return result


def candidate_thresholds(warning_scores: Dict[str, Optional[float]]) -> List[float]:
    """Return candidate thresholds: midpoints between adjacent distinct call scores.

    0 and 1 are used as outer boundaries, so the lowest candidate warns every
    call that can be warned and the highest candidate warns none.
    """
    distinct = sorted({v for v in warning_scores.values() if v is not None and 0.0 < v < 1.0})
    bounds = [0.0] + distinct + [1.0]
    return [0.5 * (low + high) for low, high in zip(bounds, bounds[1:])]


def _metrics_from_flags(warned: Dict[str, bool], labels: Dict[str, str]) -> Metrics:
    tp = fp = tn = fn = 0
    for call_id, label in labels.items():
        if label == "cloned":
            if warned[call_id]:
                tp += 1
            else:
                fn += 1
        else:
            if warned[call_id]:
                fp += 1
            else:
                tn += 1
    return Metrics(tp=tp, fp=fp, tn=tn, fn=fn)


def evaluate_policy(policy: Policy, calls: Dict[str, List[ScoreRow]], labels: Dict[str, str]) -> Metrics:
    """Run the policy engine over the calls and return call-level counts."""
    _, summaries = run_policy(policy, calls)
    return _metrics_from_flags({s.call_id: s.warned for s in summaries}, labels)


def choose_threshold(
    policy: Policy,
    calls: Dict[str, List[ScoreRow]],
    labels: Dict[str, str],
    beta: float = 0.5,
    max_fpr: Optional[float] = None,
) -> Tuple[float, Metrics]:
    """Pick the call-level threshold for the given a, b, ema_alpha and consecutive_hits.

    Candidates with FPR above ``max_fpr`` (if given) are discarded; the
    "warn nothing" candidate has FPR 0, so at least one always remains. The
    remaining candidate with the highest F-beta wins; ties go to the lower
    FPR and then to the higher threshold.
    """
    if beta <= 0.0 or not math.isfinite(beta):
        raise ValueError("beta must be a finite number > 0")
    if max_fpr is not None and not 0.0 <= max_fpr <= 1.0:
        raise ValueError("max_fpr must be in [0, 1]")
    scores = call_warning_scores(policy, calls)
    best: Optional[Tuple[Tuple[float, float, float], float, Metrics]] = None
    for threshold in candidate_thresholds(scores):
        warned = {cid: (v is not None and v >= threshold) for cid, v in scores.items()}
        metrics = _metrics_from_flags(warned, labels)
        if max_fpr is not None and metrics.fpr > max_fpr + 1e-12:
            continue
        key = (metrics.fbeta(beta), -metrics.fpr, threshold)
        if best is None or key > best[0]:
            best = (key, threshold, metrics)
    assert best is not None  # the highest candidate always satisfies any FPR limit
    return best[1], best[2]


def adapt_policy(
    rows: Sequence[ScoreRow],
    policy: Policy,
    beta: float = 0.5,
    max_fpr: Optional[float] = None,
    l2: float = 1e-3,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> AdaptResult:
    """Refit a, b and the threshold of ``policy`` from labelled feedback rows.

    See the module docstring for the procedure. Unlabelled calls are ignored.
    """
    calls, labels, unlabelled = labelled_calls(rows)
    frame_scores: List[float] = []
    frame_targets: List[int] = []
    for call_id, call_rows in calls.items():
        target = 1 if labels[call_id] == "cloned" else 0
        for row in call_rows:
            frame_scores.append(row.score)
            frame_targets.append(target)

    fit = fit_platt(frame_scores, frame_targets, a0=policy.a, b0=policy.b, l2=l2, max_iter=max_iter, tol=tol)
    refit = replace(policy, a=fit.a, b=fit.b)
    threshold, _ = choose_threshold(refit, calls, labels, beta=beta, max_fpr=max_fpr)
    candidate = replace(refit, threshold=threshold)

    before = evaluate_policy(policy, calls, labels)
    after = evaluate_policy(candidate, calls, labels)

    current_allowed = max_fpr is None or before.fpr <= max_fpr + 1e-12
    kept_current = current_allowed and before.fbeta(beta) > after.fbeta(beta)
    if kept_current:
        candidate, after = policy, before

    return AdaptResult(
        old_policy=policy,
        new_policy=candidate,
        fit=fit,
        before=before,
        after=after,
        kept_current=kept_current,
        n_calls=len(calls),
        n_genuine_calls=sum(1 for v in labels.values() if v == "genuine"),
        n_cloned_calls=sum(1 for v in labels.values() if v == "cloned"),
        n_frames=len(frame_scores),
        n_unlabelled_calls=unlabelled,
    )


def _metrics_line(name: str, m: Metrics, beta: float) -> str:
    return "%-7s %4d %4d %4d %4d  %9.3f %7.3f %7.3f %7.3f" % (
        name,
        m.tp,
        m.fp,
        m.tn,
        m.fn,
        m.precision,
        m.recall,
        m.fpr,
        m.fbeta(beta),
    )


def format_report(result: AdaptResult, beta: float, max_fpr: Optional[float]) -> str:
    """Return the plain-text report printed by the CLI."""
    old, new, fit = result.old_policy, result.new_policy, result.fit
    lines = [
        "feedback: %d labelled calls (%d genuine, %d cloned), %d frames"
        % (result.n_calls, result.n_genuine_calls, result.n_cloned_calls, result.n_frames)
    ]
    if result.n_unlabelled_calls:
        lines.append("ignored %d unlabelled call(s)" % result.n_unlabelled_calls)
    lines.append(
        "calibration refit: %d Newton iteration(s), %s, regularised loss %.6f"
        % (fit.iterations, "converged" if fit.converged else "NOT converged", fit.loss)
    )
    if not fit.converged:
        lines.append("warning: the refit did not converge; consider a larger --l2 or --max-iter")
    if fit.a <= 0.0:
        lines.append(
            "warning: fitted slope a is not positive; higher scores do not indicate cloned calls in this feedback"
        )
    objective = "maximise F%g" % beta
    if max_fpr is not None:
        objective += " subject to call-level FPR <= %g" % max_fpr
    lines.append("threshold objective: %s" % objective)
    if result.kept_current:
        lines.append(
            "the adapted candidate (a=%.6f, b=%.6f) did not beat the current policy in-sample; "
            "current policy kept unchanged" % (fit.a, fit.b)
        )
    lines.append("")
    lines.append("parameter      before       after")
    lines.append("a          %10.6f  %10.6f" % (old.a, new.a))
    lines.append("b          %10.6f  %10.6f" % (old.b, new.b))
    lines.append("threshold  %10.6f  %10.6f" % (old.threshold, new.threshold))
    lines.append("(ema_alpha=%g and consecutive_hits=%d are not changed)" % (new.ema_alpha, new.consecutive_hits))
    lines.append("")
    lines.append("call-level results on the supplied feedback (positive = cloned call, warned call)")
    lines.append("%-7s %4s %4s %4s %4s  %9s %7s %7s %7s" % ("", "TP", "FP", "TN", "FN", "precision", "recall", "FPR", "F%g" % beta))
    lines.append(_metrics_line("before", result.before, beta))
    lines.append(_metrics_line("after", result.after, beta))
    if max_fpr is not None and result.after.fpr > max_fpr + 1e-12:
        lines.append("warning: the resulting policy does not satisfy the requested FPR limit")
    lines.append("")
    lines.append(
        "NOTE: these are in-sample numbers, measured on the same calls used to fit the policy. "
        "They are optimistic and are not an estimate of performance on new calls."
    )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feedback_adapter.py",
        description=(
            "Refit the Platt coefficients (a, b) and the warning threshold of a policy "
            "from labelled feedback. The detector itself is not retrained."
        ),
    )
    parser.add_argument("--feedback", required=True, help="labelled scores CSV (call_id,frame,score,label)")
    parser.add_argument("--policy", required=True, help="current policy JSON")
    parser.add_argument("--out", required=True, help="path of the adapted policy JSON to write")
    parser.add_argument("--beta", type=float, default=0.5, help="beta of the F-beta objective; < 1 favours precision (default: 0.5)")
    parser.add_argument("--max-fpr", type=float, default=None, help="optional upper limit on the call-level false-positive rate, in [0, 1]")
    parser.add_argument("--l2", type=float, default=1e-3, help="L2 penalty on a and b in the logistic fit (default: 0.001)")
    parser.add_argument("--max-iter", type=int, default=100, help="maximum Newton iterations (default: 100)")
    parser.add_argument("--tol", type=float, default=1e-8, help="convergence tolerance on the parameter step (default: 1e-8)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point. Returns a process exit code."""
    args = _build_parser().parse_args(argv)
    try:
        if args.beta <= 0.0 or not math.isfinite(args.beta):
            raise ValueError("--beta must be a finite number > 0")
        if args.max_fpr is not None and not 0.0 <= args.max_fpr <= 1.0:
            raise ValueError("--max-fpr must be in [0, 1]")
        policy = Policy.load(args.policy)
        rows = read_scores(args.feedback)
        result = adapt_policy(
            rows,
            policy,
            beta=args.beta,
            max_fpr=args.max_fpr,
            l2=args.l2,
            max_iter=args.max_iter,
            tol=args.tol,
        )
        result.new_policy.save(args.out)
        print(format_report(result, args.beta, args.max_fpr))
        print("wrote policy to %s" % args.out)
        return 0
    except (OSError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
