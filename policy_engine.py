"""Streaming warning policy that wraps a frozen cloned-voice detector.

The detector itself is out of scope here. It is assumed to emit one raw score
per audio frame, in [0, 1], where higher means "more likely cloned". This
module turns that score stream into a warn / no-warn decision per frame:

1. Platt calibration:      p = sigmoid(a * score + b)
2. Exponential smoothing:  m_t = alpha * p_t + (1 - alpha) * m_(t-1), m_0 = p_0
3. Threshold test:         hit_t = (m_t >= threshold)
4. Consecutive-hits rule:  warn_t = the last N frames (including t) were hits

The warning is an additional signal for a human agent. It is not proof of
identity and it does not block anything.

Usage as a library::

    from policy_engine import Policy, PolicyState

    state = PolicyState(Policy())
    for score in (0.2, 0.9, 0.95, 0.97):
        calibrated_p, smoothed_p, warn = state.update(score)

Usage from the command line::

    python policy_engine.py init --out policy.json
    python policy_engine.py run --scores scores.csv --policy policy.json --out decisions.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "SCORES_HEADER",
    "DECISIONS_HEADER",
    "VALID_LABELS",
    "sigmoid",
    "Policy",
    "PolicyState",
    "ScoreRow",
    "Decision",
    "CallSummary",
    "read_scores",
    "group_calls",
    "call_label",
    "run_policy",
    "write_decisions",
    "format_summary",
    "main",
]

SCORES_HEADER: List[str] = ["call_id", "frame", "score", "label"]
DECISIONS_HEADER: List[str] = [
    "call_id",
    "frame",
    "score",
    "label",
    "calibrated_p",
    "smoothed_p",
    "consecutive",
    "warn",
]
VALID_LABELS: Tuple[str, ...] = ("genuine", "cloned")
POLICY_KEYS: Tuple[str, ...] = ("a", "b", "threshold", "ema_alpha", "consecutive_hits")


def sigmoid(z: float) -> float:
    """Return the logistic function 1 / (1 + exp(-z)) without overflow."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _is_real_number(value: object) -> bool:
    """True for int/float values that are finite; booleans are rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


@dataclass(frozen=True)
class Policy:
    """Parameters of the warning policy.

    Attributes:
        a: Platt slope applied to the raw detector score.
        b: Platt intercept.
        threshold: Warning threshold on the smoothed probability, in [0, 1].
        ema_alpha: Exponential smoothing weight of the newest frame, in (0, 1].
            A value of 1 disables smoothing.
        consecutive_hits: Number of consecutive frames at or above the
            threshold required before a warning is raised (>= 1).
    """

    a: float = 1.0
    b: float = 0.0
    threshold: float = 0.5
    ema_alpha: float = 0.3
    consecutive_hits: int = 3

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ValueError if any parameter is outside its allowed range."""
        for name in ("a", "b", "threshold", "ema_alpha"):
            if not _is_real_number(getattr(self, name)):
                raise ValueError(
                    "policy field '%s' must be a finite number, got %r" % (name, getattr(self, name))
                )
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("policy field 'threshold' must be in [0, 1], got %r" % (self.threshold,))
        if not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError("policy field 'ema_alpha' must be in (0, 1], got %r" % (self.ema_alpha,))
        hits = self.consecutive_hits
        if isinstance(hits, bool) or not isinstance(hits, int):
            raise ValueError("policy field 'consecutive_hits' must be an integer, got %r" % (hits,))
        if hits < 1:
            raise ValueError("policy field 'consecutive_hits' must be >= 1, got %r" % (hits,))

    def calibrate(self, score: float) -> float:
        """Return the calibrated probability sigmoid(a * score + b)."""
        return sigmoid(self.a * score + self.b)

    def to_dict(self) -> Dict[str, object]:
        """Return the policy as a plain dict in the shared JSON layout."""
        return {
            "a": float(self.a),
            "b": float(self.b),
            "threshold": float(self.threshold),
            "ema_alpha": float(self.ema_alpha),
            "consecutive_hits": int(self.consecutive_hits),
        }

    @classmethod
    def from_dict(cls, data: object) -> "Policy":
        """Build a policy from a dict, requiring exactly the five known keys."""
        if not isinstance(data, dict):
            raise ValueError("policy JSON must be an object with keys %s" % ", ".join(POLICY_KEYS))
        missing = [k for k in POLICY_KEYS if k not in data]
        if missing:
            raise ValueError("policy JSON is missing key(s): %s" % ", ".join(missing))
        unknown = sorted(str(k) for k in data if k not in POLICY_KEYS)
        if unknown:
            raise ValueError("policy JSON has unknown key(s): %s" % ", ".join(unknown))
        hits = data["consecutive_hits"]
        if isinstance(hits, float) and hits.is_integer():
            hits = int(hits)
        return cls(
            a=data["a"],
            b=data["b"],
            threshold=data["threshold"],
            ema_alpha=data["ema_alpha"],
            consecutive_hits=hits,
        )

    @classmethod
    def load(cls, path: str) -> "Policy":
        """Load a policy JSON file. Raises ValueError on malformed content."""
        with open(path, "r", encoding="utf-8") as handle:
            try:
                data = json.load(handle)
            except json.JSONDecodeError as exc:
                raise ValueError("%s: not valid JSON (%s)" % (path, exc)) from exc
        try:
            return cls.from_dict(data)
        except ValueError as exc:
            raise ValueError("%s: %s" % (path, exc)) from exc

    def save(self, path: str) -> None:
        """Write the policy as JSON."""
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(self.to_dict(), handle, indent=2)
            handle.write("\n")


class PolicyState:
    """Per-call streaming state. Feed it one raw score at a time.

    Create one instance per call (or call :meth:`reset` between calls).
    """

    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self._smoothed: Optional[float] = None
        self._consecutive: int = 0
        self._frames: int = 0

    @property
    def consecutive(self) -> int:
        """Current run length of frames at or above the threshold."""
        return self._consecutive

    @property
    def frames_seen(self) -> int:
        """Number of scores consumed since the last reset."""
        return self._frames

    @property
    def smoothed(self) -> Optional[float]:
        """Latest smoothed probability, or None before the first frame."""
        return self._smoothed

    def reset(self) -> None:
        """Forget all history, as at the start of a new call."""
        self._smoothed = None
        self._consecutive = 0
        self._frames = 0

    def update(self, score: float) -> Tuple[float, float, bool]:
        """Consume one raw score and return (calibrated_p, smoothed_p, warn).

        Raises ValueError if the score is not a finite number in [0, 1].
        """
        if not _is_real_number(score) or not 0.0 <= float(score) <= 1.0:
            raise ValueError("score must be a finite number in [0, 1], got %r" % (score,))
        policy = self.policy
        p = policy.calibrate(float(score))
        if self._smoothed is None:
            smoothed = p
        else:
            smoothed = policy.ema_alpha * p + (1.0 - policy.ema_alpha) * self._smoothed
        self._smoothed = smoothed
        self._frames += 1
        if smoothed >= policy.threshold:
            self._consecutive += 1
        else:
            self._consecutive = 0
        return p, smoothed, self._consecutive >= policy.consecutive_hits


@dataclass(frozen=True)
class ScoreRow:
    """One row of a scores CSV. ``label`` is '' when the row is unlabelled."""

    call_id: str
    frame: int
    score: float
    label: str


@dataclass(frozen=True)
class Decision:
    """Policy output for one frame."""

    call_id: str
    frame: int
    score: float
    label: str
    calibrated_p: float
    smoothed_p: float
    consecutive: int
    warn: bool


@dataclass(frozen=True)
class CallSummary:
    """Call-level outcome of running the policy."""

    call_id: str
    label: str
    frames: int
    warned: bool
    first_warning_frame: Optional[int]


def read_scores(path: str) -> List[ScoreRow]:
    """Read and validate a scores CSV (header ``call_id,frame,score,label``).

    Raises ValueError, naming the file and line, on any malformed content.
    """
    rows: List[ScoreRow] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("%s: file is empty, expected header %s" % (path, ",".join(SCORES_HEADER)))
        if [h.strip() for h in header] != SCORES_HEADER:
            raise ValueError(
                "%s: bad header %r, expected %s" % (path, ",".join(header), ",".join(SCORES_HEADER))
            )
        for record in reader:
            line = reader.line_num
            if not record or all(not cell.strip() for cell in record):
                continue
            if len(record) != len(SCORES_HEADER):
                raise ValueError(
                    "%s line %d: expected %d columns, found %d"
                    % (path, line, len(SCORES_HEADER), len(record))
                )
            call_id, frame_text, score_text, label = (cell.strip() for cell in record)
            if not call_id:
                raise ValueError("%s line %d: empty call_id" % (path, line))
            try:
                frame = int(frame_text)
            except ValueError:
                raise ValueError("%s line %d: frame %r is not an integer" % (path, line, frame_text))
            try:
                score = float(score_text)
            except ValueError:
                raise ValueError("%s line %d: score %r is not a number" % (path, line, score_text))
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError("%s line %d: score %r is outside [0, 1]" % (path, line, score_text))
            if label and label not in VALID_LABELS:
                raise ValueError(
                    "%s line %d: label %r must be 'genuine', 'cloned' or empty" % (path, line, label)
                )
            rows.append(ScoreRow(call_id, frame, score, label))
    if not rows:
        raise ValueError("%s: no data rows" % path)
    return rows


def group_calls(rows: Iterable[ScoreRow]) -> Dict[str, List[ScoreRow]]:
    """Group rows by call_id (first-seen order), sorted by frame within a call.

    Raises ValueError if a call contains the same frame number twice.
    """
    calls: Dict[str, List[ScoreRow]] = {}
    for row in rows:
        calls.setdefault(row.call_id, []).append(row)
    for call_id, call_rows in calls.items():
        call_rows.sort(key=lambda r: r.frame)
        for previous, current in zip(call_rows, call_rows[1:]):
            if previous.frame == current.frame:
                raise ValueError("call %r has duplicate frame %d" % (call_id, current.frame))
    return calls


def call_label(call_rows: Sequence[ScoreRow]) -> str:
    """Return the single label of a call, '' if unlabelled, 'mixed' if inconsistent."""
    labels = {row.label for row in call_rows}
    if len(labels) == 1:
        return next(iter(labels))
    return "mixed"


def run_policy(
    policy: Policy, calls: Dict[str, List[ScoreRow]]
) -> Tuple[List[Decision], List[CallSummary]]:
    """Run the policy over every call and return per-frame and per-call results."""
    decisions: List[Decision] = []
    summaries: List[CallSummary] = []
    for call_id, call_rows in calls.items():
        state = PolicyState(policy)
        first_warning: Optional[int] = None
        for row in call_rows:
            p, smoothed, warn = state.update(row.score)
            if warn and first_warning is None:
                first_warning = row.frame
            decisions.append(
                Decision(call_id, row.frame, row.score, row.label, p, smoothed, state.consecutive, warn)
            )
        summaries.append(
            CallSummary(
                call_id=call_id,
                label=call_label(call_rows),
                frames=len(call_rows),
                warned=first_warning is not None,
                first_warning_frame=first_warning,
            )
        )
    return decisions, summaries


def write_decisions(path: str, decisions: Iterable[Decision]) -> None:
    """Write per-frame decisions as CSV (see DECISIONS_HEADER)."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(DECISIONS_HEADER)
        for d in decisions:
            writer.writerow(
                [
                    d.call_id,
                    d.frame,
                    "%.6f" % d.score,
                    d.label,
                    "%.6f" % d.calibrated_p,
                    "%.6f" % d.smoothed_p,
                    d.consecutive,
                    1 if d.warn else 0,
                ]
            )


def format_summary(summaries: Sequence[CallSummary]) -> str:
    """Return a plain-text per-call summary table."""
    width = max([len("call_id")] + [len(s.call_id) for s in summaries])
    lines = ["%-*s  %-8s  %6s  %-6s  %s" % (width, "call_id", "label", "frames", "warned", "first_warning_frame")]
    for s in summaries:
        lines.append(
            "%-*s  %-8s  %6d  %-6s  %s"
            % (
                width,
                s.call_id,
                s.label or "-",
                s.frames,
                "yes" if s.warned else "no",
                "-" if s.first_warning_frame is None else str(s.first_warning_frame),
            )
        )
    warned = sum(1 for s in summaries if s.warned)
    lines.append("")
    lines.append("calls: %d, warned: %d, not warned: %d" % (len(summaries), warned, len(summaries) - warned))
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="policy_engine.py",
        description=(
            "Apply a calibration + smoothing + consecutive-hits warning policy "
            "to per-frame scores from a frozen cloned-voice detector."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="write a default policy JSON file")
    p_init.add_argument("--out", required=True, help="path of the policy JSON to create")
    p_init.add_argument("--force", action="store_true", help="overwrite the file if it exists")

    p_run = sub.add_parser("run", help="run a policy over a scores CSV")
    p_run.add_argument("--scores", required=True, help="scores CSV (call_id,frame,score,label)")
    p_run.add_argument("--policy", required=True, help="policy JSON file")
    p_run.add_argument("--out", required=True, help="path of the per-frame decisions CSV to write")
    p_run.add_argument("--quiet", action="store_true", help="do not print the per-call summary")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point. Returns a process exit code."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "init":
            if os.path.exists(args.out) and not args.force:
                raise ValueError("%s already exists (use --force to overwrite)" % args.out)
            Policy().save(args.out)
            print("wrote default policy to %s" % args.out)
            return 0
        policy = Policy.load(args.policy)
        calls = group_calls(read_scores(args.scores))
        decisions, summaries = run_policy(policy, calls)
        write_decisions(args.out, decisions)
        if not args.quiet:
            print(format_summary(summaries))
        print("wrote %d frame decisions to %s" % (len(decisions), args.out))
        return 0
    except (OSError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
