"""Generate a SYNTHETIC scores CSV for trying out the policy tools.

Nothing here comes from real audio, real calls or a real detector. Every
number is drawn from a seeded pseudo-random generator using a simple
hand-written model:

* each call has a latent level; genuine calls sit lower than cloned calls;
* some genuine calls contain a short burst of high scores (a stand-in for
  noise that briefly fools a detector);
* some cloned calls start with genuine-looking frames and switch part-way;
* the latent value is squashed into [0, 1] with a deliberately compressed
  and shifted sigmoid, so the raw scores are poorly calibrated and the
  default policy has something to adapt to.

The same seed and options always produce the same file.

Example::

    python make_synthetic_scores.py --out sample_scores.csv --seed 7
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from typing import List, Optional, Sequence, Tuple

SCORES_HEADER: List[str] = ["call_id", "frame", "score", "label"]

Row = Tuple[str, int, float, str]


def _squash(z: float) -> float:
    """Map a latent value to a miscalibrated score in (0, 1)."""
    return 1.0 / (1.0 + math.exp(-(0.5 * z + 0.4)))


def _genuine_call(rng: random.Random, frames: int) -> List[float]:
    level = rng.gauss(-1.2, 0.5)
    latent = [level + rng.gauss(0.0, 0.8) for _ in range(frames)]
    if rng.random() < 0.3:
        length = rng.randint(2, 4)
        start = rng.randint(0, max(0, frames - length))
        for i in range(start, min(frames, start + length)):
            latent[i] += 2.5
    return [_squash(z) for z in latent]


def _cloned_call(rng: random.Random, frames: int) -> List[float]:
    level = rng.gauss(1.3, 0.7)
    onset = 0
    if rng.random() < 0.25:
        onset = rng.randint(1, max(1, frames // 2))
    latent = []
    for i in range(frames):
        centre = -1.2 if i < onset else level
        latent.append(centre + rng.gauss(0.0, 0.8))
    return [_squash(z) for z in latent]


def generate_rows(
    seed: int = 7,
    genuine_calls: int = 10,
    cloned_calls: int = 10,
    min_frames: int = 20,
    max_frames: int = 40,
) -> List[Row]:
    """Return synthetic rows ``(call_id, frame, score, label)``.

    Calls appear in a shuffled order so that the call_id does not reveal the
    label. Scores are rounded to four decimals.

    Raises:
        ValueError: if the counts or frame bounds are not usable.
    """
    if genuine_calls < 0 or cloned_calls < 0 or genuine_calls + cloned_calls == 0:
        raise ValueError("need a non-negative number of calls of each kind and at least one call")
    if min_frames < 1 or max_frames < min_frames:
        raise ValueError("need 1 <= min_frames <= max_frames")
    rng = random.Random(seed)
    kinds = ["genuine"] * genuine_calls + ["cloned"] * cloned_calls
    rng.shuffle(kinds)
    rows: List[Row] = []
    for index, label in enumerate(kinds, start=1):
        frames = rng.randint(min_frames, max_frames)
        scores = _genuine_call(rng, frames) if label == "genuine" else _cloned_call(rng, frames)
        call_id = "syn%04d" % index
        for frame, score in enumerate(scores):
            rows.append((call_id, frame, round(score, 4), label))
    return rows


def write_rows(path: str, rows: Sequence[Row], with_labels: bool = True) -> None:
    """Write rows as a scores CSV; labels are left empty if ``with_labels`` is False."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(SCORES_HEADER)
        for call_id, frame, score, label in rows:
            writer.writerow([call_id, frame, "%.4f" % score, label if with_labels else ""])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="make_synthetic_scores.py",
        description="Write a synthetic (seeded, randomly generated) scores CSV. Not real audio or real calls.",
    )
    parser.add_argument("--out", required=True, help="path of the scores CSV to write")
    parser.add_argument("--seed", type=int, default=7, help="random seed (default: 7)")
    parser.add_argument("--genuine-calls", type=int, default=10, help="number of genuine calls (default: 10)")
    parser.add_argument("--cloned-calls", type=int, default=10, help="number of cloned calls (default: 10)")
    parser.add_argument("--min-frames", type=int, default=20, help="minimum frames per call (default: 20)")
    parser.add_argument("--max-frames", type=int, default=40, help="maximum frames per call (default: 40)")
    parser.add_argument("--no-labels", action="store_true", help="leave the label column empty")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point. Returns a process exit code."""
    args = _build_parser().parse_args(argv)
    try:
        rows = generate_rows(
            seed=args.seed,
            genuine_calls=args.genuine_calls,
            cloned_calls=args.cloned_calls,
            min_frames=args.min_frames,
            max_frames=args.max_frames,
        )
        write_rows(args.out, rows, with_labels=not args.no_labels)
    except (OSError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    calls = len({row[0] for row in rows})
    print("wrote %d synthetic rows (%d calls, seed %d) to %s" % (len(rows), calls, args.seed, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
