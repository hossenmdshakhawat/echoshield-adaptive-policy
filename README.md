# echoshield-adaptive-policy

A small policy layer for research on adaptive, human-in-the-loop detection of
AI-cloned voices in bank and credit-union contact centers.

Status: early-stage research code. It has only been exercised on synthetic,
randomly generated score streams. It has not been evaluated on real audio or
real calls, and no accuracy claims are made.

Author and maintainer: Md. Shakhawat Hossen

## Purpose

The setting assumed here is a frozen neural detector that emits one raw score
per audio frame (a probability-like value in [0, 1], higher meaning "more
likely cloned"). That detector is not part of this repository. This repository
contains the lightweight layer that sits on top of it:

1. Platt calibration: `p = sigmoid(a * score + b)`
2. Exponential smoothing of `p`: `m_t = ema_alpha * p_t + (1 - ema_alpha) * m_(t-1)`,
   with the first frame taken as is
3. A warning threshold on the smoothed value
4. A consecutive-hits rule: a warning is raised only once `consecutive_hits`
   frames in a row are at or above the threshold

After calls, labelled agent feedback is used to update only `a`, `b` and the
threshold. The neural weights are never retrained, and `ema_alpha` and
`consecutive_hits` are left as configured.

The warning is warn-only. It is an additional signal for a human agent, not
proof of identity, and nothing in this code blocks or authenticates anyone.

## Files

| File | What it is |
| --- | --- |
| `policy_engine.py` | Importable module and CLI: `Policy`, streaming `PolicyState`, `init` and `run` subcommands |
| `feedback_adapter.py` | CLI and functions that refit `a`, `b` and the threshold from labelled feedback |
| `make_synthetic_scores.py` | Seeded generator of synthetic scores CSV files |
| `sample_scores.csv` | Synthetic sample produced by `make_synthetic_scores.py --seed 7` (20 calls, 571 frames) |
| `test_tools.py` | Unit tests (`unittest`) |
| `LICENSE` | MIT license |

All files live in one flat directory; the two tools import each other by
module name, so keep them together.

## Requirements and installation

- Python 3.10 or newer
- Standard library only; there is nothing to install

Download the files into one directory and run the commands below from that
directory.

## Running the tests

```
python -m unittest -v
```

## Usage

Every tool has `--help`. The commands below were run from the repository
directory in the order shown.

### 1. Generate synthetic scores

```
python make_synthetic_scores.py --out sample_scores.csv --seed 7
```

```
wrote 571 synthetic rows (20 calls, seed 7) to sample_scores.csv
```

Other options: `--genuine-calls`, `--cloned-calls`, `--min-frames`,
`--max-frames`, `--no-labels`. The same seed and options always produce the
same file. The committed `sample_scores.csv` is exactly this output.

### 2. Create a default policy

```
python policy_engine.py init --out policy.json
```

This writes `a=1, b=0, threshold=0.5, ema_alpha=0.3, consecutive_hits=3`. An
existing file is not overwritten unless `--force` is given.

Note that the default is only a neutral starting point: with `a=1, b=0` every
score in [0, 1] calibrates to at least 0.5, so the default policy warns on
every call of three or more frames until it has been adapted.

### 3. Run a policy over a scores file

```
python policy_engine.py run --scores sample_scores.csv --policy policy.json --out decisions.csv
```

This writes one decision row per frame to `decisions.csv` and prints a
per-call summary (warned yes/no and the first warning frame). Add `--quiet` to
suppress the summary table.

### 4. Adapt the policy from labelled feedback

```
python feedback_adapter.py --feedback sample_scores.csv --policy policy.json --out policy_adapted.json
```

Output on the synthetic sample:

```
feedback: 20 labelled calls (10 genuine, 10 cloned), 571 frames
calibration refit: 6 Newton iteration(s), converged, regularised loss 0.437121
threshold objective: maximise F0.5

parameter      before       after
a            1.000000    9.785625
b            0.000000   -6.071128
threshold    0.500000    0.706315
(ema_alpha=0.3 and consecutive_hits=3 are not changed)

call-level results on the supplied feedback (positive = cloned call, warned call)
          TP   FP   TN   FN  precision  recall     FPR    F0.5
before    10   10    0    0      0.500   1.000   1.000   0.556
after      9    0   10    1      1.000   0.900   0.000   0.978

NOTE: these are in-sample numbers, measured on the same calls used to fit the policy. They are optimistic and are not an estimate of performance on new calls.
wrote policy to policy_adapted.json
```

These figures describe a tiny synthetic file scored against itself. They show
that the tool runs and what its report looks like; they are not a benchmark
and say nothing about real calls.

Running the adapted policy:

```
python policy_engine.py run --scores sample_scores.csv --policy policy_adapted.json --out decisions_adapted.csv
```

```
call_id  label     frames  warned  first_warning_frame
syn0001  cloned        22  yes     9
syn0002  cloned        37  yes     20
syn0003  cloned        32  no      -
syn0004  cloned        30  yes     2
syn0005  genuine       34  no      -
...
calls: 20, warned: 9, not warned: 11
wrote 571 frame decisions to decisions_adapted.csv
```

(The table is shortened here; the tool prints all 20 calls.)

A false-positive-rate limit can be added, and the F-beta weight changed:

```
python feedback_adapter.py --feedback sample_scores.csv --policy policy.json --out policy_fpr.json --beta 1 --max-fpr 0.1
```

Adapter options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--beta` | 0.5 | Beta of the F-beta objective; values below 1 favour precision |
| `--max-fpr` | none | Only thresholds with call-level FPR at or below this value are considered |
| `--l2` | 0.001 | L2 penalty on `a` and `b` in the logistic fit |
| `--max-iter` | 100 | Maximum Newton iterations |
| `--tol` | 1e-8 | Convergence tolerance on the parameter step |

### Using the engine as a library

```python
from policy_engine import Policy, PolicyState

policy = Policy.load("policy_adapted.json")
state = PolicyState(policy)          # one state per call
for score in (0.41, 0.83, 0.88, 0.91):
    calibrated_p, smoothed_p, warn = state.update(score)
```

## How the adapter works

1. Calls without labels are ignored. Each remaining call must carry one
   consistent label, and both `genuine` and `cloned` calls must be present.
2. `a` and `b` are refitted by logistic regression of the frame labels on the
   raw frame scores, minimising mean log-loss plus `(l2 / 2) * (a^2 + b^2)`
   with Newton's method and step halving. The fit starts from the current
   `a`, `b` and stops when the largest parameter change falls below `--tol`;
   the report states whether it converged.
3. The threshold is chosen at call level. A call counts as warned if the
   policy engine raises a warning on at least one frame. Candidate thresholds
   are the midpoints between the distinct values at which individual calls
   start or stop being warned. The candidate with the highest F-beta wins
   (ties: lower FPR, then higher threshold). With `--max-fpr`, candidates
   above the limit are discarded first; "warn on nothing" always satisfies
   the limit, so it can be selected if nothing better qualifies.
4. If the adapted candidate has a lower in-sample F-beta than the current
   policy (and the current policy satisfies `--max-fpr`, if set), the current
   policy is written unchanged and the report says so.
5. Before/after confusion counts, precision, recall and FPR are computed by
   running the policy engine on the supplied feedback.

## File formats

### Scores CSV

Header exactly `call_id,frame,score,label`.

```
call_id,frame,score,label
syn0001,0,0.7089,cloned
syn0001,1,0.8128,cloned
```

- `call_id`: any non-empty string
- `frame`: integer; frames are processed in increasing order within a call,
  and a frame number may not repeat within a call
- `score`: float in [0, 1], higher meaning more likely cloned
- `label`: `genuine`, `cloned`, or empty for unlabelled streams

### Policy JSON

```json
{
  "a": 1.0,
  "b": 0.0,
  "threshold": 0.5,
  "ema_alpha": 0.3,
  "consecutive_hits": 3
}
```

Exactly these five keys are required. `threshold` must be in [0, 1],
`ema_alpha` in (0, 1], and `consecutive_hits` an integer of at least 1.

### Decisions CSV (output of `policy_engine.py run`)

Header `call_id,frame,score,label,calibrated_p,smoothed_p,consecutive,warn`.

```
call_id,frame,score,label,calibrated_p,smoothed_p,consecutive,warn
syn0001,0,0.708900,cloned,0.703892,0.703892,0,0
syn0001,1,0.812800,cloned,0.867913,0.753098,1,0
```

`consecutive` is the current run of frames at or above the threshold and
`warn` is 1 when that run has reached `consecutive_hits`.

## Sample data

`sample_scores.csv` is synthetic. It was produced by
`make_synthetic_scores.py` with seed 7 from a seeded pseudo-random generator
and a simple hand-written model (documented at the top of that script). It
contains no real audio, no real calls, no real customers and no output from
any real detector. The model is deliberately easy and deliberately
miscalibrated so that the tools have something visible to do.

## Limitations

- No detector is included. The tools only consume scores that something else
  has produced.
- Tested only on synthetic data. Behaviour on real detector output is unknown.
- All metrics printed by the adapter are in-sample. There is no train/test
  split, cross-validation or confidence interval; with a handful of calls the
  chosen threshold can easily overfit.
- Calibration is fitted on frames, which are strongly correlated within a
  call, and every frame inherits its call's label even if only part of the
  call was cloned. The fitted `a` and `b` should not be read as well-calibrated
  frame probabilities.
- Agent feedback is assumed to be correct. Label noise, delayed labels and
  feedback that is biased towards calls that were already warned are not
  modelled.
- Each adapter run is a batch refit on the file it is given. There is no
  incremental update, drift detection, rollback or audit trail.
- `ema_alpha` and `consecutive_hits` are not tuned.
- The warning is advisory only and must not be treated as identity
  verification or as grounds for automated action.
- Pure Python throughout; fine for small files, not optimised for large ones.

## License

MIT License. Copyright (c) 2026 Md. Shakhawat Hossen. See `LICENSE`.
