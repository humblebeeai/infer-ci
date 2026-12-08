# Face-recognition attendance (ChokePoint)

## The problem

A face-recognition camera at a door records who comes in and when. How often is
the record right, and how sure can we be from a small test? This example measures
it on the [ChokePoint dataset](https://zenodo.org/records/815657) and gives every
metric a 95% confidence interval with `infer-ci`.

## The setup

- **Enrolment:** 25 people from portal 1 (`P1E_S1`, camera C1). Four people who
  appear only in portal 2 (0002, 0028, 0029, 0030) are never enrolled.
- **Test:** portal 2, sequence `P2E_S1`, camera C3, both recording days
  (`P2E_S1.1` with 21 enrolled people, `P2E_S1.2` with 4).
- **Predictions:** InsightFace `buffalo_l` on every frame (2,247 detected faces).
- **Records:** in each frame only the largest face is used. A person is recorded at
  the 6th frame where `best_score ≥ 0.5` for that person.
- **Truth:** the first frame where each person is seen (frame / 30 s).
- **Comparison** (same session and camera, tolerance 1 s): match, late, early,
  missed or extra. The never-enrolled people are not counted: not recording them
  is correct, and a record with their ID would count as extra.

The code and steps are in `notebooks/chokepoint/` (see its `README.md`).

## Four-sequence Portal 2 evaluation

The four probe cameras were `P2E_S1_C3`, `P2E_S2_C2`, `P2E_S3_C1`,
and `P2E_S4_C2`, each on both recorded days. We reused the 25-person
`P1E_S1_C1` gallery, similarity threshold 0.5, six accepted frames and a
1 s tolerance. The [notebook setup](https://github.com/humblebeeai/infer-ci/tree/dev/notebooks/chokepoint)
describes the input files. The ChokePoint dataset is from
[NICTA and Wong et al. (CVPRW 2011)](https://arma.sourceforge.net/chokepoint/#licence).

Across 100 attendance outcomes, 65 matched,
1 were late, 34 were early, 0 were
missed and 0 were extra. The `all` row for each metric combines
the underlying records across the four sequences.

| Sequence | Metric | Value | 95% CI |
|---|---|---:|---:|
| `P2E_S1` | Accuracy | 1.000 | [0.867, 1.000] |
| `P2E_S1` | Precision | 1.000 | [0.867, 1.000] |
| `P2E_S1` | Recall | 1.000 | [0.867, 1.000] |
| `P2E_S1` | F1 | 1.000 | [1.000, 1.000] |
| `P2E_S1` | Timing MAE (s) | 0.132 | [0.107, 0.191] |
| `P2E_S2` | Accuracy | 1.000 | [0.867, 1.000] |
| `P2E_S2` | Precision | 1.000 | [0.867, 1.000] |
| `P2E_S2` | Recall | 1.000 | [0.867, 1.000] |
| `P2E_S2` | F1 | 1.000 | [1.000, 1.000] |
| `P2E_S2` | Timing MAE (s) | 0.251 | [0.177, 0.384] |
| `P2E_S3` | Accuracy | 0.320 | [0.172, 0.516] |
| `P2E_S3` | Precision | 0.320 | [0.172, 0.516] |
| `P2E_S3` | Recall | 0.320 | [0.172, 0.516] |
| `P2E_S3` | F1 | 0.320 | [0.152, 0.488] |
| `P2E_S3` | Timing MAE (s) | 1.188 | [0.933, 1.398] |
| `P2E_S4` | Accuracy | 0.280 | [0.143, 0.476] |
| `P2E_S4` | Precision | 0.280 | [0.143, 0.476] |
| `P2E_S4` | Recall | 0.280 | [0.143, 0.476] |
| `P2E_S4` | F1 | 0.280 | [0.117, 0.443] |
| `P2E_S4` | Timing MAE (s) | 1.257 | [1.020, 1.488] |
| `all` | Accuracy | 0.650 | [0.553, 0.736] |
| `all` | Precision | 0.650 | [0.553, 0.736] |
| `all` | Recall | 0.650 | [0.553, 0.736] |
| `all` | F1 | 0.650 | [0.573, 0.727] |
| `all` | Timing MAE (s) | 0.707 | [0.588, 0.854] |

The pooled accuracy interval is **[0.553, 0.736]**
(width **0.184**), compared with Week 6's **[0.867, 1.000]**
(width **0.133**). The larger pooled sample did not yield a narrower interval. The pooled outcomes include errors and shift the estimate away from the all-match baseline, increasing binomial uncertainty.
The Wilson interval counts passages as separate outcomes and does not adjust
for repeated appearances of the same people.

In 34 early records, the sixth accepted frame came before the foreground annotation started.


### Representative error frames

| Session | Camera | Error | Truth frame | Recorded frame |
|---|---|---|---:|---:|
| `P2E_S3.1` | C1 | early | 289 | 227 |
| `P2E_S3.1` | C1 | late | 5363 | 5409 |
| `P2E_S4.1` | C2 | early | 270 | 192 |

Run the notebook to see the full error table and the rule-level evidence from
the scores, boxes and XML for every error.

## Week 6 single-sequence baseline

All 25 enrolled people were recorded on time: 25 match, 0 late, early, missed or extra.

| Metric | Value | 95% CI |
|---|---|---|
| Accuracy | 1.000 | [0.867, 1.000] |
| Late/early rate | 0.000 | [0.000, 0.133] |
| Missed rate | 0.000 | [0.000, 0.133] |
| Extra rate | 0.000 | [0.000, 0.133] |
| Precision | 1.000 | [0.867, 1.000] |
| Recall | 1.000 | [0.867, 1.000] |
| F1 | 1.000 | [1.000, 1.000] |
| Timing MAE (s) | 0.132 | [0.107, 0.191] |
| Timing mean bias (s) | 0.068 | [−0.025, 0.105] |
| Timing p95 of abs. difference (s) | 0.233 | [0.133, 0.500] |

Rates and precision/recall use Wilson intervals, F1 the delta method, and the timing
metrics bootstrap intervals.

**Settings.** With tolerance 1 s, thresholds 0.3–0.5 record everyone for every k
from 1 to 10. From threshold 0.55 some people are missed (accuracy 0.92–0.96).
With threshold 0.5 and k 6, all 25 people match at every tolerance from 0.5 to 5 s.
No setting produced an extra record.

## What the confidence intervals tell us

- Every point estimate is perfect, but the test has only 25 passes. The accuracy
  interval [0.867, 1.000] says the true accuracy could be as low as about 87%.
- For one recording day alone the interval is wider: `P2E_S1.2` has 4 people, and
  its accuracy interval is [0.510, 1.000]. Small tests cannot show that a system is
  reliable, even when they have no errors.
- The F1 interval [1.000, 1.000] has zero width because the delta method gives zero
  variance when there are no errors. Read it together with the precision and recall
  intervals.
- Records come within 0.5 s of the truth, and 95% within about 0.23 s. The timing
  intervals are narrow, so the 1 s tolerance is safe for this camera.
- To narrow the intervals, evaluate more sequences and cameras.
