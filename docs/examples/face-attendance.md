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

Under the ±1 s rule, 65 of 100 records matched, 1 was late and 34 were early.
There were zero missed records and zero extras. Accuracy, precision, recall
and F1 below use this rule. The `all` rows pool the underlying outcomes.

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

All 34 early records are in `P2E_S3` and `P2E_S4`. Each came 1.07–2.60 s before
the person's first annotated frame, on a frame with no foreground annotation.
**33 of 34** passed every identity check in the notebook. The remaining record
at frame 3922 in `P2E_S4.1` had a gap of
**38 frames** in the accepted run, above the 30-frame limit,
and remains outside the identity-match count.

Under the ±1 s rule, the pooled Wilson interval is **[0.553, 0.736]** (width
**0.184**), wider than Week 6's **[0.867, 1.000]** (width **0.133**).
The 34 early records and one late record fell outside the tolerance.

### Representative error frames

| Session | Camera | Error | Truth frame | Recorded frame |
|---|---|---|---:|---:|
| `P2E_S3.1` | C1 | early | 289 | 227 |
| `P2E_S3.1` | C1 | late | 5363 | 5409 |
| `P2E_S4.1` | C2 | early | 270 | 192 |

Run the notebook to see the full error table and the rule-level evidence from
the scores, boxes and XML for every error.

### Identity and timing reported separately

The 33 early records that passed the continuity check count as identity matches.
So does the late record, whose recording box and best ID agree with the label.
All timing differences are still measured from the first annotated frame.

| Sequence | Identity accuracy (95% CI) | Timing MAE, s (95% CI) | Timing mean bias, s (95% CI) |
|---|---:|---:|---:|
| `P2E_S1` | 1.000 [0.867, 1.000] | 0.132 [0.107, 0.191] | 0.068 [-0.025, 0.105] |
| `P2E_S2` | 1.000 [0.867, 1.000] | 0.251 [0.177, 0.384] | 0.040 [-0.157, 0.139] |
| `P2E_S3` | 1.000 [0.867, 1.000] | 1.188 [0.933, 1.398] | -1.007 [-1.302, -0.602] |
| `P2E_S4` | 0.960 [0.805, 0.993] | 1.257 [1.020, 1.488] | -1.231 [-1.464, -0.964] |
| `all` | 0.990 [0.946, 0.998] | 0.707 [0.588, 0.854] | -0.532 [-0.708, -0.384] |

Pooled identity accuracy is **0.990 [0.946, 0.998]**. The Wilson interval
has width 0.053. In `P2E_S3` and `P2E_S4`, mean signed time differences
are -1.007 s and -1.231 s, respectively, relative to the first annotated frame.

**Settings.** With threshold 0.5 and k=6, pooled accuracy under the timing rule is
0.550 at 0.5 s, 0.650 at 1 s,
0.960 at 2 s and 1.000 at 3 s.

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

- Under the ±1 s rule, `P2E_S3` and `P2E_S4` scored 0.320 and 0.280.
  Their identity scores under the continuity rule are 1.000 and 0.960.
  One early record did not meet the continuity requirement.
- Pooled identity accuracy is 0.990 [0.946, 0.998]. With 100 outcomes versus
  Week 6's 25, the Wilson interval width went from 0.133 to 0.053.
- Increasing tolerance from 1 s to 3 s changes the pooled timing-rule match rate
  from 0.650 to 1.000. The first annotated frame defines
  the timing reference for this comparison.
- The Wilson intervals treat each pass as independent. The same 25 people appear
  in the 100 outcomes, so the pooled intervals may be too narrow. Person-level
  intervals are a follow-up.
- For sequences with no errors, the F1 delta-method interval [1.000, 1.000] has
  zero width. Read it alongside the precision and recall intervals.
