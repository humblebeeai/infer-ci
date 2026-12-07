---
title: verification_rate_ci
---

# verification_rate_ci

False match rate (FMR) or false non-match rate (FNMR) at a fixed threshold, with a confidence interval that resamples **persons**, not pairs.

Pairs that share a person are not independent. If you resample pairs one by one, the interval comes out too narrow.

```python
import pandas as pd
from infer_ci import verification_rate_ci

pairs = pd.DataFrame({
    "person_a_key": ["A", "A", "B", "A", "B"],
    "person_b_key": ["A", "B", "B", "C", "C"],
    "score":        [0.91, 0.58, 0.77, 0.21, 0.44],
    "same_person":  [True, False, True, False, False],
})

r = verification_rate_ci(pairs, threshold=0.52, rate="FMR", n_resamples=9999, seed=42)
r.estimate                 # 0.333... (1 of 3 impostor pairs scores >= 0.52)
r.ci_lower, r.ci_upper     # None, None: LOW_VALID_RESAMPLES
r.to_dict()                # adds threshold, n_pairs, n_errors, n_persons
```

With only three persons, about one resample in ten has no impostor pair, so the interval is not reported. Real data needs many more persons.

## Definitions

Scores are similarities: higher means "same person". A pair is a match when `score >= threshold`.

| Rate | Pairs it uses | Error |
|---|---|---|
| `FMR` | impostor pairs (two different persons) | `score >= threshold` |
| `FNMR` | genuine pairs (the same person twice) | `score < threshold` |

Rates are on a 0–1 scale and are not rounded.

- **Scores must be similarities.** If your model gives distances (lower means "same person"), pass `-distance` as the score and `-threshold` as the threshold. Otherwise FMR and FNMR are swapped around without any error.
- **The comparison is exact.** A score equal to the threshold is a match, and no rounding or tolerance is applied. Keep scores in float64: a float32 score shown as `0.52` is stored as 0.51999998, which is below a threshold of `0.52`.
- **Report `n_persons` next to `n`.** `n` is the number of pairs used for the rate, and `n_persons` the number of distinct persons in those pairs. The interval comes from resampling persons, so with many pairs from few persons it can be wide even when `n` is large.

## How the interval is computed

1. Count the distinct persons in the pairs the rate uses: impostor pairs for FMR, genuine pairs for FNMR (`person_a_key` and `person_b_key` together). Persons who appear only in the other kind of pair do not affect the rate, so they are not counted or drawn.
2. Draw that many persons with replacement. Person `i` is drawn `m_i` times.
3. Weight a genuine pair of `i` by `m_i`, and an impostor pair of `i` and `j` by `m_i × m_j`. The weights apply to both the error count and the pair count.
4. Repeat `n_resamples` times and take the percentile interval. Resamples with no eligible pair are skipped; `n_valid` shows how many were kept.

This is the "subsets bootstrap" of Bolle, Ratha and Pankanti (2004). Pairs that share a person are not independent, so resampling persons gives a wider and more honest interval than resampling pairs.

**Use at least about 30 persons.** With fewer, the percentile interval tends to be too narrow: a 95% interval may cover the true rate less often than 95% of the time.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `pairs_df` | | One row per compared pair |
| `threshold` | | Decision threshold |
| `rate` | `"FMR"` | `"FMR"` or `"FNMR"` |
| `n_resamples` | `9999` | Number of bootstrap resamples |
| `seed` | `None` | Random seed; the seed actually used is in the result |
| `confidence` | `0.95` | Confidence level |
| `min_valid_ratio` | `0.9` | Minimum share of usable resamples for an interval |
| `key_a`, `key_b`, `score_col`, `same_col` | `person_a_key`, `person_b_key`, `score`, `same_person` | Column names |

A row where `same_person` does not match the two keys (for example `A`–`B` marked as the same person) raises a `ValueError`. The rows are not dropped, because dropping them would quietly change which pairs are counted. Fix the labels and run again.

## Preparing the pair table

- **Each row is one comparison.** Remove duplicates before calling, including the same two images listed as both A–B and B–A. Otherwise they count twice.
- **Person IDs are used exactly as given.** `"A"`, `"a"` and `"A "` are three different persons. Clean the IDs first if they should match.
- **Scores and the threshold must be numbers.** Text such as `"0.83"` is rejected.

## Special cases

| Situation | Result | Warning code |
|---|---|---|
| No eligible pairs | estimate and interval `null` | `ZERO_DENOMINATOR` |
| No errors | estimate 0, interval [0, 0] | `ZERO_ERRORS` |
| Every pair an error | estimate 1, interval [1, 1] | `ALL_ERRORS` |
| Only one person in the pairs the rate uses | estimate only, interval `null` | `SINGLE_PERSON` |
| Too few usable resamples | estimate kept, interval `null` | `LOW_VALID_RESAMPLES` |

- **Zero errors:** the bootstrap can only return [0, 0], but the true rate may still be above 0. As a rough, conservative 95% upper bound, use 3 / `n_persons` (the "rule of three"; pairs of the same person are not independent, so 3 / `n_pairs` would be too optimistic).
- **Every pair is an error:** the estimate is 1 and the interval [1, 1], with `ALL_ERRORS`. Check the threshold and the `same_person` labels first: a rate of 100% usually means one of them is wrong (for example distances passed as similarities).

See [Warning codes](../getting-started/error-codes.md).
