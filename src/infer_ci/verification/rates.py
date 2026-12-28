"""Person-level error rates for face (or any identity) verification.

:func:`verification_rate_ci` gives FMR or FNMR at a fixed threshold with a
bootstrap interval that resamples **identities**, not pairs. Pairs that share a
person are not independent, so resampling pairs one by one makes the interval
too narrow.

Definitions (scores are similarities: higher means "same person"):

- **FMR** (false match rate): share of impostor pairs (two different persons)
  with ``score >= threshold``.
- **FNMR** (false non-match rate): share of genuine pairs (the same person
  twice) with ``score < threshold``.

Resampling: draw, with replacement, as many identities as there are distinct
identities in the pairs the rate uses (impostor pairs for FMR, genuine pairs
for FNMR). If person ``i`` is drawn ``m_i`` times, a
genuine pair of ``i`` counts ``m_i`` times and an impostor pair of ``i`` and
``j`` counts ``m_i * m_j`` times, in both the error count and the pair count.
"""

from typing import Optional

import numpy as np

from .. import ci_warnings
from ..intervals.bootstrap import (
    BootstrapResult,
    unit_index,
    iter_resample_indices,
    percentile_interval,
    resolve_chunk_size,
    unit_counts,
)
from .._validation import check_confidence, check_counts, resolve_seed
from ..result import CIResult, ci_result_from_bootstrap

RATES = ("FMR", "FNMR")


def _column(pairs_df, name):
    try:
        return np.asarray(pairs_df[name])
    except (KeyError, IndexError):
        raise ValueError(f"pairs_df has no column {name!r}") from None


def _same_person_flags(values: np.ndarray, name: str) -> np.ndarray:
    if values.dtype == bool:
        return values
    if values.dtype.kind in "iuf" and np.isin(values, (0, 1)).all():
        return values.astype(bool)
    if values.dtype == object and all(isinstance(v, (bool, np.bool_)) for v in values):
        return values.astype(bool)
    raise ValueError(f"column {name!r} must hold True/False or 1/0")


def _prepare(pairs_df, threshold, key_a, key_b, score_col, same_col):
    """Validate the pair table; return person index per side, genuine flag, scores."""
    a, b = _column(pairs_df, key_a), _column(pairs_df, key_b)
    scores, same = _column(pairs_df, score_col), _column(pairs_df, same_col)
    lengths = {len(a), len(b), len(scores), len(same)}
    if len(lengths) != 1 or any(c.ndim != 1 for c in (a, b, scores, same)):
        raise ValueError(f"columns {key_a!r}, {key_b!r}, {score_col!r} and {same_col!r} "
                         "must be one-dimensional and of equal length")
    n = len(a)
    if n == 0:
        raise ValueError("pairs_df must have at least one row")
    # Only real numbers: text or True/False scores usually mean the wrong column.
    if scores.dtype.kind not in "iuf":
        raise ValueError(f"column {score_col!r} must hold numbers, got dtype {scores.dtype}")
    scores = scores.astype(np.float64)
    if not np.isfinite(scores).all():
        raise ValueError(f"column {score_col!r} must not contain missing or infinite values")
    if (isinstance(threshold, (bool, np.bool_))
            or not isinstance(threshold, (int, float, np.integer, np.floating))
            or not np.isfinite(threshold)):
        raise ValueError(f"threshold must be a finite number, got {threshold!r}")
    same = _same_person_flags(same, same_col)

    person, n_persons = unit_index(2 * n, np.concatenate([a, b]))
    a_idx, b_idx = person[:n], person[n:]
    conflict = np.flatnonzero(same != (a_idx == b_idx))
    if conflict.size:
        rows = np.asarray(getattr(pairs_df, "index", np.arange(n)))[conflict]
        shown = ", ".join(str(r) for r in rows[:5]) + (" ..." if conflict.size > 5 else "")
        raise ValueError(
            f"{conflict.size} row(s) where {same_col!r} does not match the two keys "
            f"({key_a!r} == {key_b!r}); rows: {shown}")
    return a_idx, b_idx, same, scores, n_persons


def _eligible_persons(a_idx, b_idx):
    """Renumber the persons of the eligible pairs 0..k-1; return (a, b, k)."""
    n = len(a_idx)
    units, unit_of = np.unique(np.concatenate([a_idx, b_idx]), return_inverse=True)
    unit_of = unit_of.ravel()
    return unit_of[:n], unit_of[n:], len(units)


def _bootstrap_rate(a_idx, b_idx, error, rate_name, n_persons, n_resamples, seed,
                    chunk_size) -> np.ndarray:
    """Error rate per resample, NaN where the resample has no eligible pair."""
    # Collapse pairs to distinct (person_a, person_b) cells, so the work per
    # resample scales with the number of person pairs, not of image pairs.
    cells, cell_of_pair = np.unique(np.stack([a_idx, b_idx], axis=1), axis=0,
                                    return_inverse=True)
    per_cell = np.zeros((len(cells), 2))  # columns: errors, pairs
    np.add.at(per_cell, cell_of_pair.ravel(),
              np.column_stack([error, np.ones(len(error))]))

    # Per resample: the draws and their counts (n_persons columns each) and the
    # weights (one column per cell, two while the FMR weights are multiplied).
    cell_arrays = 1 if rate_name == "FNMR" else 2
    chunk = resolve_chunk_size(chunk_size, 2 * n_persons + cell_arrays * len(cells))
    dist = []
    for indices in iter_resample_indices(n_persons, n_resamples, seed, chunk):
        m = unit_counts(indices, n_persons).astype(np.float64)
        # Genuine cells have a == b, so the weight is m_i; impostor cells get m_i * m_j.
        weights = m[:, cells[:, 0]]
        if rate_name == "FMR":
            weights *= m[:, cells[:, 1]]
        err, tot = (weights @ per_cell).T
        with np.errstate(invalid="ignore", divide="ignore"):
            dist.append(np.where(tot > 0, err / tot, np.nan))
    return np.concatenate(dist)


def verification_rate_ci(pairs_df,
                         threshold: float,
                         rate: str = "FMR",
                         n_resamples: int = 9999,
                         seed: Optional[int] = None,
                         confidence: float = 0.95,
                         min_valid_ratio: float = 0.9,
                         key_a: str = "person_a_key",
                         key_b: str = "person_b_key",
                         score_col: str = "score",
                         same_col: str = "same_person",
                         chunk_size: Optional[int] = None) -> CIResult:
    """FMR or FNMR at ``threshold`` with a person-level percentile bootstrap.

    Parameters
    ----------
    pairs_df : pandas.DataFrame (or any mapping of column name to array)
        One row per compared pair, with the two identities (``key_a``,
        ``key_b``), the similarity ``score_col`` and ``same_col`` (True when
        both sides are the same person). A row where ``same_col`` disagrees
        with the keys raises ``ValueError``.
    threshold : float
        A pair is a match when ``score >= threshold``.
    rate : {"FMR", "FNMR"}
    n_resamples, seed, confidence
        Bootstrap settings. The seed actually used is recorded in the result.
    min_valid_ratio : float
        If fewer resamples than this share contain an eligible pair, both
        bounds are ``None`` with ``LOW_VALID_RESAMPLES``.

    Returns
    -------
    CIResult
        Rate on a 0-1 scale, unrounded. ``n`` is the number of eligible pairs;
        ``to_dict()`` also has ``threshold``, ``n_pairs``, ``n_errors`` and
        ``n_persons``, the number of distinct persons in the eligible pairs
        (the persons that are resampled).

        - No eligible pairs: estimate ``None`` with ``ZERO_DENOMINATOR``.
        - No errors: estimate 0 and interval [0, 0] with ``ZERO_ERRORS``.
        - Every pair an error: estimate 1 and interval [1, 1] with ``ALL_ERRORS``.
        - One person in the eligible pairs (or in the whole table): estimate
          only; bounds ``None`` with ``SINGLE_PERSON``.
    """
    rate_name = str(rate).upper()
    if rate_name not in RATES:
        raise ValueError(f"rate must be one of {list(RATES)}, got {rate!r}")
    check_confidence(confidence)
    check_counts(n_resamples, chunk_size)
    if not 0 <= min_valid_ratio <= 1:
        raise ValueError("min_valid_ratio must be between 0 and 1")
    a_idx, b_idx, same, scores, n_table_persons = _prepare(
        pairs_df, threshold, key_a, key_b, score_col, same_col)
    used_seed = resolve_seed(seed)

    eligible = ~same if rate_name == "FMR" else same
    error = scores >= threshold if rate_name == "FMR" else scores < threshold
    error &= eligible
    n_pairs, n_errors = int(eligible.sum()), int(error.sum())
    estimate = n_errors / n_pairs if n_pairs else float("nan")
    # Only persons with an eligible pair carry the rate, so only they are
    # counted and resampled. Drawing the others too would make the number of
    # persons behind each resample random and hide a single-person rate.
    a_e, b_e, n_persons = _eligible_persons(a_idx[eligible], b_idx[eligible])

    codes = []
    if n_pairs and n_errors == 0:
        codes.append(ci_warnings.ZERO_ERRORS)
    elif n_pairs and n_errors == n_pairs:
        codes.append(ci_warnings.ALL_ERRORS)
    extra = {"threshold": float(threshold), "n_pairs": n_pairs,
             "n_errors": n_errors, "n_persons": int(n_persons)}

    if n_persons < 2 and (n_pairs or n_table_persons < 2):
        codes.append(ci_warnings.SINGLE_PERSON)
        if not n_pairs:
            codes.append(ci_warnings.ZERO_DENOMINATOR)
        ci_warnings.emit(codes, stacklevel=3)
        return CIResult(estimate=estimate, ci_lower=None, ci_upper=None,
                        method="bootstrap_percentile", confidence=confidence,
                        n=n_pairs, n_resamples=None, n_valid=None, seed=used_seed,
                        warnings=codes, metric=rate_name, extra=extra)

    if n_pairs:
        dist = _bootstrap_rate(a_e, b_e, error[eligible], rate_name, n_persons,
                               n_resamples, used_seed, chunk_size)
    else:
        dist = np.full(n_resamples, np.nan)

    lo, hi, n_valid = percentile_interval(dist, confidence)
    boot = BootstrapResult(estimate=estimate, ci_lower=lo, ci_upper=hi,
                           distribution=dist, n_valid=n_valid,
                           n_resamples=int(n_resamples), confidence=confidence,
                           seed=used_seed)
    result = ci_result_from_bootstrap(boot, n=n_pairs, min_valid_ratio=min_valid_ratio,
                                      metric=rate_name, warnings=codes, extra=extra,
                                      emit=False)
    # Emitted here (not in the helper) so the warning points at the caller's line.
    ci_warnings.emit(result.warnings, stacklevel=3)
    return result
