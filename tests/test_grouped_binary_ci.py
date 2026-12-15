import numpy as np
import pytest

from infer_ci import CIResult, InferCIWarning, binary_metric_ci, compare_models
from infer_ci.ci_warnings import SINGLE_PERSON


def test_grouped_binary_interval_reflects_repeated_observations():
    truth = np.tile([0, 1], 100)
    predictions = truth.copy()
    predictions[-40:] = 1 - truth[-40:]
    groups = np.repeat(np.arange(10), 20)

    rows = binary_metric_ci(truth, predictions, "accuracy", method="bootstrap_percentile",
                            n_resamples=2000, seed=82)
    grouped = binary_metric_ci(truth, predictions, "accuracy", groups=groups,
                               n_resamples=2000, seed=82)
    assert rows.estimate == grouped.estimate == 0.8
    assert (rows.resampling_unit, rows.n_groups) == ("row", None)
    assert (grouped.resampling_unit, grouped.n_groups) == ("group", 10)
    assert grouped.ci_upper - grouped.ci_lower > rows.ci_upper - rows.ci_lower
    assert (grouped.ci_lower, grouped.ci_upper) == pytest.approx((0.5, 1.0))
    assert CIResult.from_dict(grouped.to_dict()) == grouped
    paired = compare_models(truth, predictions, truth, metric="accuracy",
                            groups=groups, n_resamples=2000, seed=82)
    assert paired.model_a == grouped
    assert (paired.diff.ci_lower, paired.diff.ci_upper) == pytest.approx((0, 0.5))
    assert (paired.diff.resampling_unit, paired.diff.n_groups) == ("group", 10)


@pytest.mark.parametrize("groups", [["first"], ["first", float("nan")]])
def test_group_arguments_are_validated(groups):
    with pytest.raises(ValueError, match="groups"):
        binary_metric_ci([0, 1], [0, 1], "accuracy", groups=groups)


def test_single_group_binary_metric_keeps_estimate():
    with pytest.warns(InferCIWarning) as emitted:
        result = binary_metric_ci([0, 1, 1, 0], [0, 1, 0, 0], "f1",
                                  groups=["one"] * 4, n_resamples=25, seed=82)
    assert [w.message.code for w in emitted] == [SINGLE_PERSON]
    assert result.estimate == pytest.approx(2 / 3)
    assert (result.ci_lower, result.ci_upper) == (None, None)
    assert (result.n_resamples, result.n_valid) == (None, None)
    assert (result.resampling_unit, result.n_groups) == ("group", 1)


def test_single_group_comparison_warns_once_for_all_intervals():
    with pytest.warns(InferCIWarning) as emitted:
        result = compare_models([0, 1, 1, 0], [0, 1, 0, 0], [0, 1, 1, 0],
                                metric="accuracy", groups=["one"] * 4,
                                n_resamples=25, seed=82)
    assert [w.message.code for w in emitted] == [SINGLE_PERSON]
    for ci, estimate in zip((result.model_a, result.model_b, result.diff), (0.75, 1, 0.25)):
        assert ci.estimate == estimate
        assert (ci.ci_lower, ci.ci_upper) == (None, None)
        assert (ci.n_resamples, ci.n_valid) == (None, None)
        assert (ci.resampling_unit, ci.n_groups) == ("group", 1)
